"""Train and evaluate the independent six-label DistilBERT model."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, hamming_loss,
                             multilabel_confusion_matrix, precision_recall_fscore_support,
                             precision_recall_curve)
import torch
from torch.utils.data import DataLoader
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
from transformers import get_linear_schedule_with_warmup, set_seed

from src.finalize_piatlas_split import read_jsonl
from src.prepare_piatlas import LABEL_ORDER, write_jsonl


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_split(root):
    stats = json.loads((root / "statistics.json").read_text(encoding="utf-8"))
    for name in ("manifest", "curated"):
        path = root / ("split_manifest.jsonl" if name == "manifest" else "curated.jsonl")
        if hashlib.sha256(path.read_bytes()).hexdigest() != stats[f"{name}_sha256"]:
            raise ValueError(f"Frozen PIAtlas {name} hash mismatch")
    manifest = read_jsonl(root / "split_manifest.jsonl")
    rows = read_jsonl(root / "curated.jsonl")
    if len(rows) != 4663 or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected Curated coverage")
    if manifest != [{key: r[key] for key in ("sample_id", "group_id", "split", "labels", "sources")}
                    for r in rows]:
        raise ValueError("Manifest and prepared records differ")
    splits = {name: [] for name in ("train", "validation", "test")}
    group_split = {}
    for row in rows:
        if tuple(row["label_order"]) != LABEL_ORDER or len(row["labels"]) != 6:
            raise ValueError("Invalid label order or shape")
        if any(x not in (0.0, 1.0) for x in row["labels"]) or not any(row["labels"]):
            raise ValueError("Expected nonempty multi-hot labels")
        if group_split.setdefault(row["group_id"], row["split"]) != row["split"]:
            raise ValueError("Group leakage in frozen data")
        splits[row["split"]].append(row)
    return splits, stats["manifest_sha256"]


def loader(records, tokenizer, batch_size, shuffle, seed):
    encodings = tokenizer([row["text"] for row in records], truncation=True,
                          max_length=512, verbose=False)
    dataset = [encodings[i].ids for i in range(len(records))]
    padding = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)

    def collate(indices):
        inputs = padding([{"input_ids": dataset[i]} for i in indices])
        labels = torch.tensor([records[i]["labels"] for i in indices], dtype=torch.float32)
        return inputs, labels

    return DataLoader(range(len(records)), batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), collate_fn=collate)


def amp(device):
    return torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else nullcontext()


@torch.inference_mode()
def infer(model, batches, device):
    model.eval()
    truth, scores = [], []
    for inputs, labels in batches:
        with amp(device):
            logits = model(**inputs.to(device)).logits
        if logits.shape != labels.shape:
            raise RuntimeError(f"Unexpected logits {logits.shape} for labels {labels.shape}")
        truth.append(labels.numpy())
        scores.append(logits.float().sigmoid().cpu().numpy())
    y, p = np.concatenate(truth), np.concatenate(scores)
    if not np.isfinite(p).all():
        raise RuntimeError("Nonfinite predictions")
    return y, p


def thresholds(y, p):
    grid = sorted((i / 100 for i in range(5, 96)), key=lambda t: (abs(round(100*t)-50), t))
    global_t = max(grid, key=lambda t: f1_score(y, p >= t, average="macro", zero_division=0))
    per_label = [
        max(grid, key=lambda t: f1_score(y[:, j], p[:, j] >= t, zero_division=0))
        if y[:, j].sum() else .5
        for j in range(len(LABEL_ORDER))
    ]
    return {"fixed": [.5] * 6, "global": [global_t] * 6, "per_label": per_label}


def metrics(y, p, threshold):
    pred = p >= threshold
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, zero_division=0)
    matrices = multilabel_confusion_matrix(y, pred)
    ap = [float(average_precision_score(y[:, i], p[:, i])) if support[i] else None
          for i in range(len(LABEL_ORDER))]
    return {
        "macro_f1": float(f1.mean()),
        "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
        "hamming_loss": float(hamming_loss(y, pred)),
        "exact_match": float(np.all(y == pred, axis=1).mean()),
        "macro_ap": float(np.mean([a for a in ap if a is not None])),
        "per_label": {
            label: {"precision": float(precision[i]), "recall": float(recall[i]),
                    "f1": float(f1[i]), "support": int(support[i]),
                    "confusion_matrix": matrices[i].tolist(), "average_precision": ap[i]}
            for i, label in enumerate(LABEL_ORDER)
        },
    }


def write_plots(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history = json.loads((output / "learning_curve.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, key, title in zip(axes, ("loss", "validation_macro_f1"),
                              ("Train BCE", "Validation macro F1 (0.5)")):
        ax.plot([row["epoch"] for row in history], [row[key] for row in history], marker="o")
        ax.set(xlabel="Epoch", ylabel=title)
    fig.savefig(output / "learning_curve.png", dpi=160)
    plt.close(fig)

    curves = json.loads((output / "test_pr_curves.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    for label, curve in curves.items():
        ax.step(curve["recall"], curve["precision"], where="post", label=label)
    ax.set(xlabel="Recall", ylabel="Precision", title="Stage 2 test precision–recall")
    ax.legend()
    fig.savefig(output / "test_pr_curves.png", dpi=160)
    plt.close(fig)


def train(args, batches, validation, model, device):
    no_decay = {name for name, value in model.named_parameters() if value.ndim < 2}
    optimizer = torch.optim.AdamW(
        [{"params": [p for n, p in model.named_parameters() if n not in no_decay]},
         {"params": [p for n, p in model.named_parameters() if n in no_decay], "weight_decay": 0}],
        lr=2e-5, weight_decay=.01, foreach=False,
    )
    updates = math.ceil(len(batches) / args.accumulation) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(updates * .1), updates)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    criterion = torch.nn.BCEWithLogitsLoss()
    best, best_epoch, history = -1, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        optimizer.zero_grad(set_to_none=True)
        for step, (inputs, labels) in enumerate(batches):
            group_start = step - step % args.accumulation
            accumulation = min(args.accumulation, len(batches) - group_start)
            with amp(device):
                logits = model(**inputs.to(device)).logits
                if logits.shape != labels.shape:
                    raise RuntimeError("Stage 2 logits and multi-hot labels must share shape [B, 6]")
                loss = criterion(logits, labels.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite train loss")
            scaler.scale(loss / accumulation).backward()
            total_loss += loss.item()
            if (step + 1) % args.accumulation == 0 or step + 1 == len(batches):
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 100 == 0:
                print(f"epoch={epoch} step={step + 1}/{len(batches)} loss={total_loss/(step+1):.4f}",
                      flush=True)
        y, p = infer(model, validation, device)
        result = {"epoch": epoch, "loss": total_loss / len(batches),
                  "validation_macro_f1": metrics(y, p, [.5] * 6)["macro_f1"]}
        history.append(result)
        print(result, flush=True)
        save(args.output / "learning_curve.json", history)
        score = result["validation_macro_f1"]
        if score > best:
            best, best_epoch = score, epoch
            model.save_pretrained(args.output / "checkpoint")
        if epoch - best_epoch >= 2:
            break
    return best_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-revision", required=True)
    parser.add_argument("--epochs", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if min(args.batch_size, args.accumulation) < 1:
        parser.error("batch size and accumulation must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    set_seed(42)
    splits, manifest_hash = read_split(args.data)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, local_files_only=True, num_labels=6,
        problem_type="multi_label_classification", id2label=dict(enumerate(LABEL_ORDER)),
        label2id={label: i for i, label in enumerate(LABEL_ORDER)},
    ).to(args.device)
    model.gradient_checkpointing_enable()
    args.output.mkdir(parents=True)
    save(args.output / "run_config.json", {
        **vars(args), "output": str(args.output), "data": str(args.data),
        "base_model": str(args.base_model), "label_order": LABEL_ORDER, "seed": 42,
        "manifest_sha256": manifest_hash, "python": sys.version, "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda": torch.version.cuda,
        "max_length": 512, "weight_decay": .01, "learning_rate": 2e-5, "warmup_ratio": .1,
    })
    validation = loader(splits["validation"], tokenizer, args.batch_size, False, 42)
    batches = loader(splits["train"], tokenizer, args.batch_size, True, 42)
    best_epoch = train(args, batches, validation, model, args.device)
    tokenizer.save_pretrained(args.output / "checkpoint")
    del model
    model = AutoModelForSequenceClassification.from_pretrained(
        args.output / "checkpoint", local_files_only=True
    ).to(args.device)
    y_val, p_val = infer(model, validation, args.device)
    policies = thresholds(y_val, p_val)
    save(args.output / "thresholds.json", {
        "label_order": LABEL_ORDER, "policies": policies, "selection_split": "validation",
        "grid": "0.05 to 0.95 by 0.01", "ties": "closest to 0.5, then smaller",
        "validation_positive_support": y_val.sum(axis=0).astype(int).tolist(),
    })
    test = loader(splits["test"], tokenizer, args.batch_size, False, 42)
    y_test, p_test = infer(model, test, args.device)
    results = {"best_epoch": best_epoch}
    for split, y, p in (("validation", y_val, p_val), ("test", y_test, p_test)):
        results[split] = {name: metrics(y, p, threshold) for name, threshold in policies.items()}
        write_jsonl(args.output / f"{split}_predictions.jsonl", [
            {"sample_id": row["sample_id"], "labels": y_i.tolist(), "scores": p_i.tolist(),
             "prediction": {name: (p_i >= v).astype(int).tolist() for name, v in policies.items()}}
            for row, y_i, p_i in zip(splits[split], y, p)
        ])
    save(args.output / "metrics.json", results)
    save(args.output / "test_pr_curves.json", {
        label: dict(zip(("precision", "recall", "threshold"),
                        (values.tolist() for values in precision_recall_curve(y_test[:, i], p_test[:, i]))))
        for i, label in enumerate(LABEL_ORDER)
    })
    write_plots(args.output)


if __name__ == "__main__":
    main()
