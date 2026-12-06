"""Train and compare two binary prompt injection detectors."""

import argparse
from html import escape
import json
from pathlib import Path
from typing import NamedTuple

import joblib
import pandas as pd
import torch
from captum.attr import LayerIntegratedGradients
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed


LABEL_NAMES = ["BENIGN", "ATTACK"]
LABEL_IDS = {"0": 0, "1": 1, "BENIGN": 0, "ATTACK": 1}
DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "data/raw/models/distilbert"
DEFAULT_RUN = Path("artifacts/binary")


class Split(NamedTuple):
    texts: list[str]
    labels: list[int]


def read_split(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if not {"text", "label"}.issubset(frame.columns):
        raise ValueError(f"{path}: expected text and label columns")
    labels = frame["label"].str.strip().str.upper().map(LABEL_IDS)
    if frame.empty or frame["text"].str.strip().eq("").any() or labels.isna().any():
        raise ValueError(f"{path}: expected nonempty text and labels BENIGN/ATTACK or 0/1")
    return Split(frame["text"].tolist(), labels.astype(int).tolist())


def score(labels, attack_scores):
    decisions = [int(value >= 0.5) for value in attack_scores]
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, decisions, average="binary", zero_division=0
    )
    return {"precision": precision, "recall": recall, "f1": f1, "samples": len(labels)}


def make_batches(split, tokenizer, batch_size, max_length, shuffle=False):
    def collate(examples):
        texts, labels = zip(*examples)
        batch = tokenizer(
            list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        batch["labels"] = torch.tensor(labels)
        return batch

    return DataLoader(
        list(zip(split.texts, split.labels)),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
    )


@torch.inference_mode()
def evaluate(model, batches, device):
    model.eval()
    labels, scores = [], []
    for batch in batches:
        labels.extend(batch.pop("labels").tolist())
        prediction = model(**batch.to(device))
        scores.extend(prediction.logits.softmax(dim=-1)[:, 1].tolist())
    return score(labels, scores)


def train_distilbert(args, splits, output):
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        local_files_only=True,
        num_labels=2,
        id2label=dict(enumerate(LABEL_NAMES)),
        label2id={name: index for index, name in enumerate(LABEL_NAMES)},
    ).to(args.device)
    if args.max_length > model.config.max_position_embeddings:
        raise ValueError(f"--max-length must be at most {model.config.max_position_embeddings}")
    batches = {
        name: make_batches(split, tokenizer, args.batch_size, args.max_length, name == "train")
        for name, split in splits.items()
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_f1 = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in batches["train"]:
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch.to(args.device)).loss
            loss.backward()
            optimizer.step()
            total_loss += loss.detach().item()
        validation = evaluate(model, batches["validation"], args.device)
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"loss={total_loss / len(batches['train']):.4f} | "
            f"validation F1={validation['f1']:.4f}",
            flush=True,
        )
        if validation["f1"] > best_f1:
            best_f1 = validation["f1"]
            model.save_pretrained(output)
            tokenizer.save_pretrained(output)

    del optimizer, model
    model = AutoModelForSequenceClassification.from_pretrained(
        output, local_files_only=True
    ).to(args.device)
    return {
        "validation": evaluate(model, batches["validation"], args.device),
        "test": evaluate(model, batches["test"], args.device),
    }


def train(args):
    splits = {
        name: read_split(getattr(args, name)) for name in ("train", "validation", "test")
    }
    for name, split in splits.items():
        if set(split.labels) != {0, 1}:
            raise ValueError(f"{name}: expected both BENIGN and ATTACK labels")
    set_seed(args.seed)
    args.run_dir.mkdir(parents=True)
    baseline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b"),
        LogisticRegression(max_iter=1000, random_state=args.seed),
    )
    baseline.fit(*splits["train"])
    joblib.dump(baseline, args.run_dir / "tfidf_lr.joblib")
    baseline_metrics = {
        name: score(splits[name].labels, baseline.predict_proba(splits[name].texts)[:, 1])
        for name in ("validation", "test")
    }
    metrics = {
        "threshold": 0.5,
        "max_length": args.max_length,
        "tfidf_lr": baseline_metrics,
        "distilbert": train_distilbert(args, splits, args.run_dir / "distilbert"),
    }
    summary = json.dumps(metrics, indent=2)
    (args.run_dir / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


def prediction(attack_score, threshold):
    return {
        "label": LABEL_NAMES[int(attack_score >= threshold)],
        "attack_score": float(attack_score),
    }


def explain(model, tokenizer, input_ids, attention_mask, special_tokens_mask, steps):
    def attack_margin(ids, mask):
        logits = model(input_ids=ids, attention_mask=mask).logits
        return logits[:, 1] - logits[:, 0]

    # Keep special tokens and attention fixed so the attribution isolates content tokens.
    baseline = input_ids.masked_fill(~special_tokens_mask.bool(), tokenizer.pad_token_id)
    gradients = LayerIntegratedGradients(attack_margin, model.get_input_embeddings())
    attribution, delta = gradients.attribute(
        inputs=input_ids,
        baselines=baseline,
        additional_forward_args=(attention_mask,),
        n_steps=steps,
        internal_batch_size=4,
        return_convergence_delta=True,
    )
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].tolist())
    contributions = attribution.sum(dim=-1)[0].tolist()
    return {
        "target": "attack_logit_minus_benign_logit",
        "tokens": [
            {"token": token, "contribution": value}
            for token, value, special in zip(tokens, contributions, special_tokens_mask[0].tolist())
            if not special
        ],
        "convergence_delta": delta.item(),
    }


def write_explanation(path, result):
    gradients = result["integrated_gradients"]
    tokens = gradients["tokens"]
    scale = max((abs(token["contribution"]) for token in tokens), default=0.0) or 1.0
    spans = []
    for token in tokens:
        value = token["contribution"]
        color = "234, 88, 12" if value >= 0 else "37, 99, 235"
        opacity = 0.12 + 0.58 * abs(value) / scale
        spans.append(
            f'<span title="{value:+.5f}" style="background:rgba({color},{opacity:.3f})">'
            f'{escape(token["token"])}</span>'
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<title>DistilBERT token contributions</title>'
        '<style>body{font:16px system-ui;margin:3rem;max-width:60rem}'
        'section{display:flex;flex-wrap:wrap;gap:.35rem}'
        'span{padding:.2rem .35rem;border-radius:.25rem}</style>'
        '<h1>DistilBERT token contributions</h1>'
        f'<p>{result["label"]} · Attack score {result["attack_score"]:.3f}</p>'
        '<p>Orange raises the attack logit margin. Blue lowers it. Hover for the value.</p>'
        f'<section>{"".join(spans)}</section>'
        f'<p>Convergence delta: {gradients["convergence_delta"]:+.5g}</p></html>',
        encoding="utf-8",
    )


def predict(args):
    settings = json.loads((args.run_dir / "metrics.json").read_text(encoding="utf-8"))
    threshold = settings["threshold"]
    baseline = joblib.load(args.run_dir / "tfidf_lr.joblib")
    model_path = args.run_dir / "distilbert"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, local_files_only=True
    ).to(args.device).eval()
    inputs = tokenizer(
        args.text,
        truncation=True,
        max_length=settings["max_length"],
        return_special_tokens_mask=True,
        return_tensors="pt",
    ).to(args.device)
    special_tokens_mask = inputs.pop("special_tokens_mask")
    with torch.no_grad():
        attack_score = model(**inputs).logits.softmax(dim=-1)[0, 1].item()
    result = {
        "threshold": threshold,
        "tfidf_lr": prediction(baseline.predict_proba([args.text])[0, 1], threshold),
        "distilbert": prediction(attack_score, threshold),
    }
    if args.explain or args.explanation_html:
        result["distilbert"]["integrated_gradients"] = explain(
            model,
            tokenizer,
            inputs["input_ids"],
            inputs["attention_mask"],
            special_tokens_mask,
            args.ig_steps,
        )
    if args.explanation_html:
        write_explanation(args.explanation_html, result["distilbert"])
    print(json.dumps(result, indent=2, ensure_ascii=False))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train both models and evaluate fixed splits")
    for name in ("train", "validation", "test"):
        train_parser.add_argument(f"--{name}", type=Path, required=True, metavar="CSV")
    train_parser.add_argument("--base-model", type=Path, default=DEFAULT_MODEL)
    train_parser.add_argument("--epochs", type=positive_int, default=3)
    train_parser.add_argument("--batch-size", type=positive_int, default=8)
    train_parser.add_argument("--max-length", type=positive_int, default=256)
    train_parser.add_argument("--learning-rate", type=float, default=2e-5)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.set_defaults(run=train)
    predict_parser = commands.add_parser("predict", help="Score text with both trained models")
    predict_parser.add_argument("--text", required=True)
    predict_parser.add_argument("--explain", action="store_true")
    predict_parser.add_argument("--explanation-html", type=Path)
    predict_parser.add_argument("--ig-steps", type=positive_int, default=32)
    predict_parser.set_defaults(run=predict)
    for subparser in (train_parser, predict_parser):
        subparser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
        subparser.add_argument("--device", choices=("cuda", "cpu"))
    args = parser.parse_args()
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or run src/torch_check.py.")
    if args.command == "predict" and not args.text.strip():
        parser.error("--text must contain non-whitespace characters.")
    if args.command == "train" and (args.max_length < 3 or not 0 < args.learning_rate < float("inf")):
        parser.error("--max-length must be at least 3 and --learning-rate must be positive and finite.")
    try:
        args.run(args)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
