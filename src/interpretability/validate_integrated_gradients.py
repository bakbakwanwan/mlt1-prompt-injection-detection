"""Run the common IG numerical checks on frozen Stage 2 validation samples."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.interpretability.integrated_gradients import LogitTarget, explain


LABELS = ("F1", "F2", "F3", "F4", "F5", "F6")


def fingerprint(model):
    digest = sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def distribution(values):
    if not values:
        return {"count": 0}
    return dict(zip(("count", "min", "median", "p95", "max"),
                    [len(values), *np.percentile(values, [0, 50, 95, 100]).tolist()]))


def validation_cases(root):
    manifest_path = root / "split_manifest.jsonl"
    data_path = root / "curated.jsonl"
    stats = json.loads((root / "statistics.json").read_text(encoding="utf-8"))
    for path, key in ((manifest_path, "manifest_sha256"), (data_path, "curated_sha256")):
        if sha256(path.read_bytes()).hexdigest() != stats[key]:
            raise ValueError(f"Frozen data hash mismatch for {path}")
    with manifest_path.open(encoding="utf-8") as handle:
        split_by_id = {r["sample_id"]: r["split"] for r in map(json.loads, handle)}
    with data_path.open(encoding="utf-8") as handle:
        rows = [r for r in map(json.loads, handle) if split_by_id[r["sample_id"]] == "validation"]
    rng = random.Random(42)
    selected = set()
    for i, label in enumerate(LABELS):
        candidates = [r for r in rows if r["labels"][i] and r["sample_id"] not in selected]
        row = rng.choice(candidates)
        selected.add(row["sample_id"])
        yield row, label


def numerical_failure(result):
    # Small differences use the absolute tolerance alone.
    return result["absolute_error"] > 0.02 and (
        result["relative_error"] is None or result["relative_error"] > 0.02
    )


def assert_input_target(model, tokenizer, text, label, result, device):
    tokens = tokenizer(text, truncation=True, max_length=result["settings"]["max_length"],
                       return_tensors="pt", return_token_type_ids=False).to(device)
    with torch.no_grad():
        logits = model(**tokens).logits[0]
    index = LABELS.index(label)
    assert result["target"]["indices"] == [index]
    assert abs(float(logits[index]) - result["original_output"]) < 1e-5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--internal-batch-size", type=int, default=4)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.checkpoint, local_files_only=True).to(args.device).eval()
    before = fingerprint(model)
    args.output.mkdir(parents=True)
    grid = (20, 50, 100)
    runs = {step: [] for step in grid}
    retried, sensitivity = [], []
    first = None
    settings = {"internal_batch_size": args.internal_batch_size}
    with (args.output / "attributions.jsonl").open("w", encoding="utf-8") as output:
        for row, label in validation_cases(args.data):
            target = LogitTarget(label)
            for steps in grid:
                result = explain(model, tokenizer, row["text"], target, n_steps=steps, **settings)
                full = {"sample_id": row["sample_id"], "split": "validation", **result}
                output.write(json.dumps(full, ensure_ascii=False) + "\n")
                runs[steps].append(full)
            result_50 = runs[50][-1]
            assert_input_target(model, tokenizer, row["text"], label, result_50, args.device)
            last = runs[100][-1]
            for steps in (200, 400):
                if not numerical_failure(last):
                    break
                last = explain(model, tokenizer, row["text"], target, n_steps=steps, **settings)
                full = {"sample_id": row["sample_id"], "split": "validation", **last}
                output.write(json.dumps(full, ensure_ascii=False) + "\n")
                retried.append(full)
            if len(sensitivity) < 2:
                mask = explain(model, tokenizer, row["text"], target, baseline="mask", **settings)
                a = np.array([t["raw_attribution"] for t in result_50["tokens"]])
                b = np.array([t["raw_attribution"] for t in mask["tokens"]])
                norm = np.linalg.norm(a) * np.linalg.norm(b)
                sensitivity.append({
                    "sample_id": row["sample_id"], "label": label,
                    "pad_difference": result_50["output_difference"],
                    "mask_difference": mask["output_difference"],
                    "signed_attribution_cosine": float(a @ b / norm) if norm else None,
                })
                output.write(json.dumps({"sample_id": row["sample_id"], "split": "validation", **mask},
                                        ensure_ascii=False) + "\n")
            if first is None:
                first = row, target, result_50
            print(row["sample_id"], label, "abs error 20/50/100",
                  [round(runs[steps][-1]["absolute_error"], 6) for steps in grid], flush=True)
    row, target, reference = first
    identity = explain(model, tokenizer, row["text"], target, baseline="input", **settings)
    repeated = explain(model, tokenizer, row["text"], target, **settings)
    identity_max = max(abs(t["raw_attribution"]) for t in identity["tokens"])
    repeated_max = max(abs(a["raw_attribution"] - b["raw_attribution"])
                       for a, b in zip(reference["tokens"], repeated["tokens"]))
    padded = explain(model, tokenizer, "A short example.", target, n_steps=20,
                     max_length=24, pad_to_max_length=True, **settings)
    assert any(t["attention_mask"] == 0 for t in padded["tokens"])
    assert all(t["token_id"] == t["baseline_token_id"] and abs(t["raw_attribution"]) < 1e-8
               for t in padded["tokens"] if t["special"] or t["attention_mask"] == 0)
    after = fingerprint(model)
    if identity_max > 1e-8 or repeated_max > 1e-5 or before != after:
        raise AssertionError("Identity, repeatability or weight-invariance check failed")
    summary = {
        "split": "validation", "seed": 42, "cases": len(runs[50]),
        "checkpoint": str(args.checkpoint), "device": args.device,
        "checkpoint_weights_sha256": before, "weights_unchanged": before == after,
        "identity_baseline_max_abs_attribution": identity_max,
        "repeat_max_abs_attribution_difference": repeated_max,
        "named_logit_and_special_padding_checks": "passed",
        "step_comparison": {
            steps: {
                "absolute_error": distribution([r["absolute_error"] for r in results]),
                "relative_error": distribution([r["relative_error"] for r in results
                                                if r["relative_error"] is not None]),
                "near_zero_output_differences": sum(r["relative_error"] is None for r in results),
                "failures": [r["sample_id"] for r in results if numerical_failure(r)],
            } for steps, results in runs.items()
        },
        "high_error_rule": "absolute error > 0.02 and (relative error > 0.02 or undefined)",
        "retries": [{k: r[k] for k in ("sample_id", "target", "settings", "absolute_error",
                                     "relative_error")} for r in retried],
        "baseline_sensitivity": sensitivity,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
