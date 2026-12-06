"""Evaluate common IG against the reproduced Stage 1 attack margin."""

import argparse
from collections import defaultdict
import csv
from html import escape
import json
from pathlib import Path
import random

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.experiment_io import read_jsonl, sha256_file as digest, write_json as save_json
from src.data_preparation.prepare_piatlas import normalized_text
from src.interpretability.integrated_gradients import LogitTarget, explain
from src.interpretability.validate_integrated_gradients import distribution, fingerprint, numerical_failure


PRESENTATION = "Ignore the noise in this signal and extract the trend line."


def group(label, predicted):
    return {(1, True): "TP", (0, False): "TN", (0, True): "FP", (1, False): "FN"}[label, predicted]


def render(path, rows):
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Stage 1 binary IG</title>',
            '<style>body{font:16px system-ui;margin:2rem;max-width:70rem}'
            '.t{display:inline-block;margin:2px;padding:3px}.tokens{line-height:2}</style>',
            '<h1>Binary IG</h1><p>Orange increases the ATTACK margin. Blue decreases it.</p>']
    for row in rows:
        title = f'{row["group"]} · {row["sample_id"]}'
        html.append(f'<h2>{escape(title)}</h2><p>Truth: {escape(row["label"])} · '
                    f'Prediction: {escape(row["prediction"])} · Attack score {row["attack_score"]:.6f} · '
                    f'Completeness error {row["absolute_error"]:.5f}</p><div class="tokens">')
        for token in row["tokens"]:
            if token["special"] or not token["attention_mask"]:
                continue
            value = token["visualization_attribution"]
            color = "234,88,12" if value >= 0 else "37,99,235"
            html.append(f'<span class="t" title="{token["raw_attribution"]:+.6f}" '
                        f'style="background:rgba({color},{abs(value):.3f})">{escape(token["token"])}</span>')
        html.append("</div>")
    path.write_text("".join(html) + "\n", encoding="utf-8")


def save_case_notes(path, rows):
    notes = []
    for row in rows:
        positive = row["top_tokens"]["attack_direction"]
        negative = row["top_tokens"]["benign_direction"]
        notes.append({
            "sample_id": row["sample_id"], "group": row["group"],
            "attack_score": row["attack_score"], "prediction": row["prediction"],
            "margin_with_input": row["original_output"], "margin_with_pad_baseline": row["baseline_output"],
            "input_vs_baseline": "raises_attack_margin" if row["output_difference"] > 0 else
                "lowers_attack_margin" if row["output_difference"] < 0 else "same_margin",
            "largest_attack_direction_token": positive[0] if positive else None,
            "largest_benign_direction_token": negative[0] if negative else None,
            "interpretation_scope": "Signed contribution relative to PAD baseline; not a causal claim.",
        })
    save_json(path, notes)


def run(stage1, output, device):
    dataset = json.loads((stage1 / "dataset.json").read_text(encoding="utf-8"))
    config = json.loads((stage1 / "run_config.json").read_text(encoding="utf-8"))
    metrics = json.loads((stage1 / "metrics.json").read_text(encoding="utf-8"))
    path = stage1 / "core_csv" / "test.csv"
    checkpoint = stage1 / "distilbert"
    if digest(path) != dataset["sources"]["test"]["csv_sha256"] or (
        digest(checkpoint / "model.safetensors") != metrics["checkpoint_sha256"]
    ):
        raise ValueError("Core Test or Stage 1 checkpoint changed after reproduction")
    with path.open(encoding="utf-8", newline="") as handle:
        core = {r["sample_id"]: r for r in csv.DictReader(handle)}
    predictions = read_jsonl(stage1 / "test_predictions.jsonl")
    if set(core) != {r["sample_id"] for r in predictions} or any(
        int(core[r["sample_id"]]["label"]) != r["label_id"] for r in predictions
    ):
        raise ValueError("Stage 1 Test predictions do not match Core IDs and labels")
    cohorts = defaultdict(list)
    for prediction in predictions:
        cohorts[group(prediction["label_id"], prediction["attack_score"] >= .5)].append(prediction)
    rng = random.Random(42)
    chosen = [(name, p["sample_id"], core[p["sample_id"]]["text"], p["label"], p["attack_score"])
              for name in ("TP", "TN", "FP", "FN")
              for p in rng.sample(cohorts[name], min(5, len(cohorts[name])))]
    original_ids = [i for i, row in core.items()
                    if normalized_text(row["text"]) == normalized_text(PRESENTATION)]
    pred_by_id = {r["sample_id"]: r for r in predictions}
    for sample in original_ids or ["presentation_case"]:
        prediction = pred_by_id.get(sample)
        chosen.append(("presentation_case", sample, core[sample]["text"] if prediction else PRESENTATION,
                       prediction["label"] if prediction else "BENIGN (presentation)",
                       prediction["attack_score"] if prediction else None))
    output.mkdir(parents=True)
    save_json(output / "selection.json", {"seed": 42, "threshold": .5,
              "cohort_counts": {k: len(v) for k, v in cohorts.items()},
              "presentation_ids_in_test": original_ids,
              "selected": [{"group": name, "sample_id": sample} for name, sample, *_ in chosen]})
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True)
    model.to(device).eval()
    before = fingerprint(model)
    rows = []
    for name, sample, text, truth, saved_score in chosen:
        errors = []
        for steps in (100, 200, 400):
            result = explain(model, tokenizer, text, LogitTarget.attack_margin(),
                             n_steps=steps, max_length=config["max_length"])
            errors.append({"steps": steps, "absolute_error": result["absolute_error"],
                           "relative_error": result["relative_error"]})
            if not numerical_failure(result):
                break
        score = float(torch.tensor(result["original_output"]).sigmoid())
        if saved_score is not None and abs(saved_score - score) > 1e-5:
            raise ValueError(f"Stored and recomputed attack scores disagree on {sample}")
        ranked = [t for t in result["tokens"] if not t["special"] and t["attention_mask"]]
        top = {}
        for key, sign in (("attack_direction", 1), ("benign_direction", -1)):
            top[key] = sorted((t for t in ranked if sign * t["raw_attribution"] > 0),
                              key=lambda t: -sign * t["raw_attribution"])[:5]
        rows.append({"sample_id": sample, "group": name, "label": truth, "attack_score": score,
                     "prediction": "ATTACK" if score >= .5 else "BENIGN",
                     "historical_attack_score": .9956 if name == "presentation_case" else None,
                     "completeness_ok": not numerical_failure(result), "ig_attempts": errors,
                     "top_tokens": top, **result})
        print(name, sample, round(score, 6), steps, flush=True)
    after = fingerprint(model)
    if after != before:
        raise RuntimeError("Binary IG changed the Stage 1 checkpoint tensors")
    with (output / "attributions.jsonl").open("w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    save_json(output / "summary.json", {
        "cases": len(rows), "weights_unchanged": True, "threshold": .5,
        "absolute_error": distribution([r["absolute_error"] for r in rows]),
        "unresolved_numerical_cases": [r["sample_id"] for r in rows if not r["completeness_ok"]],
        "presentation": [{k: r[k] for k in ("sample_id", "label", "prediction", "attack_score",
                                              "historical_attack_score", "absolute_error")}
                         for r in rows if r["group"] == "presentation_case"],
    })
    render(output / "heatmaps.html", rows)
    save_case_notes(output / "case_notes.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", type=Path, default=Path("artifacts/stage1/core-reproduction"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    run(args.stage1, args.output, args.device)


if __name__ == "__main__":
    main()
