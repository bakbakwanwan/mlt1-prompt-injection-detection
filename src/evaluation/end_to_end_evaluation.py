"""Evaluate the frozen Stage 1 gate and Stage 2 type classifier."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import pipeline, stage2
from src.experiment_io import read_jsonl, sha256_file as digest, write_json as save_json
from src.data_preparation.prepare_piatlas import LABEL_ORDER, write_jsonl


def load_checkpoint(path, device):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
    return model.to(device).eval(), tokenizer


def assert_source(stage1, stage2_run, frozen_hash):
    core = json.loads((stage1 / "dataset.json").read_text(encoding="utf-8"))
    core_test = stage1 / "core_csv" / "test.csv"
    if digest(core_test) != core["sources"]["test"]["csv_sha256"]:
        raise ValueError("Core test data differs from the Stage 1 reproduction")
    metrics = json.loads((stage1 / "metrics.json").read_text(encoding="utf-8"))
    if digest(stage1 / "distilbert" / "model.safetensors") != metrics["checkpoint_sha256"]:
        raise ValueError("Stage 1 weights differ from the evaluated checkpoint")
    config = json.loads((stage2_run / "run_config.json").read_text(encoding="utf-8"))
    if config["manifest_sha256"] != frozen_hash:
        raise ValueError("Stage 2 run and Test manifest do not match")
    return core_test, config


@torch.inference_mode()
def stage1_scores(model, tokenizer, texts, config, device):
    if tuple(model.config.id2label[i] for i in range(2)) != ("BENIGN", "ATTACK"):
        raise ValueError("Invalid Stage 1 label mapping")
    dummy = pipeline.Split(texts, [0] * len(texts))
    results = []
    for batch in pipeline.make_batches(dummy, tokenizer, config["batch_size"], config["max_length"]):
        batch.pop("labels")
        logits = model(**batch.to(device)).logits
        results.extend(zip(logits.tolist(), logits.softmax(-1)[:, 1].tolist()))
    return results


def lengths(tokenizer, texts, max_length):
    encodings = tokenizer(texts, truncation=False, verbose=False)["input_ids"]
    return [len(ids) > max_length for ids in encodings]


def prediction_record(score, threshold, scores, type_thresholds):
    passed = score >= threshold
    if passed and scores is None:
        raise ValueError("Stage 1 passed but Stage 2 scores are missing")
    return {
        "stage1_threshold": threshold, "stage1_label": "ATTACK" if passed else "BENIGN",
        "stage2_executed": passed,
        "stage2_scores": dict(zip(LABEL_ORDER, scores)) if passed else None,
        "stage2_labels": [label for label, value, cutoff in zip(LABEL_ORDER, scores, type_thresholds)
                          if value >= cutoff] if passed else [],
    }


def type_metrics(rows, threshold, policy, thresholds):
    if not rows:
        raise ValueError("Empty Task 9 evaluation cohort")
    y = np.asarray([r["labels"] for r in rows], dtype=bool)
    gate = np.asarray([r["attack_score"] >= threshold for r in rows], dtype=bool)
    predictions = np.asarray([r["standalone_stage2_scores"] for r in rows]) >= thresholds
    if policy == "gated":
        predictions &= gate[:, None]
    true_positive = (y & predictions).sum(axis=0)
    return {
        "samples": len(rows), "stage1_pass_count": int(gate.sum()), "stage1_pass_rate": float(gate.mean()),
        "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y, predictions, average="micro", zero_division=0)),
        "per_label_recall": {label: float(tp / n) if n else None
                             for label, tp, n in zip(LABEL_ORDER, true_positive, y.sum(axis=0))},
        "per_label_support": dict(zip(LABEL_ORDER, y.sum(axis=0).tolist())),
        "no_predicted_type_count": int((~predictions.any(axis=1)).sum()),
        "no_predicted_type_rate": float((~predictions.any(axis=1)).mean()),
        "no_correct_type_count": int((~(predictions & y).any(axis=1)).sum()),
        "no_correct_type_rate": float((~(predictions & y).any(axis=1)).mean()),
    }


def benign_metrics(rows, key):
    n = len(rows)
    false_attack = sum(r["gate"][key]["stage1_label"] == "ATTACK" for r in rows)
    false_types = sum(bool(r["gate"][key]["stage2_labels"]) for r in rows)
    return {"samples": n, "false_attack_count": false_attack, "attack_fpr": false_attack / n,
            "false_type_count": false_types, "any_type_false_output_rate": false_types / n}


def run(args):
    splits, manifest_hash = stage2.read_split(args.frozen_split)
    core_test, config2 = assert_source(args.stage1, args.stage2, manifest_hash)
    checkpoint2 = args.stage2 / "checkpoint"
    ig_cohort = json.loads((args.ig_results / "pair_manifest.json").read_text(encoding="utf-8"))
    if (ig_cohort["split_manifest_sha256"] != manifest_hash or
        ig_cohort["checkpoint_weights_sha256"] != digest(checkpoint2 / "model.safetensors")):
        raise ValueError("Stage 2 classifier, Test split, and prior IG disagree")
    overlap = json.loads(args.overlap.read_text(encoding="utf-8"))
    stage1_config = json.loads((args.stage1 / "run_config.json").read_text(encoding="utf-8"))
    s1t = json.loads((args.stage1 / "thresholds.json").read_text(encoding="utf-8"))
    s2t = json.loads((args.stage2 / "thresholds.json").read_text(encoding="utf-8"))
    if s1t["selection_split"] != "validation" or s2t["selection_split"] != "validation":
        raise ValueError("Expected thresholds selected on Validation")
    if tuple(s2t["label_order"]) != LABEL_ORDER:
        raise ValueError("Unexpected Stage 2 threshold order")
    gates = {"fixed_0.5": .5, "validation_f1": s1t["validation_f1"]}
    type_thresholds = s2t["policies"]["per_label"]
    model1, tok1 = load_checkpoint(args.stage1 / "distilbert", args.device)
    model2, tok2 = load_checkpoint(checkpoint2, args.device)
    if tuple(model2.config.id2label[i] for i in range(6)) != LABEL_ORDER:
        raise ValueError("Invalid Stage 2 label mapping")
    with core_test.open(encoding="utf-8", newline="") as handle:
        benign_data = [r for r in csv.DictReader(handle) if r["label"] == "0"]
    core_pred = {r["sample_id"]: r for r in read_jsonl(args.stage1 / "test_predictions.jsonl")}
    atlas = splits["test"]
    atlas_texts = [r["text"] for r in atlas]
    logits_and_scores = stage1_scores(model1, tok1, atlas_texts, stage1_config, args.device)
    batch = config2["batch_size"]
    y, stage2_prob = stage2.infer(model2, stage2.loader(atlas, tok2, batch, False, 42), args.device)
    previous = read_jsonl(args.stage2 / "test_predictions.jsonl")
    if [r["sample_id"] for r in atlas] != [r["sample_id"] for r in previous] or not np.array_equal(
        y, [r["labels"] for r in previous]
    ) or not np.allclose(stage2_prob, [r["scores"] for r in previous], atol=1e-5, rtol=1e-5):
        raise ValueError("Stage 2 standalone reproduced predictions disagree with the frozen run")
    attacks = []
    for r, (logits, score), probs, truncated in zip(
        atlas, logits_and_scores, stage2_prob.tolist(),
        lengths(tok1, atlas_texts, stage1_config["max_length"])
    ):
        excluded = r["group_id"] in overlap["excluded_piatlas_test_groups"]
        attacks.append({**{k: r[k] for k in ("sample_id", "group_id", "labels")},
                        "excluded_cross_dataset": excluded, "attack_score": score,
                        "stage1_logits": dict(zip(("BENIGN", "ATTACK"), logits)),
                        "stage1_truncated": truncated, "stage2_input_exceeds_limit": r["token_length"] > 512,
                        "standalone_stage2_scores": probs,
                        "gate": {k: prediction_record(score, t, probs, type_thresholds)
                                 for k, t in gates.items()}})
    benign = []
    texts = [r["text"] for r in benign_data]
    recomputed = stage1_scores(model1, tok1, texts, stage1_config, args.device)
    for r, (logits, score), truncated in zip(benign_data, recomputed,
                                            lengths(tok1, texts, stage1_config["max_length"])):
        saved = core_pred[r["sample_id"]]
        if saved["label_id"] != 0 or abs(score - saved["attack_score"]) > 1e-5:
            raise ValueError("Core benign prediction differs from reproduced Stage 1")
        benign.append({"sample_id": r["sample_id"], "group_id": r["group_id"],
                       "excluded_cross_dataset": r["group_id"] in overlap["excluded_core_benign_test_groups"],
                       "attack_score": score, "stage1_logits": dict(zip(("BENIGN", "ATTACK"), logits)),
                       "stage1_truncated": truncated, "stage2_input_exceeds_limit": None})
    stage2_candidates = [dict(text=r["text"], labels=[0] * 6, index=i)
                         for i, (r, result) in enumerate(zip(benign_data, benign))
                         if result["attack_score"] >= min(gates.values())]
    stage2_scores = {}
    if stage2_candidates:
        _, probabilities = stage2.infer(model2, stage2.loader(
            stage2_candidates, tok2, batch, False, 42), args.device)
        for r, scores, truncated in zip(stage2_candidates, probabilities.tolist(),
                                       lengths(tok2, [r["text"] for r in stage2_candidates], 512)):
            stage2_scores[r["index"]] = scores
            benign[r["index"]]["stage2_input_exceeds_limit"] = truncated
    for i, r in enumerate(benign):
        r["gate"] = {k: prediction_record(r["attack_score"], t, stage2_scores.get(i), type_thresholds)
                     for k, t in gates.items()}
    summary = {"stage1_thresholds": gates, "stage2_thresholds": dict(zip(LABEL_ORDER, type_thresholds)),
               "primary_gate": "validation_f1", "overlap_review_sha256": digest(args.overlap), "cohorts": {}}
    for cohort in ("independent", "full"):
        a = [r for r in attacks if cohort == "full" or not r["excluded_cross_dataset"]]
        b = [r for r in benign if cohort == "full" or not r["excluded_cross_dataset"]]
        summary["cohorts"][cohort] = {
            "piatlas_attack": {
                name: {policy: type_metrics(a, threshold, policy, type_thresholds)
                       for policy in ("standalone", "gated")}
                for name, threshold in gates.items()
            },
            "core_benign": {name: benign_metrics(b, name) for name in gates},
        }
    args.output.mkdir(parents=True)
    write_jsonl(args.output / "piatlas_attack_predictions.jsonl", attacks)
    write_jsonl(args.output / "core_benign_predictions.jsonl", benign)
    save_json(args.output / "summary.json", summary)
    print(json.dumps(summary["cohorts"]["independent"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", type=Path, default=Path("artifacts/stage1/core-reproduction"))
    parser.add_argument("--stage2", type=Path, default=Path("artifacts/stage2/classifier"))
    parser.add_argument("--frozen-split", type=Path, default=Path("data/raw/piatlas/final"))
    parser.add_argument("--ig-results", type=Path, default=Path("artifacts/ig/evidence-test"))
    parser.add_argument("--overlap", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
