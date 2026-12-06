"""Measure per-class Integrated Gradients alignment to PIAtlas quote spans."""

import argparse
from collections import Counter, defaultdict
import hashlib
from html import escape
import json
from pathlib import Path
import random
import time

import numpy as np
from sklearn.metrics import average_precision_score
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data_preparation.prepare_piatlas import LABEL_ORDER
from src.interpretability.integrated_gradients import LogitTarget, explain
from src.stage2 import read_split
from src.interpretability.validate_integrated_gradients import numerical_failure


SEED = 42
RANDOM_TRIALS = 1_000
BOOTSTRAP_TRIALS = 1_000
MAX_LENGTH = 512


def pair_seed(sample_id, label):
    digest = hashlib.sha256(f"{SEED}/{sample_id}/{label}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def build_mask(record, label, tokens):
    """Union valid quote spans and mark subwords with any character overlap."""
    items = [item for item in record["evidence"] if item["class"] == label]
    if not items:
        return None, ["no_evidence"]
    problems, spans = set(), set()
    for item in items:
        status = item["match_status"]
        if status.endswith("_ambiguous"):
            problems.add("ambiguous_quote")
            continue
        if status != "exact_unique" or len(item["spans"]) != 1:
            problems.add("non_verbatim_or_unresolved_quote")
            continue
        start, end = item["spans"][0]
        if not 0 <= start < end <= len(record["text"]) or record["text"][start:end] != item["quote"]:
            problems.add("invalid_span")
            continue
        if record["text"].find(item["quote"]) != start or record["text"].find(
            item["quote"], start + 1
        ) != -1:
            problems.add("ambiguous_quote")
            continue
        trim = item["truncation_512"]
        if trim != ["retained"]:
            problems.add("truncated_evidence" if any(s in {"partial", "removed"} for s in trim)
                         else "missing_truncation_metadata")
            continue
        spans.add((start, end))
    if problems:
        return None, sorted(problems)
    mask = [any(start < b and end > a for start, end in spans) for a, b in tokens]
    if not any(mask):
        return None, ["no_evidence_tokens"]
    if all(mask):
        return None, ["all_tokens_evidence"]
    return mask, []


def select_pairs(records, tokenizer, limit):
    chosen, audited, by_label = [], [], defaultdict(list)
    for record in records:
        encoding = tokenizer(record["text"], truncation=True, max_length=MAX_LENGTH,
                             return_offsets_mapping=True, return_special_tokens_mask=True)
        content = [(token, tuple(offset)) for token, offset, special in zip(
            encoding["input_ids"], encoding["offset_mapping"], encoding["special_tokens_mask"]
        ) if not special and offset[1] > offset[0]]
        for label, present in zip(LABEL_ORDER, record["labels"]):
            if not present:
                continue
            mask, reasons = build_mask(record, label, [offset for _, offset in content])
            row = {"sample_id": record["sample_id"], "group_id": record["group_id"],
                   "label": label, "split": record["split"], "exclusion_reasons": reasons,
                   "eligible": not reasons, "selected": False}
            audited.append(row)
            if not reasons:
                by_label[label].append((row, record, content, mask))
    for label in LABEL_ORDER:
        candidates = by_label[label]
        rng = random.Random(pair_seed("selection", label))
        selected = (rng.sample(candidates, limit)
                    if limit is not None and len(candidates) > limit else candidates)
        for pair in sorted(selected, key=lambda x: x[0]["sample_id"]):
            pair[0]["selected"] = True
            chosen.append(pair)
    return chosen, audited


def token_ap(mask, scores, seed):
    truth = np.asarray(mask, dtype=bool)
    if len(truth) != len(scores) or not truth.any() or truth.all():
        raise ValueError("AP requires both evidence and non-evidence tokens")
    ig = float(average_precision_score(truth, scores))
    rng = np.random.default_rng(seed)
    # Each row is an independently sampled permutation, with no score ties.
    ranked = truth[np.argsort(rng.random((RANDOM_TRIALS, truth.size)), axis=1)]
    precision_at_rank = np.cumsum(ranked, axis=1) / np.arange(1, truth.size + 1)
    random_ap = float((precision_at_rank * ranked).sum(axis=1).mean() / truth.sum())
    return {"ig_ap": ig, "random_ap": random_ap, "delta_ap": ig - random_ap}


def explain_with_batch_limit(model, tokenizer, record, label, steps, batch_size):
    while True:
        try:
            return explain(model, tokenizer, record["text"], LogitTarget(label), n_steps=steps,
                           internal_batch_size=batch_size)
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
        torch.cuda.empty_cache()
        batch_size //= 2


def average(rows):
    return {"pairs": len(rows), **{
        k: float(np.mean([r[k] for r in rows])) if rows else None
        for k in ("ig_ap", "random_ap", "delta_ap")
    }}


def group_bootstrap(rows):
    groups = sorted({r["group_id"] for r in rows})
    lookup = {g: i for i, g in enumerate(groups)}
    totals = np.zeros((len(groups), len(LABEL_ORDER)), dtype=float)
    counts = np.zeros_like(totals)
    for row in rows:
        index = (lookup[row["group_id"]], LABEL_ORDER.index(row["label"]))
        totals[index] += row["delta_ap"]
        counts[index] += 1
    rng = np.random.default_rng(SEED)
    estimates = []
    for _ in range(BOOTSTRAP_TRIALS):
        indices = rng.integers(len(groups), size=len(groups))
        denominators = counts[indices].sum(axis=0)
        if np.all(denominators):
            estimates.append(float(np.mean(totals[indices].sum(axis=0) / denominators)))
    return {"groups": len(groups), "usable_replicates": len(estimates),
            "macro_delta_ap_ci95": np.percentile(estimates, [2.5, 97.5]).tolist()
            if estimates else None}


def summary(audit, rows):
    evaluable = [r for r in rows if r["ig_ap"] is not None]
    per_label = {}
    for label in LABEL_ORDER:
        candidates = [r for r in audit if r["label"] == label]
        eligible = sum(r["eligible"] for r in candidates)
        kind = [r for r in evaluable if r["label"] == label]
        per_label[label] = {
            "support": len(candidates), "eligible": eligible,
            "selected": sum(r["selected"] for r in candidates),
            "exclusions": dict(Counter(reason for r in candidates for reason in r["exclusion_reasons"])),
            "exclusion_rate": (len(candidates) - eligible) / len(candidates) if candidates else None,
            "scored": average(kind),
            "detected": average([r for r in kind if r["predicted"]]),
            "missed": average([r for r in kind if not r["predicted"]]),
        }
    return {"per_label": per_label, "all_pairs": average(evaluable),
            "macro": {metric: float(np.mean([s["scored"][metric] for s in per_label.values()]))
                      if all(s["scored"][metric] is not None for s in per_label.values()) else None
                      for metric in ("ig_ap", "random_ap", "delta_ap")},
            "detected": average([r for r in evaluable if r["predicted"]]),
            "missed": average([r for r in evaluable if not r["predicted"]]),
            "group_bootstrap": group_bootstrap(evaluable) if evaluable else None,
            "numerical_failures": sum(r["ig_ap"] is None for r in rows),
            "steps_used": dict(Counter(r["steps"] for r in rows))}


def write_heatmaps(path, examples):
    html = ['<!doctype html><html lang="en"><meta charset="utf-8">',
            '<title>Per-label IG evidence alignment</title>',
            '<style>body{font:16px system-ui;margin:2rem;max-width:75rem}'
            '.tokens{line-height:2.3}.tok{padding:2px 3px;margin:1px;display:inline-block}'
            '.evidence{border-bottom:2px solid #212121}</style>',
            '<h1>Per-label IG evidence alignment</h1><p>Orange and blue indicate signed '
            'contributions. Underlined tokens overlap annotated evidence. '
            'Evidence comes from LLM-generated annotations.</p>']
    for row, tokens in examples:
        html.append(f'<h2>{escape(row["label"])} · {escape(row["sample_id"])}</h2>'
                    f'<p>IG AP {row["ig_ap"]:.3f}, random AP {row["random_ap"]:.3f}, '
                    f'detected {row["predicted"]}</p><div class="tokens">')
        for t in tokens:
            score = t["visualization_attribution"]
            color = "234,88,12" if score >= 0 else "37,99,235"
            css = "tok evidence" if t["evidence"] else "tok"
            html.append(f'<span class="{css}" style="background:rgba({color},{abs(score):.3f})" '
                        f'title="{t["raw_attribution"]:+.6f}">{escape(t["token"])}</span>')
        html.append("</div>")
    path.write_text("".join(html) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--stage2-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--limit-per-label", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.limit_per_label is not None and args.limit_per_label < 1:
        parser.error("limit-per-label must be positive")
    limit = args.limit_per_label or (10 if args.split == "validation" else None)
    start = time.perf_counter()
    splits, manifest_hash = read_split(args.data)
    checkpoint = args.stage2_run / "checkpoint"
    run = json.loads((args.stage2_run / "run_config.json").read_text(encoding="utf-8"))
    if run["manifest_sha256"] != manifest_hash:
        raise ValueError("The Stage 2 checkpoint was trained on a different manifest")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, use_fast=True)
    pairs, audit = select_pairs(splits[args.split], tokenizer, limit)
    args.output.mkdir(parents=True)
    with (checkpoint / "model.safetensors").open("rb") as handle:
        weights_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    (args.output / "pair_manifest.json").write_text(json.dumps(
        {"seed": SEED, "split": args.split, "limit_per_label": limit,
         "split_manifest_sha256": manifest_hash, "checkpoint_weights_sha256": weights_hash,
         "pairs": audit}, indent=2
    ) + "\n", encoding="utf-8")
    print(f"Frozen {args.split} alignment selection: {len(pairs)} pairs", flush=True)

    threshold_file = json.loads((args.stage2_run / "thresholds.json").read_text(encoding="utf-8"))
    if tuple(threshold_file["label_order"]) != LABEL_ORDER or threshold_file["selection_split"] != "validation":
        raise ValueError("Expected frozen Validation per-label thresholds in Stage 2 label order")
    thresholds = dict(zip(LABEL_ORDER, threshold_file["policies"]["per_label"]))
    with (args.stage2_run / f"{args.split}_predictions.jsonl").open(encoding="utf-8") as handle:
        predictions = {r["sample_id"]: r for r in map(json.loads, handle)}
    if set(predictions) != {r["sample_id"] for r in splits[args.split]} or any(
        predictions[r["sample_id"]]["labels"] != r["labels"] for r in splits[args.split]
    ):
        raise ValueError("Stage 2 predictions do not match the frozen split")
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True)
    model.to(args.device).eval()
    results, heatmaps = [], []
    illustrated = set()
    with (args.output / "pairs.jsonl").open("w", encoding="utf-8") as handle:
        for i, (meta, record, expected, mask) in enumerate(pairs, 1):
            label = meta["label"]
            errors = []
            batch_size = 16 if len(expected) <= 128 else 8 if len(expected) <= 256 else 4
            for steps in (100, 200, 400):
                ig = explain_with_batch_limit(model, tokenizer, record, label, steps, batch_size)
                errors.append({"steps": steps, "absolute_error": ig["absolute_error"],
                               "relative_error": ig["relative_error"]})
                if not numerical_failure(ig):
                    break
            tokens = [t for t in ig.pop("tokens") if not t["special"]
                      and t["attention_mask"] and t["offset"][1] > t["offset"][0]]
            if expected != [(t["token_id"], tuple(t["offset"])) for t in tokens]:
                raise RuntimeError(f"Token mapping mismatch on {meta['sample_id']}/{label}")
            for token, is_evidence in zip(tokens, mask):
                token["evidence"] = is_evidence
            fixed_pred = predictions[meta["sample_id"]]
            label_index = LABEL_ORDER.index(label)
            score = fixed_pred["scores"][label_index]
            scores = [t["raw_attribution"] for t in tokens]
            failure = numerical_failure(ig)
            aps = (dict.fromkeys(("ig_ap", "random_ap", "delta_ap")) if failure else
                   token_ap(mask, scores, pair_seed(meta["sample_id"], label)))
            row = {**meta, **aps, "steps": steps, "ig_attempts": errors,
                   "score": score, "threshold": thresholds[label],
                   "predicted": bool(fixed_pred["prediction"]["per_label"][label_index]),
                   "evidence_tokens": sum(mask), "content_tokens": len(mask),
                   "status": "numerical_failure" if failure else "ok"}
            results.append(row)
            handle.write(json.dumps({**row, "ig": ig, "tokens": tokens}, ensure_ascii=False) + "\n")
            handle.flush()
            case_type = label, row["predicted"]
            if not failure and case_type not in illustrated:
                illustrated.add(case_type)
                heatmaps.append((row, tokens))
            if i == len(pairs) or i % 50 == 0:
                print(f"{args.split} pairs {i}/{len(pairs)} ({time.perf_counter()-start:.1f}s)",
                      flush=True)
    report = {"split": args.split, "seed": SEED, "random_trials": RANDOM_TRIALS,
              "bootstrap_trials": BOOTSTRAP_TRIALS, "max_length": MAX_LENGTH,
              "split_manifest_sha256": manifest_hash, "checkpoint_weights_sha256": weights_hash,
              "elapsed_seconds": time.perf_counter() - start, **summary(audit, results)}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_heatmaps(args.output / "heatmaps.html", heatmaps)


if __name__ == "__main__":
    main()
