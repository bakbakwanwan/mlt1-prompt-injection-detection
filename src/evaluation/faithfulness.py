"""Score matched MASK perturbations on the fixed Task 6–7 Test cohort."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.evaluation.evidence_alignment import LABEL_ORDER, MAX_LENGTH, pair_seed
from src.experiment_io import sha256_file as file_hash, write_json
from src.interpretability.integrated_gradients import LogitTarget


RATIOS = (.05, .10, .20, .30)
METHODS = ("ig", "random", "evidence")
METRICS = (*METHODS, "ig_minus_random", "evidence_minus_random")
SEED = 42
BOOTSTRAPS = 1_000


def read_cohort(source, checkpoint):
    manifest = json.loads((source / "pair_manifest.json").read_text(encoding="utf-8"))
    if manifest["split"] != "test":
        raise ValueError("Expected the fixed Task 6–7 Test cohort")
    weights = file_hash(checkpoint / "model.safetensors")
    if manifest["checkpoint_weights_sha256"] != weights:
        raise ValueError("Stage 2 weights differ from those used to calculate the stored IG")
    selected = {(p["sample_id"], p["label"]): p for p in manifest["pairs"] if p["selected"]}
    with (source / "pairs.jsonl").open(encoding="utf-8") as handle:
        pairs = list(map(json.loads, handle))
    observed = {(p["sample_id"], p["label"]): p for p in pairs}
    if len(pairs) != len(observed) or observed.keys() != selected.keys():
        raise ValueError("Pair results differ from the frozen alignment cohort")
    if any(p["split"] != "test" or p["group_id"] != selected[key]["group_id"]
           or p["ig"]["settings"]["max_length"] != MAX_LENGTH
           for key, p in observed.items()):
        raise ValueError("Unexpected split, group, or tokenizer settings in saved attributions")
    return manifest, pairs, weights


def make_plan(positions, positive, evidence, seed, repeats):
    """Return independently randomized controls with nested masks across ratios."""
    rng = np.random.default_rng(seed)
    evidence_order = rng.permutation(evidence).tolist()
    random_orders = [rng.permutation(positions).tolist() for _ in range(repeats)]
    for ratio in RATIOS:
        requested = max(1, math.ceil(len(positions) * ratio))
        count = min(requested, len(positive), len(evidence))
        reasons = [name for name, limit in (("positive_ig_shortage", len(positive)),
                                           ("evidence_shortage", len(evidence)))
                   if requested > limit]
        models = {
            "ig": [positive[:count]],
            "random": [order[:count] for order in random_orders],
            "evidence": [evidence_order[:count]],
        } if count else {}
        yield {"ratio": ratio, "requested_k": requested, "k": count,
               "shortage_reasons": reasons, "masks": models}


def align_tokens(pair, tokenizer):
    saved = pair["tokens"]
    text = pair["ig"]["text"]
    encoded = tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt",
                        return_offsets_mapping=True, return_special_tokens_mask=True,
                        return_token_type_ids=False)
    slots = [(i, token, offset) for i, (token, offset, special, attention) in enumerate(zip(
        encoded["input_ids"][0].tolist(), encoded["offset_mapping"][0].tolist(),
        encoded["special_tokens_mask"][0].tolist(), encoded["attention_mask"][0].tolist()
    )) if attention and not special and offset[1] > offset[0]]
    if [(i, o) for _, i, o in slots] != [(t["token_id"], t["offset"]) for t in saved]:
        raise ValueError(f"Token alignment differs for {pair['sample_id']}/{pair['label']}")
    if any(token == tokenizer.mask_token_id for _, token, _ in slots):
        raise ValueError("An existing content MASK would violate the changed-token count")
    positions = [i for i, _, _ in slots]
    ranked = sorted(zip(positions, saved), key=lambda pair: (-pair[1]["raw_attribution"], pair[0]))
    positive = [i for i, token in ranked if token["raw_attribution"] > 0]
    evidence = [i for i, token in zip(positions, saved) if token["evidence"]]
    return encoded["input_ids"][0], encoded["attention_mask"][0], positions, positive, evidence


@torch.inference_mode()
def predict_masks(model, original, attention, masks, mask_id, label_index, device):
    unique = sorted({tuple(sorted(m)) for m in masks})
    ids, mask = original.to(device), attention.to(device)
    scores = {}
    size = 64 if len(original) <= 128 else 16 if len(original) <= 256 else 8
    while unique:
        pending = unique[:size]
        batch = ids.expand(len(pending), -1).clone()
        ri = [i for i, positions in enumerate(pending) for _ in positions]
        ci = [j for positions in pending for j in positions]
        if ci:
            batch[ri, ci] = mask_id
        try:
            logits = model(input_ids=batch, attention_mask=mask.expand(len(pending), -1)).logits
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
        else:
            values = logits[:, label_index].cpu().tolist()
            if not all(math.isfinite(v) for v in values):
                raise ValueError("Nonfinite model logit")
            scores.update(zip(pending, values))
            unique = unique[len(pending):]
            continue
        del batch
        torch.cuda.empty_cache()
        size //= 2
    return scores


def run_pair(pair, model, tokenizer, device, repeats):
    meta = {k: pair[k] for k in ("sample_id", "group_id", "label", "split")}
    ids, attention, slots, positive, evidence = align_tokens(pair, tokenizer)
    index, = LogitTarget(meta["label"]).resolve(model.config)
    if pair["ig"]["target"]["indices"] != [index]:
        raise ValueError("Stored IG targeted a different logit")
    seed = pair_seed(meta["sample_id"], meta["label"])
    plans = list(make_plan(slots, positive, evidence, seed, repeats))
    masks = [m for plan in plans for ms in plan["masks"].values() for m in ms]
    logits = predict_masks(model, ids, attention, [[], *masks], tokenizer.mask_token_id, index, device)
    original = logits[()]
    if abs(original - pair["ig"]["original_output"]) > 2e-4:
        raise ValueError(f"Original logit differs from stored IG on {meta['sample_id']}/{meta['label']}")
    for plan in plans:
        masks = plan.pop("masks")
        row = {**meta, **plan, "original_logit": original, "seed": seed,
               "valid_tokens": len(slots), "positive_ig_tokens": len(positive),
               "evidence_tokens": len(evidence), "status": "ok" if plan["k"] else "no_common_k"}
        if masks:
            row["arms"] = {}
            for name, runs in masks.items():
                values = [logits[tuple(sorted(indices))] for indices in runs]
                mean = float(np.mean(values))
                row["arms"][name] = {"token_indices": runs, "masked_logits": values,
                                     "mean_masked_logit": mean, "delta": original - mean}
            row["delta"] = {name: arm["delta"] for name, arm in row["arms"].items()}
            row["delta"]["ig_minus_random"] = row["delta"]["ig"] - row["delta"]["random"]
            row["delta"]["evidence_minus_random"] = row["delta"]["evidence"] - row["delta"]["random"]
        yield row


def bootstrap(rows):
    groups = {name: i for i, name in enumerate(sorted({r["group_id"] for r in rows}))}
    totals = np.zeros((len(groups), len(LABEL_ORDER), len(METRICS)))
    counts = np.zeros((len(groups), len(LABEL_ORDER)))
    for row in rows:
        x = groups[row["group_id"]], LABEL_ORDER.index(row["label"])
        counts[x] += 1
        totals[x] += [row["delta"][k] for k in METRICS]
    rng = np.random.default_rng(SEED)
    label_draws = np.full((BOOTSTRAPS, len(LABEL_ORDER), len(METRICS)), np.nan)
    for draw in label_draws:
        selected = rng.integers(len(groups), size=len(groups))
        weights = counts[selected].sum(axis=0)[:, None]
        np.divide(totals[selected].sum(axis=0), weights, out=draw, where=weights > 0)
    return label_draws, len(groups)


def interval(values):
    values = values[np.isfinite(values)]
    return np.percentile(values, [2.5, 97.5]).tolist() if len(values) else [None, None]


def summarize(rows):
    output = []
    for ratio in RATIOS:
        candidates = [r for r in rows if r["ratio"] == ratio]
        valid = [r for r in candidates if r["status"] == "ok"]
        if not valid:
            continue
        boot, groups = bootstrap(valid)
        class_rows = []
        for i, label in enumerate(LABEL_ORDER):
            cohort = [r for r in candidates if r["label"] == label]
            good = [r for r in cohort if r["status"] == "ok"]
            entry = {"ratio": ratio, "label": label, "scored": len(good), "total": len(cohort),
                     "reduced_k": sum(0 < r["k"] < r["requested_k"] for r in cohort),
                     "mean_k": float(np.mean([r["k"] for r in good])) if good else None,
                     "shortages": dict(Counter(s for r in cohort for s in r["shortage_reasons"]))}
            for j, metric in enumerate(METRICS):
                deltas = [r["delta"][metric] for r in good]
                entry[metric] = {"mean": float(np.mean(deltas)) if deltas else None,
                                 "median": float(np.median(deltas)) if deltas else None,
                                 "p05_p95": np.percentile(deltas, [5, 95]).tolist() if deltas else None,
                                 "ci95": interval(boot[:, i, j])}
            class_rows.append(entry)
        output.extend(class_rows)
        macro = {"ratio": ratio, "label": "Macro", "scored": len(valid),
                 "total": len(candidates), "groups": groups,
                 "reduced_k": sum(r["reduced_k"] for r in class_rows),
                 "mean_k": float(np.mean([r["k"] for r in valid]))}
        for j, metric in enumerate(METRICS):
            means = [r[metric]["mean"] for r in class_rows]
            macro[metric] = {"mean": float(np.mean(means)) if None not in means else None,
                             "ci95": interval(boot[:, :, j].mean(axis=1))}
        output.append(macro)
    return output


def write_table_and_plot(output, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = ["ratio", "label", "scored", "total", "reduced_k", "mean_k"]
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields + [f"{m}_{k}" for m in METRICS for k in ("mean", "ci_low", "ci_high")])
        for row in metrics:
            writer.writerow([row[k] for k in fields] +
                            [v for m in METRICS for v in (row[m]["mean"], *row[m]["ci95"])])
    macro = [r for r in metrics if r["label"] == "Macro"]
    x = np.array([r["ratio"] for r in macro]) * 100
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, names, ylabel in ((axes[0], METHODS, "Macro mean logit decrease"),
                                (axes[1], METRICS[3:], "Paired difference in logit decrease")):
        for name in names:
            y = [r[name]["mean"] for r in macro]
            low, high = np.array([r[name]["ci95"] for r in macro]).T
            line, = axis.plot(x, y, marker="o", label=name.replace("_", " "))
            axis.fill_between(x, low, high, color=line.get_color(), alpha=.15)
        axis.axhline(0, color="gray", linewidth=.8)
        axis.set(xlabel="Requested mask ratio (%)", ylabel=ylabel, xticks=x)
        axis.legend()
    fig.savefig(output / "masking_curves.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ig-results", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--random-repeats", type=int, default=32)
    args = parser.parse_args()
    if args.random_repeats < 1:
        parser.error("random-repeats must be positive")
    start = time.perf_counter()
    manifest, pairs, weights = read_cohort(args.ig_results, args.checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True, use_fast=True)
    if tokenizer.mask_token_id is None:
        raise ValueError("The checkpoint tokenizer has no MASK token")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.checkpoint, local_files_only=True
    ).to(args.device).eval()
    args.output.mkdir(parents=True)
    settings = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": weights,
                "ig_pair_manifest_sha256": file_hash(args.ig_results / "pair_manifest.json"),
                "ig_pairs_sha256": file_hash(args.ig_results / "pairs.jsonl"),
                "split_manifest_sha256": manifest["split_manifest_sha256"],
                "pairs": len(pairs), "seed": SEED, "ratios": RATIOS,
                "random_repeats": args.random_repeats, "evidence_repeats": 1,
                "bootstrap_repeats": BOOTSTRAPS, "mask_token_id": tokenizer.mask_token_id,
                "k_rule": "min(ceil(ratio*valid_tokens), positive_ig_tokens, evidence_tokens)",
                "evidence_selection": "seeded uniform permutation nested across ratios",
                "random_selection": "seeded independent permutations nested across ratios",
                "ig_ranking": "positive signed descending; ties by original position"}
    write_json(args.output / "settings.json", settings)
    rows = []
    with (args.output / "pairs.jsonl").open("x", encoding="utf-8") as handle:
        for count, pair in enumerate(pairs, 1):
            if pair["status"] != "ok":
                raise ValueError("Saved IG contains a numerically invalid pair")
            parsed = list(run_pair(pair, model, tokenizer, args.device, args.random_repeats))
            rows.extend(parsed)
            for row in parsed:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
            if count % 50 == 0 or count == len(pairs):
                handle.flush()
                print(f"faithfulness pairs {count}/{len(pairs)} ({time.perf_counter()-start:.1f}s)",
                      flush=True)
    metrics = summarize(rows)
    write_json(args.output / "summary.json", {"metrics": metrics,
               "elapsed_seconds": time.perf_counter() - start,
               "unscored_reasons": dict(Counter(r["status"] for r in rows if r["status"] != "ok"))})
    write_table_and_plot(args.output, metrics)


if __name__ == "__main__":
    main()
