"""Verify saved experiment artifacts independently of model inference."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, multilabel_confusion_matrix
from sklearn.metrics import precision_recall_fscore_support

from src.experiment_io import read_jsonl, sha256_file, write_json


LABELS = tuple(f"F{i}" for i in range(1, 7))
DELTA = ("ig", "random", "evidence", "ig_minus_random", "evidence_minus_random")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, description):
    if not condition:
        raise ValueError(description)


def near(a, b, name):
    check(np.allclose(a, b, atol=1e-10, rtol=1e-10), f"Mismatch: {name}")


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0


def group_intervals(rows, metrics):
    """Recreate the 1,000 group-bootstrap draws using group frequencies."""
    groups = {group: i for i, group in enumerate(sorted({r["group_id"] for r in rows}))}
    sums = np.zeros((len(groups), len(LABELS), len(metrics)))
    sizes = np.zeros((len(groups), len(LABELS)))
    for row in rows:
        pos = groups[row["group_id"]], LABELS.index(row["label"])
        sums[pos] += [row["values"][metric] for metric in metrics]
        sizes[pos] += 1
    rng = np.random.default_rng(42)
    samples = np.full((1000, len(LABELS), len(metrics)), np.nan)
    for draw in samples:
        weights = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
        denominator = (weights @ sizes)[:, None]
        numerator = np.einsum("i,ijk->jk", weights, sums)
        np.divide(numerator, denominator, out=draw, where=denominator > 0)
    return (np.nanpercentile(samples, [2.5, 97.5], axis=0),
            np.nanpercentile(samples.mean(axis=1), [2.5, 97.5], axis=0))


def verify_split_and_classifiers(root, data):
    state = load(data / "statistics.json")
    manifest = read_jsonl(data / "split_manifest.jsonl")
    check(sha256_file(data / "split_manifest.jsonl") == state["manifest_sha256"] and
          sha256_file(data / "curated.jsonl") == state["curated_sha256"], "Frozen data hash mismatch")
    check(len({r["sample_id"] for r in manifest}) == 4663, "Invalid split IDs")
    check(Counter(r["split"] for r in manifest) == {"train": 3264, "validation": 700, "test": 699},
          "Unexpected Stage 2 split sizes")
    split_sets = defaultdict(set)
    for row in manifest:
        split_sets[row["group_id"]].add(row["split"])
    check(all(len(parts) == 1 for parts in split_sets.values()), "Stage 2 group leakage")
    stage1 = root / "stage1/core-reproduction"
    s1 = load(stage1 / "metrics.json")
    s1t = load(stage1 / "thresholds.json")
    s1d = load(stage1 / "dataset.json")
    check(s1d["config"] == "core" and s1t["selection_split"] == "validation", "Unexpected Stage 1 sources")
    check(sha256_file(stage1 / "distilbert/model.safetensors") == s1["checkpoint_sha256"],
          "Stage 1 weight hash mismatch")
    for split, count in (("train", 4391), ("validation", 941), ("test", 942)):
        path = stage1 / f"core_csv/{split}.csv"
        check(sha256_file(path) == s1d["sources"][split]["csv_sha256"], f"Core {split} CSV changed")
        with path.open(encoding="utf-8", newline="") as handle:
            ids = [(r["sample_id"], int(r["label"])) for r in csv.DictReader(handle)]
        check(len(ids) == count, f"Invalid Core {split} row count")
        if split == "train":
            continue
        rows = read_jsonl(stage1 / f"{split}_predictions.jsonl")
        check(ids == [(r["sample_id"], r["label_id"]) for r in rows], f"Core {split} IDs differ")
        for row in rows:
            z = row["raw_logits"]
            p = math.exp(-float(np.logaddexp(0, z["BENIGN"] - z["ATTACK"])))
            check(abs(p - row["attack_score"]) < 1e-7, "Stage 1 inexact softmax score")

        def confusion(threshold):
            c = Counter((r["label_id"], r["attack_score"] >= threshold) for r in rows)
            return [c[0, False], c[0, True], c[1, False], c[1, True]]

        if split == "validation":
            def rank(i):
                _, fp, fn, tp = confusion(i / 100)
                return f1(tp, fp, fn), -abs(i - 50), -i
            check(max(range(5, 96), key=rank) / 100 == s1t["validation_f1"], "Stage 1 threshold mismatch")
        for policy, threshold in (("fixed_0.5", .5), ("validation_f1", s1t["validation_f1"])):
            check(all((r["predictions"][policy] == "ATTACK") == (r["attack_score"] >= threshold)
                      for r in rows), "Stage 1 prediction labels differ")
            tn, fp, fn, tp = confusion(threshold)
            saved = s1[split][policy]
            check(saved["confusion_matrix"] == dict(zip(("tn", "fp", "fn", "tp"), (tn, fp, fn, tp))),
                  f"Stage 1 {split} confusion matrix mismatch")
            near([saved[k] for k in ("precision", "recall", "f1", "fpr", "fnr")],
                 [tp / (tp + fp), tp / (tp + fn), f1(tp, fp, fn), fp / (tn + fp), fn / (tp + fn)],
                 f"Stage 1 {split} metrics")
    stage2 = root / "stage2/classifier"
    history = load(stage2 / "learning_curve.json")
    metrics = verify_stage2(stage2, manifest, state["manifest_sha256"])
    check(max(history, key=lambda r: r["validation_macro_f1"])["epoch"] == metrics["best_epoch"],
          "Unexpected Stage 2 checkpoint selection")
    baseline = root / "stage2/tfidf-lr"
    if baseline.exists():
        verify_stage2(baseline, manifest, state["manifest_sha256"])
    return {"core": [4391, 941, 942], "piatlas": [3264, 700, 699],
            "piatlas_manifest_sha256": state["manifest_sha256"],
            "stage2_tfidf_lr": "passed" if baseline.exists() else "not_found"}


def verify_stage2(stage2, manifest, manifest_hash):
    config, metrics, thresholds = [load(stage2 / filename) for filename in
        ("run_config.json", "metrics.json", "thresholds.json")]
    check(config["manifest_sha256"] == manifest_hash and tuple(thresholds["label_order"]) == LABELS and
          thresholds["selection_split"] == "validation", f"Unexpected Stage 2 provenance: {stage2}")
    for split in ("validation", "test"):
        rows = read_jsonl(stage2 / f"{split}_predictions.jsonl")
        check([(r["sample_id"], r["labels"]) for r in rows] ==
              [(r["sample_id"], r["labels"]) for r in manifest if r["split"] == split], "Stage 2 IDs differ")
        truth, scores = [np.asarray([r[k] for r in rows]) for k in ("labels", "scores")]
        if split == "validation":
            grid = sorted(range(5, 96), key=lambda i: (abs(i - 50), i))
            common = max(grid, key=lambda i: f1_score(truth, scores >= i / 100,
                                                       average="macro", zero_division=0)) / 100
            separate = [max(grid, key=lambda i: f1_score(truth[:, j], scores[:, j] >= i / 100,
                                                         zero_division=0)) / 100 for j in range(6)]
            check(thresholds["policies"] == {"fixed": [.5] * 6, "global": [common] * 6, "per_label": separate},
                  "Stage 2 threshold mismatch")
        for name, cutoffs in thresholds["policies"].items():
            predicted = scores >= cutoffs
            check(np.array_equal(predicted, [r["prediction"][name] for r in rows]),
                  "Stage 2 class decision mismatch")
            saved = metrics[split][name]
            near([saved["macro_f1"], saved["micro_f1"]],
                 [f1_score(truth, predicted, average=a, zero_division=0) for a in ("macro", "micro")],
                 f"Stage 2 {split} {name}")
            matrix = multilabel_confusion_matrix(truth, predicted)
            quality = precision_recall_fscore_support(truth, predicted, zero_division=0)
            for i, label in enumerate(LABELS):
                detail = saved["per_label"][label]
                check(matrix[i].tolist() == detail["confusion_matrix"], "Stage 2 confusion matrix mismatch")
                near([v[i] for v in quality], [detail[k] for k in ("precision", "recall", "f1", "support")],
                     "Stage 2 per-label scores")
                near(average_precision_score(truth[:, i], scores[:, i]), detail["average_precision"],
                     "Stage 2 average precision")
    return metrics


def verify_ig_row(row, tokens):
    delta = row["original_output"] - row["baseline_output"]
    near(delta, row["output_difference"], "IG output difference")
    near(abs(sum(t["raw_attribution"] for t in tokens) - delta), row["absolute_error"],
         "IG completeness")


def verify_ig(root, data):
    dev = read_jsonl(root / "ig/numerical-validation/attributions.jsonl")
    binary = read_jsonl(root / "ig/binary-attribution/attributions.jsonl")
    for row in dev + binary:
        verify_ig_row(row, row["tokens"])
    # The extra presentation case may or may not occur in the sampled FP group.
    selection = load(root / "ig/binary-attribution/selection.json")
    check([{"group": r["group"], "sample_id": r["sample_id"]} for r in binary]
          == selection["selected"], "Binary IG selection differs")
    sampled = [r for r in binary if r["group"] != "presentation_case"]
    expected = {group: min(5, selection["cohort_counts"].get(group, 0))
                for group in ("TP", "TN", "FP", "FN")}
    check(Counter(r["group"] for r in sampled) == Counter(expected) and
          len({r["sample_id"] for r in sampled}) == len(sampled) and
          len(binary) == len(sampled) + 1, "Unexpected Core cohort")
    test_results = None
    counts = {}
    source = {r["sample_id"]: r for r in read_jsonl(data / "curated.jsonl")}
    for split in ("pilot", "test"):
        folder = root / f"ig/evidence-{split}"
        manifest = load(folder / "pair_manifest.json")
        rows = read_jsonl(folder / "pairs.jsonl")
        expected = {(r["sample_id"], r["label"]) for r in manifest["pairs"] if r["selected"]}
        actual = {(r["sample_id"], r["label"]) for r in rows}
        check(len(rows) == len(actual) and actual == expected, f"IG {split} selection differs")
        counts[split] = len(rows)
        by_label = defaultdict(list)
        for row in rows:
            check(row["status"] == "ok", "Unexpected failed attribution in reported macro AP")
            original = source[row["sample_id"]]
            check(original["split"] == row["split"] and original["group_id"] == row["group_id"],
                  "IG row not in its declared split and group")
            spans = [(start, stop) for item in original["evidence"] if item["class"] == row["label"]
                     for start, stop in item["spans"]]
            bins = defaultdict(list)
            for token in row["tokens"]:
                a, b = token["offset"]
                check(token["evidence"] == any(a < stop and start < b for start, stop in spans),
                      "IG evidence mask differs from source spans")
                bins[token["raw_attribution"]].append(token["evidence"])
            mass = found = seen = 0
            for score in sorted(bins, reverse=True):
                hits = sum(bins[score])
                found += hits
                seen += len(bins[score])
                mass += hits * found / seen
            check(0 < found < seen and found == row["evidence_tokens"], "Degenerate mask in IG evaluation")
            near([mass / found, row["ig_ap"] - row["random_ap"]],
                 [row["ig_ap"], row["delta_ap"]], "IG token AP")
            mask = np.array([t["evidence"] for t in row["tokens"]])
            seed = hashlib.sha256(f'42/{row["sample_id"]}/{row["label"]}'.encode()).digest()
            rng = np.random.default_rng(int.from_bytes(seed[:8], "big"))
            order = rng.random((1000, len(mask))).argsort(axis=-1)
            ranked = mask[order]
            count = np.arange(1, len(mask) + 1)
            near(np.sum(np.where(ranked, ranked.cumsum(axis=1) / count, 0)) / (1000 * found),
                 row["random_ap"], "IG random AP")
            by_label[row["label"]].append(row)
        summary = load(folder / "summary.json")
        for metric in ("ig_ap", "random_ap", "delta_ap"):
            means = [np.mean([r[metric] for r in by_label[label]]) for label in LABELS]
            near(means, [summary["per_label"][label]["scored"][metric] for label in LABELS],
                 f"IG {split} per-label AP")
            near(np.mean(means), summary["macro"][metric], f"IG {split} macro AP")
        _, interval = group_intervals([{**r, "values": r} for r in rows], ("delta_ap",))
        near(interval[:, 0], summary["group_bootstrap"]["macro_delta_ap_ci95"], "IG bootstrap")
        if split == "test":
            checkpoint = root / "stage2/classifier/checkpoint/model.safetensors"
            check(sha256_file(checkpoint) == manifest["checkpoint_weights_sha256"], "Stage 2 weight hash mismatch")
            test_results = rows
    return test_results, {"binary_records": len(binary), **counts}


def verify_faithfulness(root, ig_rows):
    folder = root / "ig/faithfulness"
    settings = load(folder / "settings.json")
    check(sha256_file(root / "ig/evidence-test/pairs.jsonl") == settings["ig_pairs_sha256"],
          "Task 8 attributions changed")
    pairs = {(r["sample_id"], r["label"]): r for r in ig_rows}
    rows = read_jsonl(folder / "pairs.jsonl")
    identities = {(r["sample_id"], r["label"], r["ratio"]) for r in rows}
    check(len(rows) == len(identities) and identities == {(*p, x) for p in pairs for x in settings["ratios"]},
          "Task 8 cohort mismatch")
    values = defaultdict(list)
    by_ratio = defaultdict(list)
    for row in rows:
        base = pairs[row["sample_id"], row["label"]]
        tokens = base["tokens"]
        evid = {i for i, t in enumerate(tokens, 1) if t["evidence"]}
        ranked = sorted((-t["raw_attribution"], i) for i, t in enumerate(tokens, 1)
                        if t["raw_attribution"] > 0)
        k = row["k"]
        check(row["status"] == "ok" and k == min(math.ceil(len(tokens) * row["ratio"]),
                                                 len(evid), len(ranked)), "Invalid shared mask budget")
        for method, repeats in (("ig", 1), ("evidence", 1), ("random", settings["random_repeats"])):
            arm = row["arms"][method]
            positions = arm["token_indices"]
            check(len(positions) == len(arm["masked_logits"]) == repeats and all(
                len(set(v)) == k and all(1 <= i <= len(tokens) for i in v) for v in positions
            ), "Task 8 changed token count mismatch")
            if method == "ig":
                check(positions == [[i for _, i in ranked[:k]]], "Task 8 IG order mismatch")
            if method == "evidence":
                check(set(positions[0]) <= evid, "Evidence mask contains non-evidence tokens")
            near(row["original_logit"] - np.mean(arm["masked_logits"]), row["delta"][method], "Task 8 logit delta")
        near([row["delta"][m] - row["delta"]["random"] for m in ("ig", "evidence")],
             [row["delta"][m] for m in DELTA[3:]], "Task 8 paired difference")
        values[row["ratio"], row["label"]].append([row["delta"][m] for m in DELTA])
        by_ratio[row["ratio"]].append({**row, "values": row["delta"]})
    intervals = {ratio: group_intervals(rs, DELTA) for ratio, rs in by_ratio.items()}
    for row in load(folder / "summary.json")["metrics"]:
        means = [np.mean(values[ratio, label], axis=0) for ratio, label in values
                 if ratio == row["ratio"] and (row["label"] == "Macro" or label == row["label"])]
        near(np.mean(means, axis=0), [row[m]["mean"] for m in DELTA], "Task 8 reported means")
        per_label, macro = intervals[row["ratio"]]
        expected = macro if row["label"] == "Macro" else per_label[:, LABELS.index(row["label"]), :]
        near(expected.T, [row[m]["ci95"] for m in DELTA], "Task 8 bootstrap")
    return {"pair_ratio_rows": len(rows)}


def verify_end_to_end(root):
    folder = root / "overall/end-to-end"
    report = load(folder / "summary.json")
    attacks = read_jsonl(folder / "piatlas_attack_predictions.jsonl")
    benign = read_jsonl(folder / "core_benign_predictions.jsonl")
    review = root / "overall/cross-dataset-overlap/review.json"
    check(report["overlap_review_sha256"] == sha256_file(review), "Task 9 cross-overlap review changed")
    overlap = load(review)
    selected = load(root / "stage1/core-reproduction/thresholds.json")["validation_f1"]
    check(report["stage1_thresholds"] == {"fixed_0.5": .5, "validation_f1": selected},
          "End-to-end thresholds differ from Stage 1")
    for records, groups in ((attacks, overlap["excluded_piatlas_test_groups"]),
                            (benign, overlap["excluded_core_benign_test_groups"])):
        check(all(r["excluded_cross_dataset"] == (r["group_id"] in groups) for r in records),
              "Unexpected Task 9 cross-overlap exclusions")
    types = load(root / "stage2/classifier/thresholds.json")["policies"]["per_label"]
    check(report["stage2_thresholds"] == dict(zip(LABELS, types)), "End-to-end Stage 2 thresholds differ")
    for cohort in ("full", "independent"):
        a, b = [[r for r in rows if cohort == "full" or not r["excluded_cross_dataset"]]
                for rows in (attacks, benign)]
        for name, threshold in report["stage1_thresholds"].items():
            for row in a + b:
                gate = row["gate"][name]
                passed = row["attack_score"] >= threshold
                check(gate["stage2_executed"] == passed and (passed or
                      (gate["stage2_scores"] is None and not gate["stage2_labels"])), "Gate mismatch")
            truth = np.asarray([r["labels"] for r in a])
            for mode in ("standalone", "gated"):
                predictions = np.asarray([r["standalone_stage2_scores"] for r in a]) >= types
                if mode == "gated":
                    predictions &= np.asarray([r["attack_score"] >= threshold for r in a])[:, None]
                result = report["cohorts"][cohort]["piatlas_attack"][name][mode]
                check(result["samples"] == len(a) and
                      result["stage1_pass_count"] == sum(r["attack_score"] >= threshold for r in a),
                      "End-to-end attack counts differ")
                near([f1_score(truth, predictions, average=m) for m in ("macro", "micro")],
                     [result["macro_f1"], result["micro_f1"]], "Task 9 F1")
                recalls = precision_recall_fscore_support(truth, predictions, zero_division=0)[1]
                near(recalls, list(result["per_label_recall"].values()), "Task 9 recall")
                check(result["no_predicted_type_count"] == int((~predictions.any(1)).sum()) and
                      result["no_correct_type_count"] == int((~(predictions & truth.astype(bool)).any(1)).sum()),
                      "Task 9 undetected type counts")
            rates = report["cohorts"][cohort]["core_benign"][name]
            check(rates["samples"] == len(b), "End-to-end benign count differs")
            near(rates["attack_fpr"], rates["false_attack_count"] / len(b), "End-to-end benign FPR")
            check([rates["false_attack_count"], rates["false_type_count"]] ==
                  [sum(r["attack_score"] >= threshold for r in b),
                   sum(bool(r["gate"][name]["stage2_labels"]) for r in b)], "Task 9 benign false positives")
    return {"full_attack": len(attacks), "benign": len(benign),
            "excluded_attack": sum(r["excluded_cross_dataset"] for r in attacks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--frozen-split", type=Path, default=Path("data/raw/piatlas/final"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.artifacts
    data = verify_split_and_classifiers(root, args.frozen_split)
    ig_rows, ig = verify_ig(root, args.frozen_split)
    result = {"status": "passed", "splits_and_classifiers": data, "integrated_gradients": ig,
              "faithfulness": verify_faithfulness(root, ig_rows),
              "end_to_end": verify_end_to_end(root)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
