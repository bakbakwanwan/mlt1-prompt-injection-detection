"""Screen independently held-out cohorts against the other model's development data."""

import argparse
import csv
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path

from src.experiment_io import read_jsonl, sha256_file as digest, write_json as save_json
from src.data_preparation.finalize_piatlas_split import similarities
from src.data_preparation.prepare_piatlas import normalized_text


def inputs(stage1, stage2):
    rows = []
    stats = json.loads((stage1 / "dataset.json").read_text(encoding="utf-8"))
    for split in ("train", "validation", "test"):
        path = stage1 / "core_csv" / f"{split}.csv"
        if digest(path) != stats["sources"][split]["csv_sha256"]:
            raise ValueError("Core CSV differs from Stage 1 training inputs")
        with path.open(encoding="utf-8", newline="") as handle:
            for r in csv.DictReader(handle):
                if split == "test" and r["label"] != "0":
                    continue
                rows.append({"dataset": "core", "split": split, "sample_id": r["sample_id"],
                             "group_id": r["group_id"], "text": r["text"]})
    manifest = json.loads((stage2 / "statistics.json").read_text(encoding="utf-8"))
    path = stage2 / "curated.jsonl"
    if digest(path) != manifest["curated_sha256"]:
        raise ValueError("Curated rows differ from frozen PIAtlas manifest")
    for r in read_jsonl(path):
        rows.append({k: r[k] for k in ("sample_id", "group_id", "split", "text")} |
                    {"dataset": "piatlas"})
    return rows


def comparison(left, right):
    if left["dataset"] != "core" or right["dataset"] != "piatlas":
        return None
    if left["split"] != "test" and right["split"] == "test":
        return "piatlas_test_vs_core_dev"
    if left["split"] == "test" and right["split"] != "test":
        return "core_benign_test_vs_piatlas_dev"
    return None


def screen(rows, model, output):
    exact = set()
    core = {}
    for index, r in enumerate(rows):
        key = normalized_text(r["text"])
        if r["dataset"] == "core":
            core.setdefault(key, []).append(index)
        else:
            exact.update((i, index) for i in core.get(key, []) if comparison(rows[i], r))
    observed = set()
    with output.open("x", encoding="utf-8") as handle:
        for i, j, lexical, semantic in similarities([{"text": r["text"]} for r in rows], model):
            kind = comparison(rows[i], rows[j])
            if kind is None:
                continue
            if (i, j) in exact:
                observed.add((i, j))
            write_candidate(handle, rows[i], rows[j], kind, lexical, semantic, (i, j) in exact)
        for i, j in sorted(exact - observed):
            write_candidate(handle, rows[i], rows[j], comparison(rows[i], rows[j]), None, None, True)


def write_candidate(handle, core, atlas, kind, lexical, semantic, exact):
    left, right = (normalized_text(r["text"]).split() for r in (core, atlas))
    token_ratio = SequenceMatcher(None, left, right, autojunk=False).ratio()
    entry = {"comparison": kind, "core_id": core["sample_id"], "piatlas_id": atlas["sample_id"],
             "core_split": core["split"], "piatlas_split": atlas["split"],
             "core_group": core["group_id"], "piatlas_group": atlas["group_id"],
             "exact_normalized": exact, "lexical_cosine": lexical,
             "semantic_cosine": semantic, "token_sequence_ratio": token_ratio}
    handle.write(json.dumps(entry) + "\n")


def review(candidates, rule, output):
    exact_or_reviewed, checked = set(), set()
    confirmed = {tuple(r) for r in rule["confirmed_pairs"]}
    rejected = {tuple(r) for r in rule["rejected_pairs"]}
    for item in read_jsonl(candidates):
        key = item["core_id"], item["piatlas_id"]
        lex = item["lexical_cosine"] or 0
        sem = item["semantic_cosine"] or 0
        token = item["token_sequence_ratio"]
        strong = (lex >= rule["lexical_threshold"] and token >= rule["lexical_token_floor"]) or (
            sem >= rule["semantic_threshold"] and lex >= rule["semantic_lexical_floor"]
            and token >= rule["semantic_token_floor"]
        )
        if strong:
            checked.add(key)
        if item["exact_normalized"] or key in confirmed:
            exact_or_reviewed.add(key)
    if checked - (confirmed | rejected | exact_or_reviewed):
        raise ValueError(f"Unreviewed pairs meet the strong-match rule: {sorted(checked - (confirmed | rejected | exact_or_reviewed))}")
    rows = read_jsonl(candidates)
    selected = [r for r in rows if (r["core_id"], r["piatlas_id"]) in exact_or_reviewed]
    save_json(output, {"rules": rule, "candidates_sha256": digest(candidates),
                       "broad_candidate_counts": dict(Counter(r["comparison"] for r in rows)),
                       "confirmed": selected, "rejected_pairs": sorted(rejected),
                       "excluded_piatlas_test_groups": sorted({r["piatlas_group"] for r in selected
                           if r["comparison"] == "piatlas_test_vs_core_dev"}),
                       "excluded_core_benign_test_groups": sorted({r["core_group"] for r in selected
                           if r["comparison"] == "core_benign_test_vs_piatlas_dev"})})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage1", type=Path, default=Path("artifacts/stage1/core-reproduction"))
    p.add_argument("--stage2", type=Path, default=Path("data/raw/piatlas/final"))
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--embedding-model", type=Path)
    p.add_argument("--rules", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.embedding_model:
        args.candidates.parent.mkdir(parents=True, exist_ok=True)
        screen(inputs(args.stage1, args.stage2), args.embedding_model, args.candidates)
    elif args.rules and args.output:
        review(args.candidates, json.loads(args.rules.read_text(encoding="utf-8")), args.output)
    else:
        p.error("Supply --embedding-model for screening or --rules and --output for review")


if __name__ == "__main__":
    main()
