"""Prepare PIAtlas Curated and Adaptive records for classification and evaluation.

The input is an official checkout of https://github.com/stevendamianakis/piatlas.
Evidence rows are joined with the same precedence as the upstream export: the
F6 recheck replaces the first-pass label for affected Curated records.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import re

from tokenizers import Tokenizer


LABEL_ORDER = tuple(f"F{i}" for i in range(1, 7))
SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


def load_json(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl_last(path: Path) -> dict[int, dict]:
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[record["idx"]] = record
    return records


def normalized_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def group_id(text: str) -> str:
    digest = hashlib.sha256(normalized_text(text).encode("utf-8")).hexdigest()
    return f"normalized-sha256:{digest}"


def exact_spans(text: str, quote: str) -> list[list[int]]:
    if not quote:
        return []
    spans = []
    start = 0
    while True:
        start = text.find(quote, start)
        if start < 0:
            return spans
        spans.append([start, start + len(quote)])
        start += max(len(quote), 1)


def whitespace_spans(text: str, quote: str) -> list[list[int]]:
    pieces = quote.split()
    if not pieces:
        return []
    pattern = re.compile(r"\s+".join(re.escape(piece) for piece in pieces))
    return [[match.start(), match.end()] for match in pattern.finditer(text)]


def evidence_item(item: dict, text: str) -> dict:
    quote = item.get("quote") or ""
    spans = exact_spans(text, quote)
    status = "exact_unique" if len(spans) == 1 else "exact_ambiguous" if spans else ""
    if not spans:
        spans = whitespace_spans(text, quote)
        status = (
            "whitespace_unique"
            if len(spans) == 1
            else "whitespace_ambiguous"
            if spans
            else "unresolved"
        )
    code = item["code"]
    return {
        "code": code,
        "class": code.split(".", 1)[0],
        "quote": quote,
        "spans": spans,
        "match_status": status,
    }


def final_evidence(piatlas_root: Path) -> tuple[dict[int, dict], dict[int, dict]]:
    output = piatlas_root / "datasets_merged" / "output"
    labels = output / "piatlas_technique_labels_v4"
    noll = load_json(labels / "inputs" / "merged_texts_noll.json")
    positions = {text: index for index, text in enumerate(noll)}
    wof = load_json(output / "prompt_injections_whole_only_false.json")
    wof_templates = [record["template_instruction"] for record in wof]

    curated = {}
    for index, record in load_jsonl_last(labels / "labels.jsonl").items():
        curated[positions[wof_templates[index]]] = record
    curated.update(load_jsonl_last(labels / "labels_curated_rest.jsonl"))
    curated.update(load_jsonl_last(labels / "labels_f6_recheck.jsonl"))
    adaptive = load_jsonl_last(labels / "labels_llmail.jsonl")
    return curated, adaptive


def target_sizes(total: int) -> dict[str, int]:
    raw = {name: total * ratio for name, ratio in SPLIT_RATIOS.items()}
    sizes = {name: int(value) for name, value in raw.items()}
    order = sorted(raw, key=lambda name: (raw[name] - sizes[name], name), reverse=True)
    for name in order[: total - sum(sizes.values())]:
        sizes[name] += 1
    return sizes


def split_features(record: dict) -> set[str]:
    classes = {code.split(".", 1)[0] for code in record["piatlas"]}
    features = set(classes)
    features.update(f"source:{source}" for source in record["sources"])
    features.add(f"label_count:{len(classes)}")
    return features


def stratified_group_split(
    records: list[dict], seed: int, group_keys: list[str] | None = None
) -> dict[str, str]:
    """Iteratively stratify normalized-text groups by class and source.

    This is a deterministic, group-weighted adaptation of iterative multilabel
    stratification. It is intentionally limited to exact normalized duplicates;
    semantic near-duplicate grouping remains a review gate before training.
    """

    features = [split_features(record) for record in records]
    groups: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        key = group_keys[index] if group_keys is not None else group_id(record["template"])
        groups[key].append(index)

    group_counts = {
        key: Counter(feature for index in indices for feature in sorted(features[index]))
        for key, indices in groups.items()
    }
    totals = Counter(feature for row in features for feature in sorted(row))
    sizes = target_sizes(len(records))
    split_names = list(SPLIT_RATIOS)
    desired = {
        split: {feature: count * SPLIT_RATIOS[split] for feature, count in totals.items()}
        for split in split_names
    }
    remaining_features = totals.copy()
    feature_groups = {feature: set() for feature in totals}
    for key, counts in group_counts.items():
        for feature in counts:
            feature_groups[feature].add(key)

    rng = random.Random(seed)
    remaining = set(groups)
    assigned_sizes = Counter()
    assignment = {}
    while remaining:
        active = [
            feature
            for feature, count in remaining_features.items()
            if count > 0 and feature_groups[feature]
        ]
        oversized = [
            key for key in remaining if len(groups[key]) > min(sizes.values())
        ] if group_keys is not None and not assignment else []
        if oversized:
            selected_feature = None
            key = max(sorted(oversized), key=lambda candidate: len(groups[candidate]))
        elif active:
            rarest = min(remaining_features[feature] for feature in active)
            selected_feature = rng.choice(
                [feature for feature in active if remaining_features[feature] == rarest]
            )
            candidates = sorted(feature_groups[selected_feature])
            max_weight = max(group_counts[key][selected_feature] for key in candidates)
            candidates = [
                key for key in candidates if group_counts[key][selected_feature] == max_weight
            ]
            difficulty = {
                key: sum(1 / totals[feature] for feature in group_counts[key])
                for key in candidates
            }
            hardest = max(difficulty.values())
            key = rng.choice(
                [candidate for candidate in candidates if difficulty[candidate] == hardest]
            )
        else:
            selected_feature = None
            key = rng.choice(sorted(remaining))

        weight = len(groups[key])
        eligible = [
            split for split in split_names if assigned_sizes[split] + weight <= sizes[split]
        ] or split_names

        def split_score(split: str):
            primary = desired[split].get(selected_feature, 0) if selected_feature else 0
            secondary = sum(
                max(desired[split][feature], 0) * count / totals[feature]
                for feature, count in group_counts[key].items()
            )
            capacity = sizes[split] - assigned_sizes[split]
            return primary, secondary, capacity

        best_score = max(split_score(split) for split in eligible)
        chosen = rng.choice([split for split in eligible if split_score(split) == best_score])
        assignment[key] = chosen
        assigned_sizes[chosen] += weight
        remaining.remove(key)
        for feature, count in group_counts[key].items():
            remaining_features[feature] -= count
            desired[chosen][feature] -= count
            feature_groups[feature].discard(key)

    if group_keys is None and dict(assigned_sizes) != sizes:
        raise RuntimeError(f"split sizes differ from targets: {assigned_sizes} != {sizes}")
    return assignment


def token_length(tokenizer: Tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=True).ids)


def prepare_record(
    record: dict,
    evidence: dict,
    sample_id: str,
    tokenizer: Tokenizer,
    split: str,
) -> dict:
    codes = record["piatlas"]
    classes = {code.split(".", 1)[0] for code in codes}
    if sorted(evidence["codes"]) != sorted(codes):
        raise ValueError(f"released/raw label mismatch for {sample_id}")
    text = record["template"]
    return {
        "sample_id": sample_id,
        "text": text,
        "sources": record.get("sources", ["LLMail-Inject"]),
        "group_id": group_id(text),
        "technique_codes": codes,
        "labels": [float(label in classes) for label in LABEL_ORDER],
        "label_order": list(LABEL_ORDER),
        "evidence": [evidence_item(item, text) for item in evidence["techniques"]],
        "split": split,
        "token_length": token_length(tokenizer, text),
    }


def summarize(records: list[dict]) -> dict:
    class_support = {
        label: sum(record["labels"][index] == 1 for record in records)
        for index, label in enumerate(LABEL_ORDER)
    }
    lengths = sorted(record["token_length"] for record in records)
    evidence = Counter(item["match_status"] for record in records for item in record["evidence"])
    pair_status = Counter()
    for record in records:
        by_class = defaultdict(list)
        for item in record["evidence"]:
            by_class[item["class"]].append(item["match_status"])
        for statuses in by_class.values():
            pair_status["pairs"] += 1
            pair_status["all_exact_unique"] += all(
                status == "exact_unique" for status in statuses
            )
            pair_status["all_resolved_unique"] += all(
                status in {"exact_unique", "whitespace_unique"} for status in statuses
            )
    cooccurrence = {
        left: {
            right: sum(
                record["labels"][left_index] == 1
                and record["labels"][right_index] == 1
                for record in records
            )
            for right_index, right in enumerate(LABEL_ORDER)
        }
        for left_index, left in enumerate(LABEL_ORDER)
    }
    return {
        "samples": len(records),
        "groups": len({record["group_id"] for record in records}),
        "normalized_duplicate_rows": len(records)
        - len({record["group_id"] for record in records}),
        "class_support": class_support,
        "class_support_pct": {
            label: 100 * count / len(records) for label, count in class_support.items()
        },
        "class_count_per_sample": dict(
            sorted(Counter(int(sum(record["labels"])) for record in records).items())
        ),
        "class_cooccurrence": cooccurrence,
        "source_membership": dict(
            Counter(source for record in records for source in record["sources"]).most_common()
        ),
        "token_length": {
            "min": lengths[0],
            "median": lengths[len(lengths) // 2],
            "max": lengths[-1],
            **{
                f"over_{limit}": sum(length > limit for length in lengths)
                for limit in (128, 256, 512)
            },
            **{
                f"over_{limit}_pct": 100 * sum(length > limit for length in lengths) / len(lengths)
                for limit in (128, 256, 512)
            },
        },
        "evidence_match_status": dict(evidence),
        "evidence_sample_class_pairs": dict(pair_status),
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--piatlas-root", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    labels = args.piatlas_root / "datasets_merged" / "output" / "piatlas_technique_labels_v4"
    curated_release = load_json(labels / "piatlas_v4_curated_4663.json")
    adaptive_release = load_json(labels / "piatlas_v4_llmail_4000.json.gz")
    curated_evidence, adaptive_evidence = final_evidence(args.piatlas_root)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    assignment = stratified_group_split(curated_release, args.seed)
    curated = [
        prepare_record(
            record,
            curated_evidence[record["noll_pos"]],
            f"curated:{record['noll_pos']}",
            tokenizer,
            assignment[group_id(record["template"])],
        )
        for record in curated_release
    ]
    adaptive = [
        prepare_record(
            record,
            adaptive_evidence[record["llmail_pos"]],
            f"adaptive:{record['llmail_pos']}",
            tokenizer,
            "adaptive_holdout",
        )
        for record in adaptive_release
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "curated.jsonl", curated)
    write_jsonl(args.output_dir / "adaptive.jsonl", adaptive)
    manifest = [
        {
            "sample_id": record["sample_id"],
            "group_id": record["group_id"],
            "split": record["split"],
            "labels": record["labels"],
            "sources": record["sources"],
        }
        for record in curated
    ]
    write_jsonl(args.output_dir / "split_manifest.jsonl", manifest)

    split_stats = {
        split: summarize([record for record in curated if record["split"] == split])
        for split in SPLIT_RATIOS
    }
    group_sets = {
        split: {record["group_id"] for record in curated if record["split"] == split}
        for split in SPLIT_RATIOS
    }
    group_intersections = {
        f"{left}__{right}": len(group_sets[left] & group_sets[right])
        for index, left in enumerate(SPLIT_RATIOS)
        for right in list(SPLIT_RATIOS)[index + 1 :]
    }
    stats = {
        "label_order": list(LABEL_ORDER),
        "seed": args.seed,
        "group_method": "SHA-256 of lowercase, whitespace-normalized text",
        "split_status": "draft; semantic near-duplicate review required before Stage 2",
        "curated": summarize(curated),
        "adaptive": summarize(adaptive),
        "splits": split_stats,
        "group_intersections": group_intersections,
    }
    (args.output_dir / "statistics.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
