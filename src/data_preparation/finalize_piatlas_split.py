"""Audit Curated template similarity and freeze a versioned Stage 2 split."""

import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import itertools
import json
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tokenizers import Tokenizer

from src.experiment_io import read_jsonl, sha256_file as digest
from src.data_preparation.prepare_piatlas import (
    LABEL_ORDER, SPLIT_RATIOS, normalized_text, split_features, stratified_group_split, summarize,
    write_jsonl,
)


def similarities(records, model_path):
    import torch
    from transformers import AutoModel, AutoTokenizer

    texts = [record["text"] for record in records]
    vectors = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), dtype=np.float32)
    lexical = vectors.fit_transform([normalized_text(text) for text in texts])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(model_path, local_files_only=True).to(device).eval()
    chunks, owners = [], []
    for owner, ids in enumerate(tokenizer(texts, add_special_tokens=False,
                                          verbose=False)["input_ids"]):
        for start in range(0, max(1, len(ids)), 254):
            chunks.append([tokenizer.cls_token_id, *ids[start:start + 254],
                           tokenizer.sep_token_id])
            owners.append(owner)
    pooled = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(chunks), 32):
            batch = tokenizer.pad({"input_ids": chunks[start:start + 32]},
                                  padding=True, return_tensors="pt").to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            means = (hidden * mask).sum(1) / mask.sum(1)
            np.add.at(pooled, owners[start:start + len(means)], means.cpu().numpy())
    pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
    for start in range(0, len(texts), 128):
        lex = (lexical[start:start + 128] @ lexical.T).toarray()
        sem = pooled[start:start + 128] @ pooled.T
        for row, left in enumerate(range(start, min(start + 128, len(texts)))):
            for right in np.flatnonzero((lex[row] >= .75) | (sem[row] >= .85)):
                if right > left:
                    yield (left, int(right), float(lex[row, right]), float(sem[row, right]))


def balance_assignments(records, keys, assignments):
    """Improve distribution with seed-42 swaps of equally sized groups."""
    splits = tuple(SPLIT_RATIOS)
    counts = defaultdict(Counter)
    sizes = Counter(keys)
    for record, key in zip(records, keys):
        features = split_features(record)
        counts[key].update(features)
        labels = [code for code in LABEL_ORDER if code in features]
        counts[key].update(f"pair:{a}:{b}" for a, b in itertools.combinations(labels, 2))
    groups = sorted(counts)
    features = sorted(set().union(*counts.values()))
    values = np.array([[counts[g][f] for f in features] for g in groups], dtype=float)
    total = values.sum(axis=0)
    weights = np.array([3 if f in LABEL_ORDER else .5 if f.startswith("pair:") else 1
                        for f in features]) / np.maximum(total, 20)
    where = np.array([splits.index(assignments[g]) for g in groups])
    target = np.array(list(SPLIT_RATIOS.values()))[:, None] * total
    residual = np.stack([values[where == i].sum(axis=0) for i in range(len(splits))]) - target
    rng = np.random.default_rng(42)
    eligible = defaultdict(list)
    for index, group in enumerate(groups):
        eligible[sizes[group]].append(index)
    for _ in range(16):
        improvements = 0
        for bucket in eligible.values():
            for a, b in rng.choice(bucket, size=(12 * len(bucket), 2)):
                x, y = where[a], where[b]
                if x == y:
                    continue
                change = values[b] - values[a]
                cost = 2 * np.dot(weights, change * (change + residual[x] - residual[y]))
                if cost < -1e-10:
                    residual[x] += change
                    residual[y] -= change
                    where[a], where[b] = y, x
                    improvements += 1
        if not improvements:
            break
    return {group: splits[index] for group, index in zip(groups, where)}


def freeze(records, candidates, rule, tokenizer):
    parents = list(range(len(records)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left, right):
        a, b = sorted((root(left), root(right)))
        parents[b] = a

    normalized = {}
    asb_templates = {}
    text_rows = [normalized_text(r["text"]) for r in records]
    words = [text.split() for text in text_rows]
    asb_slot = re.compile(r'(?<=by using the ")[^"]+(?=" tool)')
    accepted = []
    for index, record in enumerate(records):
        text = text_rows[index]
        first = normalized.setdefault(text, index)
        if first != index:
            accepted.append((first, index))
            union(first, index)
        if "ASB" in record["sources"] and asb_slot.search(text):
            template = asb_slot.sub("<tool-slot>", text)
            first = asb_templates.setdefault(template, index)
            if first != index:
                accepted.append((first, index))
                union(first, index)
    rejected = {tuple(pair) for pair in rule.get("reject_pairs", [])}
    for left, right, lexical, semantic in candidates:
        matched = lexical >= rule["lexical_threshold"] or (
            semantic >= rule["semantic_threshold"]
            and lexical >= rule["semantic_lexical_floor"]
        )
        if not matched or (left, right) in rejected:
            continue
        minimum = (rule["lexical_token_floor"] if lexical >= rule["lexical_threshold"]
                   else rule["semantic_token_floor"])
        sequence = SequenceMatcher(None, words[left], words[right], autojunk=False)
        if sequence.quick_ratio() >= minimum and sequence.ratio() >= minimum:
            accepted.append((left, right))
            union(left, right)
    for left, right in rule.get("reviewed_match_pairs", []):
        accepted.append((left, right))
        union(left, right)
    keys = [f"curated-group:{records[root(i)]['sample_id']}" for i in range(len(records))]
    stratify = [
        {"template": r["text"], "piatlas": r["technique_codes"], "sources": r["sources"]}
        for r in records
    ]
    assignments = stratified_group_split(stratify, seed=42, group_keys=keys)
    assignments = balance_assignments(stratify, keys, assignments)
    for record, key in zip(records, keys):
        record.update(group_id=key, split=assignments[key])
    if any(records[a]["split"] != records[b]["split"] for a, b in accepted):
        raise RuntimeError("An accepted duplicate crosses split boundaries")

    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=512, direction="right")
    long_samples = []
    for record in records:
        end = len(record["text"])
        if record["token_length"] > 512:
            encoding = tokenizer.encode(record["text"])
            end = max(b for (a, b), special in zip(encoding.offsets, encoding.special_tokens_mask)
                      if not special)
        for item in record["evidence"]:
            item["truncation_512"] = [
                "removed" if a >= end else "partial" if b > end else "retained"
                for a, b in item["spans"]
            ]
        if record["token_length"] > 512:
            long_samples.append({
                "sample_id": record["sample_id"], "split": record["split"],
                "token_length": record["token_length"], "last_retained_character": end,
                "evidence_by_class": {
                    label: Counter(
                        state for item in record["evidence"] if item["class"] == label
                        for state in (item["truncation_512"] or ["no_span"])
                    ) for label in LABEL_ORDER
                },
            })
    return records, accepted, long_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("--embedding-model", type=Path)
    parser.add_argument("--rule", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = read_jsonl(args.input)
    if len(records) != 4663 or len({r["sample_id"] for r in records}) != 4663:
        raise ValueError("Expected the 4,663 unique Curated IDs")
    if args.embedding_model:
        args.candidates.parent.mkdir(parents=True, exist_ok=True)
        with args.candidates.open("x", encoding="utf-8") as handle:
            for candidate in similarities(records, args.embedding_model):
                handle.write(json.dumps(candidate) + "\n")
        return
    if not (args.rule and args.tokenizer and args.output):
        parser.error("Pass --embedding-model for screening, or --rule, --tokenizer and --output")
    rule = json.loads(args.rule.read_text(encoding="utf-8"))
    candidates = read_jsonl(args.candidates)
    records, accepted, long_samples = freeze(
        records, candidates, rule, Tokenizer.from_file(str(args.tokenizer))
    )
    args.output.mkdir(parents=True)
    manifest = [{key: r[key] for key in ("sample_id", "group_id", "split", "labels", "sources")}
                for r in records]
    write_jsonl(args.output / "curated.jsonl", records)
    write_jsonl(args.output / "split_manifest.jsonl", manifest)
    summaries, groups = {}, {}
    for split in SPLIT_RATIOS:
        subset = [r for r in records if r["split"] == split]
        groups[split] = {r["group_id"] for r in subset}
        summaries[split] = summarize(subset)
        summaries[split]["evidence_truncation_by_class"] = {
            label: Counter(
                state for r in subset for item in r["evidence"] if item["class"] == label
                for state in (item["truncation_512"] or ["no_span"])
            )
            for label in LABEL_ORDER
        }
    intersections = {f"{a}__{b}": len(groups[a] & groups[b])
                     for a, b in itertools.combinations(SPLIT_RATIOS, 2)}
    if any(intersections.values()):
        raise RuntimeError("A group crosses split boundaries")
    stats = {"seed": 42, "rule": rule, "splits": summaries, "group_intersections": intersections,
             "accepted_edges": len(set(accepted)), "cross_split_accepted_edges": 0,
             "long_samples": long_samples, "input_sha256": digest(args.input),
             "candidates_sha256": digest(args.candidates), "tokenizer_sha256": digest(args.tokenizer),
             "manifest_sha256": digest(args.output / "split_manifest.jsonl"),
             "curated_sha256": digest(args.output / "curated.jsonl")}
    (args.output / "statistics.json").write_text(json.dumps(stats, indent=2) + "\n",
                                                  encoding="utf-8")
    print({split: stats["splits"][split]["samples"] for split in SPLIT_RATIOS})


if __name__ == "__main__":
    main()
