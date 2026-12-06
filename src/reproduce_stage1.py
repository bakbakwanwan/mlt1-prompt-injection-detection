"""Re-run the legacy Stage 1 DistilBERT on the official NeurAlchemy Core splits."""

import argparse
from collections import Counter
import csv
import importlib.metadata
import json
import math
from pathlib import Path
import re
import sys

import pyarrow as pa
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

from src import pipeline
from src.experiment_io import sha256_file as digest, write_json as save_json


SPLITS = ("train", "validation", "test")
CORE_COUNTS = {"train": (1741, 2650), "validation": (407, 534), "test": (390, 552)}
BASE_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
LABELS = tuple(pipeline.LABEL_NAMES)
SETTINGS = {"epochs": 3, "batch_size": 8, "max_length": 256, "learning_rate": 2e-5, "seed": 42}
PRESENTATION = {"precision": .9556, "recall": .9746, "f1": .9650,
                "fpr": .0641, "fnr": 14 / 552,
                "confusion_matrix": {"tn": 365, "fp": 25, "fn": 14, "tp": 538}}


def prepare(core, output):
    official = json.loads((core / "dataset_dict.json").read_text(encoding="utf-8"))
    if set(official["splits"]) != set(SPLITS):
        raise ValueError("Expected the three official Core partitions")
    destination = output / "core_csv"
    sources = {}
    groups, texts = set(), set()
    data = {}
    for split in SPLITS:
        folder = core / split
        info = json.loads((folder / "dataset_info.json").read_text(encoding="utf-8"))
        if info["config_name"] != "core":
            raise ValueError(f"{folder} does not identify itself as Core")
        state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
        rows = []
        arrows = {}
        for entry in state["_data_files"]:
            path = folder / entry["filename"]
            with pa.memory_map(str(path), "r") as handle:
                rows.extend(pa.ipc.open_stream(handle).read_all().to_pylist())
            arrows[path.name] = digest(path)
        counts = Counter(r["label"] for r in rows)
        if counts != Counter(dict(enumerate(CORE_COUNTS[split]))) or any(r["augmented"] for r in rows):
            raise ValueError(f"{split} disagrees with the official, unaugmented Core split")
        split_groups = {r["group_id"] for r in rows}
        normalized = {re.sub(r"\s+", " ", r["text"].strip().lower()) for r in rows}
        if len(split_groups) != len(rows) or not all(split_groups) or groups & split_groups:
            raise ValueError(f"Unexpected group overlap in official Core {split}")
        if texts & normalized:
            raise ValueError(f"Unexpected normalized text overlap in official Core {split}")
        groups.update(split_groups)
        texts.update(normalized)
        data[split] = rows
        sources[split] = {"arrow_sha256": arrows, "fingerprint": state.get("_fingerprint"),
                          "samples": len(rows), "label_counts": dict(counts),
                          "normalized_unique_texts": len(normalized), "groups": len(split_groups)}
    destination.mkdir(parents=True)
    for split, rows in data.items():
        path = destination / f"{split}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("sample_id", "group_id", "text", "label"))
            writer.writerows((f"core:{split}:{i}", row["group_id"], row["text"], row["label"])
                             for i, row in enumerate(rows))
        actual = pipeline.read_split(path)
        if actual.texts != [r["text"] for r in rows] or actual.labels != [r["label"] for r in rows]:
            raise ValueError(f"CSV conversion changed row order, text or labels for {split}")
        sources[split]["csv_sha256"] = digest(path)
    save_json(output / "dataset.json", {"dataset": "neuralchemy/Prompt-injection-dataset",
                                      "config": "core", "sources": sources})


def binary_metrics(rows, threshold):
    counts = Counter((r["label_id"], int(r["attack_score"] >= threshold)) for r in rows)
    tn, fp, fn, tp = [counts[y, p] for y, p in ((0, 0), (0, 1), (1, 0), (1, 1))]

    def divide(n, d):
        return n / d if d else 0.0

    return {"threshold": threshold, "samples": len(rows), "precision": divide(tp, tp + fp),
            "recall": divide(tp, tp + fn), "f1": divide(2 * tp, 2 * tp + fp + fn),
            "fpr": divide(fp, fp + tn), "fnr": divide(fn, fn + tp),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}}


def choose_threshold(validation):
    curve = [binary_metrics(validation, i / 100) for i in range(5, 96)]
    choice = max(curve, key=lambda r: (
        r["f1"], -abs(round(r["threshold"] * 100) - 50), -r["threshold"]
    ))
    return choice["threshold"], curve


@torch.inference_mode()
def collect(path, model, tokenizer, config):
    split = pipeline.read_split(path)
    with path.open(encoding="utf-8", newline="") as handle:
        metadata = [(row["sample_id"], row["group_id"]) for row in csv.DictReader(handle)]
    ids = {name: int(i) for i, name in model.config.id2label.items()}
    if ids != {"BENIGN": 0, "ATTACK": 1} or model.config.label2id != ids:
        raise ValueError("Saved checkpoint has an unexpected Stage 1 label mapping")
    batches = pipeline.make_batches(split, tokenizer, config["batch_size"], config["max_length"])
    model.eval()
    rows = []
    for batch in batches:
        labels = batch.pop("labels").tolist()
        logits = model(**batch.to(config["device"])).logits
        scores = logits.softmax(dim=-1)[:, ids["ATTACK"]].tolist()
        for y, z, p in zip(labels, logits.tolist(), scores):
            if not all(math.isfinite(v) for v in (*z, p)):
                raise RuntimeError("Nonfinite Stage 1 output")
            sample, group = metadata[len(rows)]
            rows.append({"sample_id": sample, "group_id": group, "label_id": y,
                         "label": LABELS[y], "raw_logits": dict(zip(LABELS, z)),
                         "attack_score": p})
    if len(rows) != len(metadata):
        raise RuntimeError("Unexpected count when collecting predictions")
    return rows


def train(args):
    prepare(args.core, args.output)
    models = args.base_model
    config = {**SETTINGS, "device": args.device, "core": str(args.core), "base_model": str(models),
              "base_revision": BASE_REVISION, "base_files_sha256": {
                  name: digest(models / name)
                  for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")
              }, "training_code": "src.pipeline.train_distilbert",
              "training_code_sha256": digest(Path(pipeline.__file__)),
              "optimizer": "torch.optim.AdamW defaults, weight_decay=0.01",
              "dtype": "float32", "loss": "two-class cross entropy",
              "selection": "max Validation attack F1 at >=0.5; first epoch on ties",
              "python": sys.version, "dependencies": {
                  name: importlib.metadata.version(name) for name in
                  ("torch", "transformers", "tokenizers", "pandas", "scikit-learn", "pyarrow", "captum")
              }, "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None}
    save_json(args.output / "run_config.json", config)
    paths = {name: args.output / "core_csv" / f"{name}.csv" for name in SPLITS}
    splits = {name: pipeline.read_split(path) for name, path in paths.items()}
    set_seed(config["seed"])
    legacy = pipeline.train_distilbert(
        argparse.Namespace(base_model=models, **{k: config[k] for k in (*SETTINGS, "device")}),
        splits, args.output / "distilbert",
    )
    save_json(args.output / "legacy_metrics.json", legacy)


def evaluate(output):
    config = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    dataset = json.loads((output / "dataset.json").read_text(encoding="utf-8"))
    paths = {split: output / "core_csv" / f"{split}.csv" for split in SPLITS}
    if any(digest(path) != dataset["sources"][split]["csv_sha256"] for split, path in paths.items()):
        raise ValueError("The prepared Core CSVs differ from the training inputs")
    model_path = output / "distilbert"
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, local_files_only=True).to(config["device"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    validation = collect(paths["validation"], model, tokenizer, config)
    threshold, curve = choose_threshold(validation)
    save_json(output / "thresholds.json", {
        "fixed": .5, "validation_f1": threshold, "selection_split": "validation",
        "objective": "maximum binary ATTACK F1", "grid": "0.05-0.95 in steps of 0.01",
        "tie_break": "closest to 0.5, then smaller", "validation_grid": curve,
    })
    test = collect(paths["test"], model, tokenizer, config)
    metrics = {}
    for split, rows in (("validation", validation), ("test", test)):
        metrics[split] = {name: binary_metrics(rows, t)
                          for name, t in (("fixed_0.5", .5), ("validation_f1", threshold))}
        with (output / f"{split}_predictions.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                row["predictions"] = {"fixed_0.5": LABELS[int(row["attack_score"] >= .5)],
                                      "validation_f1": LABELS[int(row["attack_score"] >= threshold)]}
                handle.write(json.dumps(row) + "\n")
    legacy = json.loads((output / "legacy_metrics.json").read_text(encoding="utf-8"))
    for split in legacy:
        for metric in ("precision", "recall", "f1"):
            if not math.isclose(legacy[split][metric], metrics[split]["fixed_0.5"][metric]):
                raise RuntimeError("Re-scored fixed-threshold metrics disagree with legacy training")
    comparison = {k: 100 * (metrics["test"]["fixed_0.5"][k] - PRESENTATION[k])
                  for k in ("precision", "recall", "f1", "fpr", "fnr")}
    save_json(output / "metrics.json", {
        **metrics, "presentation_test_fixed_0.5": PRESENTATION,
        "test_fixed_minus_presentation_percentage_points": comparison,
        "checkpoint_sha256": digest(model_path / "model.safetensors"),
    })
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, default=Path("data/raw/neuralchemy_core"))
    parser.add_argument("--base-model", type=Path,
                        default=Path("artifacts/shared/models/distilbert-base-uncased"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if not args.evaluate_only:
        if args.output.exists():
            parser.error("training requires a new output path")
        train(args)
    evaluate(args.output)


if __name__ == "__main__":
    main()
