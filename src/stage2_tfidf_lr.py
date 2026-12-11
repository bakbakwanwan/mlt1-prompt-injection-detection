"""Train and evaluate a TF-IDF + logistic regression Stage 2 baseline."""

import argparse
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from src.prepare_piatlas import LABEL_ORDER, write_jsonl
from src.stage2 import metrics, read_split, save, thresholds


def build_model(seed=42, min_df=2, max_features=None):
    """Return an independent binary LR classifier for each Stage 2 label."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=min_df,
            max_features=max_features,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
        )),
        ("classifier", OneVsRestClassifier(LogisticRegression(
            max_iter=1000,
            random_state=seed,
            solver="liblinear",
        ))),
    ])


def arrays(records):
    texts = [row["text"] for row in records]
    labels = np.asarray([row["labels"] for row in records], dtype=np.int8)
    return texts, labels


def predict_scores(model, texts):
    scores = np.asarray(model.predict_proba(texts), dtype=float)
    expected = (len(texts), len(LABEL_ORDER))
    if scores.shape != expected or not np.isfinite(scores).all():
        raise RuntimeError(f"Expected finite Stage 2 scores with shape {expected}, got {scores.shape}")
    return scores


def save_predictions(path, records, truth, scores, policies):
    write_jsonl(path, [
        {
            "sample_id": row["sample_id"],
            "labels": y.tolist(),
            "scores": p.tolist(),
            "prediction": {
                name: (p >= threshold).astype(int).tolist()
                for name, threshold in policies.items()
            },
        }
        for row, y, p in zip(records, truth, scores)
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--max-features", type=int)
    args = parser.parse_args()
    if args.min_df < 1:
        parser.error("--min-df must be positive")
    if args.max_features is not None and args.max_features < 1:
        parser.error("--max-features must be positive")

    splits, manifest_hash = read_split(args.data)
    train_texts, y_train = arrays(splits["train"])
    if not np.all((y_train.sum(axis=0) > 0) & (y_train.sum(axis=0) < len(y_train))):
        raise ValueError("Every Stage 2 label needs positive and negative training examples")

    model = build_model(args.seed, args.min_df, args.max_features)
    model.fit(train_texts, y_train)

    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output / "model.joblib")
    vocabulary_size = len(model.named_steps["tfidf"].vocabulary_)
    save(args.output / "run_config.json", {
        "model": "TF-IDF + one-vs-rest logistic regression",
        "data": str(args.data),
        "output": str(args.output),
        "seed": args.seed,
        "label_order": LABEL_ORDER,
        "manifest_sha256": manifest_hash,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "tfidf": {
            "ngram_range": [1, 2],
            "min_df": args.min_df,
            "max_features": args.max_features,
            "sublinear_tf": True,
            "vocabulary_size": vocabulary_size,
        },
        "logistic_regression": {
            "strategy": "one-vs-rest",
            "solver": "liblinear",
            "max_iter": 1000,
            "class_weight": None,
        },
    })

    validation_texts, y_val = arrays(splits["validation"])
    p_val = predict_scores(model, validation_texts)
    test_texts, y_test = arrays(splits["test"])
    p_test = predict_scores(model, test_texts)
    policies = thresholds(y_val, p_val)
    save(args.output / "thresholds.json", {
        "label_order": LABEL_ORDER,
        "policies": policies,
        "selection_split": "validation",
        "grid": "0.05 to 0.95 by 0.01",
        "ties": "closest to 0.5, then smaller",
        "validation_positive_support": y_val.sum(axis=0).astype(int).tolist(),
    })

    results = {}
    for split_name, y, p in (
        ("validation", y_val, p_val),
        ("test", y_test, p_test),
    ):
        results[split_name] = {
            name: metrics(y, p, threshold) for name, threshold in policies.items()
        }
        save_predictions(
            args.output / f"{split_name}_predictions.jsonl",
            splits[split_name], y, p, policies,
        )
    save(args.output / "metrics.json", results)

    summary = {
        split_name: {
            policy: {
                key: values[key]
                for key in ("macro_f1", "micro_f1", "macro_ap", "hamming_loss", "exact_match")
            }
            for policy, values in split_results.items()
        }
        for split_name, split_results in results.items()
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
