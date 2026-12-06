"""Siri's logistic regression settings on the team's split.

analysis/logistic_regression.py trains TF-IDF over word 1-2 grams with a
logistic regression on a random 80/20 split of data/url_train_combined.csv, the
November merge of the provided links and the first scrape. The links of 2026
are in both halves there, so its score cannot sit next to the other models'.
This runs the same vectorizer and classifier on the team's split instead: the
training table only, scored on the 2026 validation links (data_prep/README.md).
Her four experiments are repeated in that setting: the regularization
strength, word n-grams alone against bigrams alone, and dimensionality
reduction (TruncatedSVD) before the classifier.

Run from the repo root:  .venv/bin/python analysis/logistic_regression_shared.py
Prints a table and appends one line per fitted classifier to
results/finetune.jsonl ("settings": "Siri"). Every model is trained on the
training table only.
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_prep import load_split, texts_and_labels  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results/finetune.jsonl"
FEATURES = "TF-IDF (Siri's settings)"
FOX, NBC = 0, 1
STRENGTHS = (0.01, 0.1, 1.0, 10.0, 100.0)  # the grid of analysis/logistic_regression.py
NGRAMS = ((1, 1), (2, 2), (1, 2))  # her second experiment; (1, 2) is the main model
DIMENSIONS = (2, 10, 25, 50, 100, 200)  # her third experiment


def t(msg: str) -> None:
    """Timestamped debug print."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def vectorizer(ngram_range: tuple[int, int]) -> TfidfVectorizer:
    """Her settings: word n-grams, sublinear term frequency, terms in 3 to 50% of the headlines."""
    return TfidfVectorizer(ngram_range=ngram_range, min_df=3, max_df=0.5, sublinear_tf=True)


def classifier(strength: float) -> LogisticRegression:
    return LogisticRegression(C=strength, penalty="l2", solver="liblinear", max_iter=1000, random_state=42)


def record(rows: list[dict], ngram_range, reduction: str, strength: float, pred: np.ndarray, y_val: np.ndarray,
           fit_seconds: float, end_to_end_ms: float, predict_ms: float, train_rows: int, **extra) -> None:
    result = {"accuracy": float(np.mean(pred == y_val)), "fox_recall": float(np.mean(pred[y_val == FOX] == FOX)),
              "nbc_recall": float(np.mean(pred[y_val == NBC] == NBC))}
    name = f"{FEATURES} | {reduction} | logistic regression"
    row = {"name": name, "family": "classical", "settings": "analysis/logistic_regression.py (Siri)", "features": FEATURES,
           "train_rows": train_rows, "val_rows": len(y_val), "ngram_range": list(ngram_range), "reduction": reduction,
           "classifier": "logistic regression", "C": strength, "seconds": round(fit_seconds),
           "end_to_end_ms_per_link": end_to_end_ms, "predict_ms_per_link": predict_ms, **result, **extra,
           "when": datetime.now().isoformat(timespec="seconds")}
    for key in ("end_to_end_ms_per_link", "predict_ms_per_link"):  # not timed for the n-gram and SVD variants
        if isinstance(row[key], float) and math.isnan(row[key]):
            row[key] = None
    rows.append(row)
    t(f"{name} C={strength:<6g}: accuracy {result['accuracy']:.4f} (Fox {result['fox_recall']:.4f}, "
      f"NBC {result['nbc_recall']:.4f}), {row['seconds']} s")
    with open(RESULTS, "a") as f:
        f.write(json.dumps(row) + "\n")


def main() -> None:
    X_train, y_train = texts_and_labels(load_split("train"))
    X_val, y_val = texts_and_labels(load_split("val"))
    y, yv = np.array(y_train), np.array(y_val)
    rows: list[dict] = []
    t(f"{len(y):,} training and {len(yv):,} validation headlines")

    # --- the main model: word 1-2 grams, every strength of her grid ---
    vec = vectorizer((1, 2))
    started = time.time()
    features = vec.fit_transform(X_train)
    t(f"word 1-2 grams: {features.shape[1]:,} features, fitted in {time.time() - started:.0f} s")
    started = time.time()
    features_val = vec.transform(X_val)
    vectorize_ms = (time.time() - started) / len(X_val) * 1000
    for strength in STRENGTHS:
        started = time.time()
        clf = classifier(strength).fit(features, y)
        fit_seconds = time.time() - started
        started = time.time()
        pred = clf.predict(features_val)
        predict_ms = (time.time() - started) / len(X_val) * 1000
        record(rows, (1, 2), "none", strength, pred, yv, fit_seconds, vectorize_ms + predict_ms, predict_ms, len(y))

    # --- her second experiment: words alone, bigrams alone ---
    for ngram_range in NGRAMS[:2]:
        vec = vectorizer(ngram_range)
        train, other = vec.fit_transform(X_train), vec.transform(X_val)
        started = time.time()
        pred = classifier(1.0).fit(train, y).predict(other)
        record(rows, ngram_range, "none", 1.0, pred, yv, time.time() - started, np.nan, np.nan, len(y),
               num_features=train.shape[1])
        t(f"{ngram_range}: {train.shape[1]:,} features")

    # --- her third experiment: fewer dimensions before the classifier ---
    for dimensions in DIMENSIONS:
        svd = TruncatedSVD(n_components=dimensions, random_state=42)
        train, other = svd.fit_transform(features), svd.transform(features_val)
        started = time.time()
        pred = classifier(1.0).fit(train, y).predict(other)
        record(rows, (1, 2), f"SVD {dimensions}", 1.0, pred, yv, time.time() - started, np.nan, np.nan, len(y),
               variance_kept=float(svd.explained_variance_ratio_.sum()))

    print("\n| n-grams | reduction | C | accuracy | Fox recall | NBC recall | fit (s) |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        print(f"| {tuple(row['ngram_range'])} | {row['reduction']} | {row['C']:g} | {row['accuracy']:.4f} | "
              f"{row['fox_recall']:.4f} | {row['nbc_recall']:.4f} | {row['seconds']} |")
    t(f"recorded {len(rows)} classifiers in {RESULTS.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
