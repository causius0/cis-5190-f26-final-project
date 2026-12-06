"""Principal component analysis before a simple classifier: does it help?

TF-IDF vectors of headlines are sparse and high-dimensional, and a linear
classifier such as logistic regression works on them directly. This checks what
happens when they are first reduced to a few hundred dense dimensions: principal
component analysis in the form that suits sparse input (TruncatedSVD, also
called latent semantic analysis), then logistic regression or a perceptron.
The same classifiers run without the reduction, and logistic regression runs on
frozen BERT-base vectors (nlp/frozen_embeddings.py) with plain PCA and without,
so each pair differs only in the reduction.

Run from the repo root:  .venv/bin/python analysis/pca_classifiers.py
Reads processed/ (build it first with data_prep/build.py). Prints a table and
appends one line per fitted classifier to results/finetune.jsonl. Every model is
scored on the 2026 validation links and trained on the training table only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Perceptron

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_prep import load_split, texts_and_labels  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
FEATURES = REPO_ROOT / "results/features"
RESULTS = REPO_ROOT / "results/finetune.jsonl"
SEED = 42
FOX, NBC = 0, 1
DIMENSIONS = (64, 128, 256, 512)  # dense dimensions kept after the reduction
STRENGTHS = (0.1, 1.0, 10.0)  # inverse regularization of the logistic regression; lower is more regularized


def t(msg: str) -> None:
    """Timestamped debug print."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def score(pred: np.ndarray, y: np.ndarray) -> dict:
    """Accuracy and per-outlet recall."""
    return {"accuracy": float(np.mean(pred == y)), "fox_recall": float(np.mean(pred[y == FOX] == FOX)),
            "nbc_recall": float(np.mean(pred[y == NBC] == NBC))}


def standardize(train: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Columns with mean 0 and deviation 1 on the training rows, so that one C acts evenly."""
    mean, std = train.mean(0), train.std(0) + 1e-6
    return (train - mean) / std, (other - mean) / std


def perceptron() -> Perceptron:
    return Perceptron(class_weight="balanced", max_iter=100, tol=1e-3, random_state=SEED)


class Table:
    """One line per fitted classifier: printed at the end and appended to results/finetune.jsonl."""

    def __init__(self, train_rows: int, val_rows: int):
        self.rows, self.train_rows, self.val_rows = [], train_rows, val_rows

    def record(self, features: str, reduction: str, classifier: str, strength, pred: np.ndarray, y_val: np.ndarray,
               started: float, **extra) -> dict:
        result = score(pred, y_val)
        row = {"features": features, "reduction": reduction, "classifier": classifier, "C": strength,
               "seconds": round(time.time() - started), **result, **extra}
        self.rows.append(row)
        t(f"{features} | {reduction} | {classifier} C={strength}: accuracy {result['accuracy']:.4f} "
          f"(Fox {result['fox_recall']:.4f}, NBC {result['nbc_recall']:.4f}), {row['seconds']} s")
        with open(RESULTS, "a") as f:
            f.write(json.dumps({"name": f"{features} | {reduction} | {classifier}", "family": "classical",
                                "train_rows": self.train_rows, "val_rows": self.val_rows,
                                "when": datetime.now().isoformat(timespec="seconds"), **row}) + "\n")
        return row

    def print(self) -> None:
        header = ["features", "reduction", "classifier", "C", "accuracy", "Fox recall", "NBC recall", "fit time (s)"]
        print("\n| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
        for row in self.rows:
            cells = (row["features"], row["reduction"], row["classifier"], row["C"], f"{row['accuracy']:.4f}",
                     f"{row['fox_recall']:.4f}", f"{row['nbc_recall']:.4f}", row["seconds"])
            print("| " + " | ".join(str(c) for c in cells) + " |")


def frozen_bert(X_train: list[str], X_val: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Frozen BERT-base vectors of both tables, computed once and kept under results/features."""
    FEATURES.mkdir(parents=True, exist_ok=True)
    paths = [FEATURES / "bert-frozen-train.npy", FEATURES / "bert-frozen-val.npy"]
    if not all(path.is_file() for path in paths):
        import torch
        from nlp.frozen_embeddings import embed
        from nlp.load_pretrained import fetch, load_encoder
        from nlp.transformer import BertModel, WordPieceTokenizer

        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        config, vocab, state_dict = fetch("bert-base-uncased")
        tokenizer = WordPieceTokenizer(vocab, max_len=48)
        encoder = BertModel(**config)
        load_encoder(encoder, state_dict, "bert-base-uncased")
        encoder.to(device)
        for path, texts in zip(paths, (X_train, X_val)):
            t(f"encoding {len(texts)} headlines with the frozen encoder ({device})")
            np.save(path, embed(encoder, tokenizer, texts, device).astype(np.float16))
    return tuple(np.load(path).astype(np.float32) for path in paths)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-bert", action="store_true", help="only the TF-IDF features (the BERT vectors take a while)")
    args = ap.parse_args()

    X_train, y_train = texts_and_labels(load_split("train"))
    X_val, y_val = texts_and_labels(load_split("val"))
    y, yv = np.array(y_train), np.array(y_val)
    table = Table(len(y), len(yv))

    # --- TF-IDF vectors of the headlines ---
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=1_000_000, sublinear_tf=True, dtype=np.float32)
    t(f"TF-IDF of {len(y)} training and {len(yv)} validation headlines")
    features, features_val = vec.fit_transform(X_train), vec.transform(X_val)
    t(f"{features.shape[1]:,} word and bigram features")

    t("without reduction")
    started = time.time()
    # The same logistic regression as analysis/extended_set_check.py.
    clf = LogisticRegression(C=10.0, solver="liblinear", class_weight="balanced", max_iter=1000).fit(features, y)
    table.record("TF-IDF", "none", "logistic regression", 10.0, clf.predict(features_val), yv, started)
    started = time.time()
    table.record("TF-IDF", "none", "perceptron", None, perceptron().fit(features, y).predict(features_val), yv, started)

    for dimensions in DIMENSIONS:
        started = time.time()
        svd = TruncatedSVD(n_components=dimensions, random_state=SEED)
        dense, dense_val = standardize(svd.fit_transform(features), svd.transform(features_val))
        kept = float(svd.explained_variance_ratio_.sum())
        t(f"reduced to {dimensions} dimensions in {time.time() - started:.0f} s; they keep {kept:.2%} of the variance")
        started = time.time()
        table.record("TF-IDF", f"SVD {dimensions}", "perceptron", None, perceptron().fit(dense, y).predict(dense_val),
                     yv, started, variance_kept=kept)
        for strength in STRENGTHS:
            started = time.time()
            clf = LogisticRegression(C=strength, max_iter=1000, class_weight="balanced").fit(dense, y)
            table.record("TF-IDF", f"SVD {dimensions}", "logistic regression", strength, clf.predict(dense_val), yv,
                         started, variance_kept=kept)

    # --- frozen BERT-base vectors ---
    if not args.skip_bert:
        dense, dense_val = frozen_bert(X_train, X_val)
        t("frozen BERT-base vectors: 768 dimensions")
        standardized, standardized_val = standardize(dense, dense_val)
        started = time.time()
        clf = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(standardized, y)
        table.record("BERT frozen", "none", "logistic regression", 0.1, clf.predict(standardized_val), yv, started)
        for dimensions in (64, 128, 256):
            pca = PCA(n_components=dimensions, random_state=SEED)
            reduced, reduced_val = standardize(pca.fit_transform(dense), pca.transform(dense_val))
            kept = float(pca.explained_variance_ratio_.sum())
            started = time.time()
            clf = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(reduced, y)
            table.record("BERT frozen", f"PCA {dimensions}", "logistic regression", 0.1, clf.predict(reduced_val), yv,
                         started, variance_kept=kept)
            started = time.time()
            table.record("BERT frozen", f"PCA {dimensions}", "perceptron", None,
                         perceptron().fit(reduced, y).predict(reduced_val), yv, started, variance_kept=kept)

    table.print()


if __name__ == "__main__":
    main()
