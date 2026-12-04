"""Does adding the pre-2023 "extended" links help on 2026 headlines?

TF-IDF (word 1-2 grams) + logistic regression is the simplest model that
reflects the data rather than the architecture, so differences between the
runs below come from the training rows. Every run is scored on the 2026
validation set, overall and on the rows whose section also occurs in
url_train.csv (the closer proxy for the leaderboard):

  A  provided links + scraped 2023-2025 links          the planned training set
  C  extended links only, as many rows as A            old data instead of recent
  D  A + as many extended rows as A                    old data in addition, 1:1
  B  A + extended links, up to --max-extended          all the old data we have
  E  A + 90% of the 2026 links, scored on the other 10% (split by link)

E estimates a leaderboard score for a final model that also trains on 2026
links: several teams sit far above what unseen headlines allow with linear
models, which suggests the hidden validation links are inside the scrapes
their models trained on. --max-train caps the rows of every run.

Run from the repo root:  python3 analysis/extended_set_check.py
Reads processed/ (build it first with data_prep/build.py). Prints a table.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_prep import load_split, texts_and_labels  # noqa: E402

SEED = 42


def t(msg: str) -> None:
    """Timestamped debug print."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def subsample(rows: list[dict], n: int) -> list[dict]:
    """Up to n rows, keeping the label mix of the whole (extended links are
    far more Fox than NBC, and the sample should not change that)."""
    if len(rows) <= n:
        return list(rows)
    by_label: dict[str, list[dict]] = {}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)
    rng = random.Random(SEED)
    out = []
    for group in by_label.values():
        out += rng.sample(group, round(n * len(group) / len(rows)))
    return out


def run(name: str, rows: list[dict], X_val: list[str], y_val: np.ndarray, proxy: np.ndarray, c: float,
        max_train: int = 0) -> list:
    X, y = texts_and_labels(rows if not max_train else subsample(rows, max_train))
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=1_000_000,
                          sublinear_tf=True, dtype=np.float32)
    clf = LogisticRegression(C=c, solver="liblinear", class_weight="balanced", max_iter=1000)
    pred = clf.fit(vec.fit_transform(X), y).predict(vec.transform(X_val))
    fox, nbc = y_val == 0, y_val == 1
    return [name, len(X), f"{np.mean(pred == y_val):.4f}", f"{np.mean(pred[proxy] == y_val[proxy]):.4f}",
            f"{np.mean(pred[fox] == 0):.4f}", f"{np.mean(pred[nbc] == 1):.4f}"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-extended", type=int, default=400_000)
    ap.add_argument("--max-train", type=int, default=0, help="cap on the rows of each run (0 = no cap)")
    ap.add_argument("--C", type=float, default=10.0, help="inverse regularization strength")
    args = ap.parse_args()

    train, val, ext = load_split("train"), load_split("val"), load_split("extended")
    X_val, y_val = texts_and_labels(val)
    y_val, proxy = np.array(y_val), np.array([r["in_original_section"] == "True" for r in val])
    n_a = min(len(train), args.max_train) or len(train)
    t(f"train {len(train)} | val {len(val)} ({proxy.sum()} in provided sections) | extended {len(ext)}")
    if not ext:
        raise SystemExit("No extended rows. Scrape links from before 2023 and rebuild.")

    table = []
    t("A: provided + 2023-2025")
    table.append(run("A provided + 2023-2025", train, X_val, y_val, proxy, args.C, args.max_train))
    t("C: extended only, same size as A")
    table.append(run("C extended only (= size of A)", subsample(ext, n_a), X_val, y_val, proxy, args.C))
    t("D: A + extended, 1:1")
    table.append(run("D A + extended (1:1)", train + subsample(ext, n_a), X_val, y_val, proxy, args.C, 2 * n_a))
    t(f"B: A + extended, up to {args.max_extended}")
    table.append(run("B A + extended (all)", train + subsample(ext, args.max_extended), X_val, y_val, proxy, args.C,
                     n_a + args.max_extended))

    header = ["run", "train rows", "val accuracy", "accuracy, provided sections only", "Fox recall", "NBC recall"]
    print()
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in table:
        print("| " + " | ".join(str(c) for c in row) + " |")

    # E: what a leaderboard score looks like once the final model trains on 2026
    # links too. The 2026 links are split by link: 90% join the training rows
    # and the other 10% are scored, so the scored links were never seen, unlike
    # on the leaderboard where the hidden links come from the same sitemaps.
    rng = random.Random(SEED)
    holdout = set(rng.sample(range(len(val)), len(val) // 10))
    seen, unseen = [r for i, r in enumerate(val) if i not in holdout], [r for i, r in enumerate(val) if i in holdout]
    t("E: A + 90% of the 2026 links, scored on the other 10%")
    X, y = texts_and_labels(subsample(train + seen, n_a + len(seen)) if args.max_train else train + seen)
    Xh, yh = texts_and_labels(unseen)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=1_000_000, sublinear_tf=True, dtype=np.float32)
    clf = LogisticRegression(C=args.C, solver="liblinear", class_weight="balanced", max_iter=1000)
    pred = clf.fit(vec.fit_transform(X), y).predict(vec.transform(Xh))
    print(f"\nE  A + 90% of the 2026 links ({len(X)} rows), scored on the other 10% ({len(Xh)} links): "
          f"accuracy {np.mean(pred == np.array(yh)):.4f}")


if __name__ == "__main__":
    main()
