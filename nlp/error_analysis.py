"""Where a model's validation errors are.

    .venv/bin/python -m nlp.error_analysis results/val_probs/bert-base-uncased.npy

Reads a probability file written by nlp.validation_predictions.py together with
the 2026 validation table, and prints tables for the report: accuracy by
headline length, by month and by section, then the most confident mistakes.
Sections that only one outlet has make a headline easy; the shared ones
(politics, sports, ...) are where the model has to know the wording.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_prep import load_split

FOX = "FoxNews"


def markdown(rows: list[list], header: list[str]) -> None:
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")


def by(frame: pd.DataFrame, column: str, title: str, min_links: int = 1, limit: int = 0) -> None:
    """Links, accuracy and Fox share per value of a column, in the table's own order."""
    print(f"\n**{title}**\n")
    groups = frame.groupby(column, observed=True, sort=False)
    table = pd.DataFrame({"links": groups.size(), "accuracy": groups["correct"].mean(), "fox": groups["fox"].mean()})
    table = table[table["links"] >= min_links]
    if limit:
        table = table.head(limit)
    markdown([[name, int(r.links), f"{r.accuracy:.4f}", f"{r.fox:.2f}"] for name, r in table.iterrows()],
             [column, "links", "accuracy", "share that is Fox"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probs", type=Path, help="results/val_probs/<name>.npy")
    ap.add_argument("--examples", type=int, default=10, help="most confident mistakes shown per outlet")
    args = ap.parse_args()

    probs = np.load(args.probs)
    rows = load_split("val")
    if len(rows) != len(probs):
        raise SystemExit(f"{args.probs} has {len(probs)} probabilities, the validation table {len(rows)} links.")
    frame = pd.DataFrame({"text": [row["text"] for row in rows], "label": [row["label"] for row in rows],
                          "n_words": [int(row["n_words"]) for row in rows], "section": [row["section"] for row in rows],
                          "month": [row["lastmod"][:7] for row in rows]})
    frame["fox"] = frame["label"] == FOX
    frame["p_nbc"] = probs
    frame["correct"] = (probs > 0.5) != frame["fox"]

    print(f"\n**{args.probs.stem}: accuracy {frame['correct'].mean():.4f} on {len(frame)} links "
          f"(Fox recall {frame.loc[frame.fox, 'correct'].mean():.4f}, NBC recall {frame.loc[~frame.fox, 'correct'].mean():.4f})**")
    frame["length"] = pd.cut(frame["n_words"], [-1, 6, 10, 100], labels=["at most 6 words", "7 to 10 words", "11 or more words"])
    by(frame, "length", "By headline length")
    by(frame, "month", "By month of 2026")
    by(frame, "section", "By section, largest 15", limit=15)

    print(f"\n**The {args.examples} most confident mistakes per outlet**\n")
    mistakes = frame[~frame["correct"]].assign(sure=lambda d: (d["p_nbc"] - 0.5).abs())
    for outlet in (True, False):
        worst = mistakes[mistakes["fox"] == outlet].sort_values("sure", ascending=False).head(args.examples)
        print(f"True label {'Fox' if outlet else 'NBC'}:\n")
        markdown([[f"{r.p_nbc:.3f}", r.section, r.text[:80]] for _, r in worst.iterrows()], ["P(NBC)", "section", "headline"])
        print()


if __name__ == "__main__":
    main()
