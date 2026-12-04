"""Load the shared dataset built by data_prep/build.py (run from the repo root).

    from data_prep import load_split, texts_and_labels
    rows = load_split("train")            # provided links + scraped 2023-2025 links
    X, y = texts_and_labels(rows)         # headline strings, 0 = FoxNews, 1 = NBC

    load_split("val")                     # scraped 2026 links
    load_split("extended")                # scraped pre-2023 links, kept apart
    load_split("original")                # only the provided links

Every row is a dictionary with at least `text` (the headline exactly as the
leaderboard shows it), `label`, `source`, `section` and `in_original_section`;
see data_prep/README.md for the columns and how they were built.
"""
from __future__ import annotations

import csv
from pathlib import Path

from .links import LABEL_TO_ID

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "processed"
FILES = {
    "original": ("original.csv",),
    "train": ("original.csv", "scraped_train.csv"),
    "val": ("scraped_val.csv",),
    "extended": ("scraped_extended.csv",),
}


def load_split(split: str, processed_dir: Path | str = PROCESSED_DIR, drop_val_overlap: bool = True) -> list[dict]:
    """Rows of one split as dictionaries, in file order.

    Provided links are never removed from `original.csv`, so a few of them
    share a headline with the validation set; `load_split` leaves those out of
    "train" and "original" unless drop_val_overlap is False.
    """
    if split not in FILES:
        raise ValueError(f"Unknown split {split!r}; choose from {sorted(FILES)}")
    rows = []
    for name in FILES[split]:
        path = Path(processed_dir) / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Build it with:  python3 data_prep/build.py")
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if not (drop_val_overlap and name == "original.csv" and row["in_val"] == "True"):
                    rows.append(row)
    return rows


def texts_and_labels(rows: list[dict]) -> tuple[list[str], list[int]]:
    """(headline strings, integer labels) with FoxNews = 0 and NBC = 1."""
    return [row["text"] for row in rows], [LABEL_TO_ID[row["label"]] for row in rows]
