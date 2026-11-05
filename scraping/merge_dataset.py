"""Merge the original url_train.csv with scraped Fox/NBC links into one
balanced, deduplicated training CSV.

- Deduplicates by exact URL across all sources.
- Subsamples the majority class (Fox) with a fixed seed so classes are
  balanced; the model trains on all NBC links plus an equal number of Fox.
- Output keeps the single `url` column format of url_train.csv so it drops
  straight into prepare_data / train_baseline.py.

Full unbalanced CSVs remain in scraped/ for the report's dataset deliverable.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
from urllib.parse import urlparse


def label_for(url: str) -> str:
    host = urlparse(url).netloc.lower()
    if "foxnews" in host:
        return "FoxNews"
    if "nbcnews" in host:
        return "NBC"
    return ""


def read_urls(path: str) -> list[str]:
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        col = "url" if "url" in (reader.fieldnames or []) else None
        out = []
        for row in (reader if col else csv.reader(f)):
            u = (row["url"] if col else row[0]).strip()
            if u:
                out.append(u)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", default="data/url_train.csv")
    parser.add_argument("--fox", default="scraped/fox_links.csv")
    parser.add_argument("--nbc", default="scraped/nbc_links.csv")
    parser.add_argument("--output", default="scraped/url_train_combined.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    by_label: dict[str, list[str]] = {"FoxNews": [], "NBC": []}
    seen: set[str] = set()
    stats: dict[str, int] = {}

    for path in (args.original, args.fox, args.nbc):
        added = {"FoxNews": 0, "NBC": 0}
        for u in read_urls(path):
            lab = label_for(u)
            if lab == "" or u in seen:
                continue
            seen.add(u)
            by_label[lab].append(u)
            added[lab] += 1
        stats[path] = added["FoxNews"] + added["NBC"]
        print(f"{path}: +{added['FoxNews']} Fox, +{added['NBC']} NBC (new, labeled)")

    n = min(len(by_label["FoxNews"]), len(by_label["NBC"]))
    rng.shuffle(by_label["FoxNews"])
    fox = by_label["FoxNews"][:n]
    nbc = by_label["NBC"]
    combined = fox + nbc
    rng.shuffle(combined)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["url"])
        writer.writerows([[u] for u in combined])
    print(f"Balanced: {n} Fox + {len(nbc)} NBC = {len(combined)} rows -> {args.output}")


if __name__ == "__main__":
    main()
