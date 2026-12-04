"""Merge the original url_train.csv with scraped Fox/NBC links into one
balanced, deduplicated training CSV of full links.

This only selects links; it does not turn them into model inputs. Reducing each link
to the test format (spec 2.3.2) is left to preprocessing.

Each scraped link must survive every step:
  1. Normalize: https://www.<host>/<path>, no query string, fragment or trailing slash.
  2. Keep only www.foxnews.com / www.nbcnews.com; the label comes from the host.
  3. Keep only top-level sections that appear in url_train.csv (the test set is drawn
     like the training set), unless --all-sections. This drops e.g. NBC's top-level
     /video/ and /author/ pages and Fox's outkick-* sections.
  4. Deduplicate on the normalized link. url_train.csv rows win, so a scraped copy of
     a url_train link is dropped.
  5. Subsample the larger class's scraped links (fixed --seed) so both labels end up
     with the same total, unless --no-balance.

Usage:
    python scraping/merge_dataset.py                       # scraped/{fox,nbc}_links.csv
    python scraping/merge_dataset.py --extra scraped/nbc_links_2020.csv

Output columns: url, label, origin. prepare_data only reads `url`, so the file drops
straight into src/train_baseline.py. Full unbalanced link lists stay in scraped/ for
the report's dataset deliverable.
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import random
from urllib.parse import urlparse

LABELS = {"www.foxnews.com": "FoxNews", "www.nbcnews.com": "NBC"}


def normalize(url: str) -> str | None:
    p = urlparse(url.strip())
    host = p.netloc.lower()
    if not host.startswith("www."):
        host = "www." + host
    if host not in LABELS or not p.path.strip("/"):
        return None
    return f"https://{host}{p.path.rstrip('/')}"


def section(url: str) -> tuple[str, str]:
    p = urlparse(url)
    return p.netloc, p.path.strip("/").split("/")[0]


def read_urls(path: str) -> list[str]:
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if "url" in (reader.fieldnames or []):
            return [row["url"].strip() for row in reader if row.get("url")]
        f.seek(0)
        return [row[0].strip() for row in csv.reader(f) if row]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original", default="data/url_train.csv")
    ap.add_argument("--fox", default="scraped/fox_links.csv")
    ap.add_argument("--nbc", default="scraped/nbc_links.csv")
    ap.add_argument("--extra", nargs="*", default=[], help="more scraped CSVs with a `url` column")
    ap.add_argument("--output", default="scraped/url_train_combined.csv")
    ap.add_argument("--all-sections", action="store_true")
    ap.add_argument("--no-balance", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows, seen = [], set()
    train_urls = read_urls(args.original)
    allowed_sections = {section(u) for u in map(normalize, train_urls) if u}
    for u in train_urls:
        n = normalize(u)
        if n is None:
            continue
        seen.add(n)
        rows.append({"url": u, "label": LABELS[urlparse(n).netloc], "origin": "url_train"})

    dropped = collections.Counter()
    scraped = []
    for path in [args.fox, args.nbc, *args.extra]:
        if not os.path.exists(path):
            print(f"{path}: not found, skipping")
            continue
        for u in read_urls(path):
            n = normalize(u)
            if n is None:
                dropped["other host / no path"] += 1
                continue
            if not args.all_sections and section(n) not in allowed_sections:
                dropped["section not in url_train"] += 1
                continue
            if n in seen:
                dropped["duplicate link"] += 1
                continue
            seen.add(n)
            scraped.append({"url": n, "label": LABELS[urlparse(n).netloc], "origin": "scraped"})

    if not args.no_balance:
        totals = collections.Counter(r["label"] for r in rows + scraped)
        target = min(totals.values())
        rng = random.Random(args.seed)
        rng.shuffle(scraped)
        kept, have = [], collections.Counter(r["label"] for r in rows)
        for r in scraped:
            if have[r["label"]] < target:
                kept.append(r)
                have[r["label"]] += 1
            else:
                dropped["balancing"] += 1
        scraped = kept

    out_rows = rows + scraped
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["url", "label", "origin"])
        w.writeheader()
        w.writerows(out_rows)

    print(f"wrote {len(out_rows)} rows to {args.output}")
    print("by origin/label:", dict(collections.Counter((r["origin"], r["label"]) for r in out_rows)))
    print("dropped scraped links:", dict(dropped))


if __name__ == "__main__":
    main()
