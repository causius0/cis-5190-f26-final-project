"""Build the shared dataset from the provided links and the scraped links.

Run:  python3 data_prep/build.py
Inputs (never modified): data/url_train.csv and the scraper output in scraped/.
Outputs: processed/*.csv and processed/manifest.json (gitignored), plus
data_prep/REPORT.md with the row counts of every step.

The provided links and the scraped links never share a file. `load_split`
(data_prep/__init__.py) combines them for training and keeps a `source`
column on every row, so each row can be traced to where it came from.

Each scraped link goes through these steps in order; REPORT.md records how
many rows each step removed and why:
  1. Normalize and label (data_prep/links.py). Only www.foxnews.com and
     www.nbcnews.com count as article links, and only links from sitemaps
     that list articles (not NBC's curation hubs, author or static pages).
  2. Reduce to the headline exactly as the leaderboard does, so training
     inputs match test inputs (spec 2.3.2).
  3. Date the link and split by year, i.e. by time. Links scraped for 2026 are
     the validation set and new 2026 scrapes join it automatically; links from
     2023-2025 train together with the provided links; anything older is the
     "extended" set and is kept apart because the URL formats differ.
  4. Drop scraped links that are copies of provided links (the provided row
     wins) and links that were scraped twice.
  5. Drop empty headlines from the extended set only: there they are an
     artifact of old ID-only URL formats that no longer exist.
  6. Drop training and extended headlines that also occur in the validation
     set, so validation measures headlines the model has not seen. Provided
     links are never dropped; they get an `in_val` flag instead.
  7. Flag `in_original_section`: the section also occurs in the provided
     data. Rows from other sections (e.g. Fox outkick-sports) are kept,
     because whether the hidden test set contains them is unknown.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import random
import sys
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):  # run as a script: python3 data_prep/build.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data_prep import links
else:
    from . import links

REPO_ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["url", "label", "text", "n_words", "section", "in_original_section", "in_val",
           "year", "lastmod", "title", "source", "scrape_file"]
FILES = {"original": "original.csv", "train": "scraped_train.csv",
         "val": "scraped_val.csv", "extended": "scraped_extended.csv"}
LABELS = sorted(links.HOST_LABELS.values())  # ['FoxNews', 'NBC']


def t(msg: str) -> None:
    """Timestamped progress print, as in analysis/pca_kmeans_explore.py."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def iter_link_rows(path: Path):
    """Yield rows of a link CSV as dicts: the url,lastmod,title,sitemap files
    scraping/scrape_links.py writes, the older two-column files, or a
    headerless single-column list of links."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if "url" in (reader.fieldnames or []):
            for row in reader:
                if (row.get("url") or "").strip():
                    yield row
            return
        f.seek(0)
        for row in csv.reader(f):
            if row and row[0].strip():
                yield {"url": row[0]}


def parse(url: str, lastmod: str = "", sitemap: str = "") -> dict | None:
    """Steps 1-3 for one link, or None when it is not an article link."""
    canonical = links.normalize(url)
    if canonical is None or links.from_non_article_sitemap(sitemap):
        return None
    words = links.headline_words(canonical)
    return {
        "url": canonical,
        "label": links.label_for(canonical),
        "text": " ".join(words),
        "n_words": len(words),
        "section": links.section(canonical),
        "year": links.year_of(sitemap, lastmod),
        "lastmod": (lastmod or "").strip()[:10],
    }


def split_of(source: str, year: int | None, train_years: range, val_year: int) -> str:
    """Which table a link belongs to (step 3)."""
    if source == "original":
        return "original"
    if year == val_year:
        return "val"
    if year is not None and year in train_years:
        return "train"
    return "extended"


def parity_check(sample: dict[str, list[str]], preprocess_py: Path) -> tuple[int, int]:
    """The submitted preprocess.py must turn the leaderboard's hidden rows
    ('/' + the words joined by '-') into exactly our `text`. Returns how many
    headlines were checked and how many disagreed."""
    spec = importlib.util.spec_from_file_location("student_preprocess", preprocess_py)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    expected = [text for texts in sample.values() for text in texts]
    with tempfile.NamedTemporaryFile("w", suffix=".csv", newline="", delete=False) as tmp:
        writer = csv.writer(tmp)
        writer.writerow(["url"])
        writer.writerows(["/" + text.replace(" ", "-")] for text in expected)
    try:
        X, _ = module.prepare_data(tmp.name)
    finally:
        os.unlink(tmp.name)
    mismatches = sum(a != b for a, b in zip(expected, X)) + abs(len(X) - len(expected))
    return len(expected), mismatches


def percentile(values: list[int], q: float) -> int:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else 0


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def parse_years(text: str) -> range:
    start, end = (int(x) for x in text.split("-"))
    return range(start, end + 1)


def default_scraped_files() -> list[Path]:
    """The combined scraper's output, else the older per-site scrapes."""
    files = sorted((REPO_ROOT / "scraped").glob("*_links_all.csv"))
    return files or sorted((REPO_ROOT / "scraped").glob("*_links.csv"))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original", type=Path, default=REPO_ROOT / "data/url_train.csv")
    ap.add_argument("--scraped", nargs="*", type=Path, default=None,
                    help="scraper output CSVs (default: scraped/*_links_all.csv, else scraped/*_links.csv)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "processed")
    ap.add_argument("--report", type=Path, default=REPO_ROOT / "data_prep/REPORT.md")
    ap.add_argument("--train-years", default="2023-2025", help="scraped links from these years train")
    ap.add_argument("--val-year", type=int, default=2026, help="scraped links from this year are the validation set")
    ap.add_argument("--parity-sample", type=int, default=100_000,
                    help="headlines per table checked against src/preprocess.py (0 = every headline)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    train_years = parse_years(args.train_years)
    scraped = args.scraped or default_scraped_files()
    for path in [args.original, *scraped]:
        if not path.is_file():
            raise SystemExit(f"Input not found: {path}")
    args.out.mkdir(parents=True, exist_ok=True)

    # Provided links: every row is kept. The flags need the validation
    # headlines, so the file is written after pass 1.
    provided = []
    for raw in iter_link_rows(args.original):
        row = parse(raw["url"], raw.get("lastmod", ""))
        if row is None:
            raise SystemExit(f"Not a Fox News / NBC News link in {args.original}: {raw['url']}")
        provided.append(row)
    provided_urls = {row["url"] for row in provided}
    sections = {label: {row["section"] for row in provided if row["label"] == label} for label in LABELS}

    # Pass 1: look at every scraped link once. Step 6 needs the validation
    # headlines before anything is written; this pass also gathers the
    # per-year format statistics and a sample for the parity check.
    t(f"reading {len(scraped)} scraped file(s)")
    read, rows_read = Counter(), Counter()
    val_texts = set()
    year_stats = defaultdict(Counter)  # (year, label) -> rows / empty / short / words
    sample = defaultdict(list)  # split -> up to `limit` headlines
    limit = args.parity_sample or float("inf")
    rng = random.Random(0)
    not_articles = 0
    for path in scraped:
        for raw in iter_link_rows(path):
            rows_read[path.name] += 1
            row = parse(raw["url"], raw.get("lastmod", ""), raw.get("sitemap", ""))
            if row is None:
                not_articles += 1
                continue
            split = split_of("scraped", row["year"], train_years, args.val_year)
            stats = year_stats[(row["year"] or 0, row["label"])]
            stats["rows"] += 1
            stats["words"] += row["n_words"]
            if row["n_words"] == 0:
                stats["empty"] += 1
            elif row["n_words"] < 2:
                stats["short"] += 1
            if split == "val":
                val_texts.add(row["text"])
            n = read[split]
            read[split] += 1
            # Reservoir sample: every link has the same chance to be checked.
            if len(sample[split]) < limit:
                sample[split].append(row["text"])
            elif rng.randrange(n + 1) < limit:
                sample[split][rng.randrange(limit)] = row["text"]
    t(f"{sum(rows_read.values())} rows read, {not_articles} not article links, "
      f"{len(val_texts)} distinct validation headlines")

    checked, mismatches = parity_check(sample, REPO_ROOT / "src" / "preprocess.py")
    if mismatches:
        raise SystemExit(f"src/preprocess.py disagrees with data_prep/links.py on {mismatches} of {checked} "
                         "headlines. Fix one of them before training: training and test inputs would differ.")
    t(f"parity with src/preprocess.py: {checked} headlines, {mismatches} mismatches")

    # Pass 2: apply steps 4-7 and write.
    dropped, kept = Counter(), Counter()  # (split[, label], reason) -> rows
    lengths = defaultdict(list)  # (split, label) -> headline lengths
    section_counts = defaultdict(Counter)  # (split, label) -> section -> rows
    years = defaultdict(Counter)  # split -> year -> rows
    seen_urls = set(provided_urls)

    def record(split: str, row: dict) -> None:
        kept[split, row["label"]] += 1
        lengths[split, row["label"]].append(row["n_words"])
        section_counts[split, row["label"]][row["section"]] += 1
        if row["year"]:
            years[split][row["year"]] += 1

    with ExitStack() as stack:
        writers = {}
        for split in ("train", "val", "extended"):
            handle = stack.enter_context(open(args.out / FILES[split], "w", newline=""))
            writers[split] = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
            writers[split].writeheader()
        handle = stack.enter_context(open(args.out / FILES["original"], "w", newline=""))
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()

        for row in provided:
            row.update(in_original_section=True, in_val=row["text"] in val_texts,
                       title="", source="original", scrape_file="")
            writer.writerow(row)
            record("original", row)

        for path in scraped:
            for raw in iter_link_rows(path):
                row = parse(raw["url"], raw.get("lastmod", ""), raw.get("sitemap", ""))
                if row is None:
                    continue
                split = split_of("scraped", row["year"], train_years, args.val_year)
                if row["url"] in provided_urls:
                    dropped[split, "copy of a provided link"] += 1
                    continue
                if row["url"] in seen_urls:
                    dropped[split, "scraped twice"] += 1
                    continue
                seen_urls.add(row["url"])
                if split == "extended" and row["n_words"] == 0:
                    dropped[split, "empty headline (old URL format)"] += 1
                    continue
                if split != "val" and row["text"] in val_texts:
                    dropped[split, "headline also in validation set"] += 1
                    continue
                row.update(in_original_section=row["section"] in sections[row["label"]], in_val=False,
                           title=(raw.get("title") or "").strip(), source="scraped", scrape_file=path.name)
                writers[split].writerow(row)
                record(split, row)

    report = write_report(args, train_years, scraped, rows_read, not_articles, provided, read, dropped,
                          kept, lengths, section_counts, years, year_stats, sections, checked, mismatches)
    args.report.write_text(report, encoding="utf-8")
    manifest = {
        "built": datetime.now().isoformat(timespec="seconds"),
        "settings": {"train_years": list(train_years), "val_year": args.val_year},
        "inputs": {"original": str(args.original.name), "scraped": {name: n for name, n in rows_read.items()}},
        "rows_read": sum(rows_read.values()),
        "not_article_links": not_articles,
        "kept": {f"{split}/{label}": n for (split, label), n in sorted(kept.items())},
        "dropped": {f"{split}/{reason}": n for (split, reason), n in sorted(dropped.items())},
        "parity_check": {"headlines": checked, "mismatches": mismatches},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    t(f"wrote {args.out} and {args.report}")
    for split in ("original", "train", "val", "extended"):
        total = sum(n for (s, _), n in kept.items() if s == split)
        t(f"  {split:9s} {total:8d} rows  " + "  ".join(f"{label} {kept[split, label]}" for label in LABELS))


def write_report(args, train_years, scraped, rows_read, not_articles, provided, read, dropped, kept,
                 lengths, section_counts, years, year_stats, sections, checked, mismatches) -> str:
    pc = lambda n, d: f"{n / d:.1%}" if d else "-"
    out = [f"# Data build report", "",
           f"Generated by `data_prep/build.py` on {datetime.now():%Y-%m-%d %H:%M}. Regenerated on every "
           "build; do not edit. What the steps are and why is in `data_prep/README.md`.", "",
           f"Split by year: **{args.val_year}** = validation, "
           f"**{train_years.start}-{train_years.stop - 1}** = training, older = extended.", ""]

    out += ["## Inputs", "",
            table(["file", "rows", "role"],
                  [[args.original.name, len(provided), "provided links (kept whole)"]]
                  + [[name, n, "scraped"] for name, n in sorted(rows_read.items())]),
            "", f"{not_articles} scraped rows are not article links: images, other hosts, or links from "
            "sitemaps that do not list articles (NBC's curation hubs, author and static pages).", ""]

    steps = ["copy of a provided link", "scraped twice", "empty headline (old URL format)",
             "headline also in validation set"]
    out += ["## Scraped links: what each step removed", "",
            table(["table", "article links", "kept"] + steps,
                  [[split, read[split], sum(kept[split, label] for label in LABELS)]
                   + [dropped[split, step] for step in steps] for split in ("train", "val", "extended")]), "",
            "Steps: normalize + label, reduce to the headline, split by year, then the four above "
            "in order. Provided links are never removed; those whose headline also occurs in the "
            f"validation set are flagged `in_val` ({sum(r['in_val'] for r in provided)} of {len(provided)}).", ""]

    out += ["## Output tables", "",
            table(["file", "rows", "FoxNews", "NBC", "years"],
                  [[FILES[split], sum(kept[split, label] for label in LABELS)]
                   + [kept[split, label] for label in LABELS]
                   + ["-".join(map(str, (min(years[split]), max(years[split])))) if years[split] else "-"]
                   for split in ("original", "train", "val", "extended")]), "",
            "`load_split('train')` reads `original.csv` plus `scraped_train.csv` and leaves out the "
            "provided rows flagged `in_val`.", ""]

    out += ["## Headline length in words", "",
            table(["table", "label", "rows", "mean", "p50", "p95", "empty", "<3 words"],
                  [[split, label, len(v), f"{sum(v) / len(v):.1f}", percentile(v, 0.5), percentile(v, 0.95),
                    pc(sum(x == 0 for x in v), len(v)), pc(sum(x < 3 for x in v), len(v))]
                   for (split, label), v in sorted(lengths.items())]), ""]

    out += ["## Sections", "",
            table(["table", "label", "top sections (share of table)", "outside provided sections"],
                  [[split, label,
                    ", ".join(f"{s} {pc(n, sum(c.values()))}" for s, n in c.most_common(6)),
                    pc(sum(n for s, n in c.items() if s not in sections[label]), sum(c.values()))]
                   for (split, label), c in sorted(section_counts.items())]), "",
            "`in_original_section` is False for rows whose section never occurs in the provided data "
            "(e.g. Fox `outkick-sports`). They are kept and flagged; filter on it to score the "
            "validation set without them.", ""]

    def year_cells(year: int) -> list:
        cells = [year if year else "unknown"]
        for label in LABELS:
            s = year_stats[year, label]
            cells += [s["rows"], pc(s["empty"], s["rows"]), pc(s["short"], s["rows"]),
                      f"{s['words'] / max(1, s['rows']):.1f}"]
        return cells

    years_all = sorted({year for year, _ in year_stats})
    out += ["## Link format by year", "",
            table(["year", "Fox rows", "empty", "<2 words", "mean words", "NBC rows", "empty", "<2 words", "mean words"],
                  [year_cells(year) for year in years_all]), "",
            "Counted before any row is removed. Older links often have ID-only URLs whose headline "
            "disappears when words with digits are dropped; that is why they go to the extended set.", ""]

    out += ["## Parity check", "",
            f"{checked} headlines were reduced by `src/preprocess.py`, the file that runs on the "
            f"leaderboard: **{mismatches} mismatches** with the `text` column of these tables.", ""]
    return "\n".join(out)


if __name__ == "__main__":
    main()
