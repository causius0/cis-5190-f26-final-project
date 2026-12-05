"""Upload the dataset to the Hugging Face Hub (the project's dataset deliverable).

The report has to link the dataset we trained on as a Hugging Face Dataset
(spec 4.3.2). This uploads the provided links, the scraped link files and the
processed tables, and writes the dataset card from data_prep/README.md and
REPORT.md.

    huggingface-cli login                                      # once
    python3 data_prep/build.py                                 # processed/ must be current
    python3 data_prep/publish_hf.py                            # dry run: list what would be uploaded
    python3 data_prep/publish_hf.py --repo causius0/<dataset-name>
    python3 data_prep/publish_hf.py --repo causius0/<dataset-name> --public

A new dataset is private unless --public is given. Nothing is uploaded
without --repo.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = REPO_ROOT / "processed"
# Local file -> path in the dataset repository. Train/validation/extended are
# the tables every model uses; original.csv is the provided links on their own.
UPLOADS = [
    (REPO_ROOT / "data/url_train.csv", "url_train.csv"),
    (PROCESSED / "original.csv", "original.csv"),
    (PROCESSED / "scraped_train.csv", "train.csv"),
    (PROCESSED / "scraped_val.csv", "validation.csv"),
    (PROCESSED / "scraped_extended.csv", "extended.csv"),
    (REPO_ROOT / "data_prep/REPORT.md", "build_report.md"),
]
SPLITS = [("original", "original.csv"), ("train", "train.csv"),
          ("validation", "validation.csv"), ("extended", "extended.csv")]


def plan() -> list[tuple[Path, str]]:
    """The fixed files plus every scraped file the last build read."""
    manifest = json.loads((PROCESSED / "manifest.json").read_text(encoding="utf-8"))
    return UPLOADS + [(REPO_ROOT / "scraped" / name, f"scraped/{name}")
                      for name in sorted(manifest["inputs"]["scraped"])]


def rows(split: str) -> str:
    """Links kept in a table by the last build (data_prep/REPORT.md has the details)."""
    kept = json.loads((PROCESSED / "manifest.json").read_text(encoding="utf-8"))["kept"]
    return f"{sum(count for key, count in kept.items() if key.startswith(split + '/')):,}"


def card(repo_id: str) -> str:
    """Dataset card: Hub metadata, then the processing write-up and the counts."""
    readme = (REPO_ROOT / "data_prep/README.md").read_text(encoding="utf-8").split("\n", 1)[1].lstrip()
    report = (REPO_ROOT / "data_prep/REPORT.md").read_text(encoding="utf-8")
    report = report[report.index("## Inputs"):]  # drop the generated title block
    data_files = "\n".join(f"  - split: {split}\n    path: {name}" for split, name in SPLITS)
    return f"""---
license: cc-by-4.0
language:
- en
task_categories:
- text-classification
pretty_name: Fox News and NBC News article links, reduced to headline slugs
tags:
- news
- source-classification
- headlines
configs:
- config_name: default
  data_files:
{data_files}
---

# {repo_id}

Article links from Fox News and NBC News with the outlet as the label, for
classifying a news headline by its source. It is the dataset of team 423273
for CIS 5190 (Fall 2026) Final Project, track B (News Source Classification).

## What is in it

| File | Rows | What it holds |
|---|---|---|
| `url_train.csv` | 4,800 | the links provided by the course |
| `original.csv` | {rows("original")} | the provided links with the derived columns |
| `train.csv` | {rows("train")} | scraped links published 2023-2025 |
| `validation.csv` | {rows("val")} | scraped links published 2026 |
| `extended.csv` | {rows("extended")} | scraped links published before 2023 (older URL formats) |
| `scraped/` | | the raw scraper output: link, sitemap last-modified date, title |
| `build_report.md` | | row counts of every processing step |

## How it was collected

The provided links come with the project. Every other link was read from the
two sites' public XML sitemaps, which list each article link with its
last-modified date: Fox's paginated article, live-blog and news sitemaps and
NBC's monthly article, video and slideshow sitemaps plus its "select" sitemap.
No article pages were downloaded. Every request was checked against
`robots.txt`, spaced at least 2 seconds apart and cached. The NBC `title`
column is the article title as given in NBC's sitemap.

## How it was processed

{readme}

## Counts of the latest build

{report}
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", help="dataset repository on the Hub, e.g. causius0/cis5190-fox-nbc-headlines")
    ap.add_argument("--public", action="store_true", help="make the dataset public (new datasets are private)")
    args = ap.parse_args()

    uploads = plan()
    missing = [str(path) for path, _ in uploads if not path.is_file()]
    if missing:
        raise SystemExit("Missing files; run  python3 data_prep/build.py  first:\n  " + "\n  ".join(missing))
    total = sum(path.stat().st_size for path, _ in uploads)
    for path, target in uploads:
        print(f"  {path.stat().st_size / 1e6:9.1f} MB  {path.relative_to(REPO_ROOT)}  ->  {target}")
    print(f"  {total / 1e6:9.1f} MB total, plus README.md (the dataset card)")
    if not args.repo:
        print("\nDry run. Add --repo <user>/<dataset-name> to upload; --public to make it public.")
        return

    from huggingface_hub import HfApi, whoami

    user = whoami()["name"]
    if not args.repo.startswith(f"{user}/"):
        raise SystemExit(f"You are logged in as {user!r}; --repo must start with {user}/")
    api = HfApi()
    api.create_repo(repo_id=args.repo, repo_type="dataset", private=not args.public, exist_ok=True)
    for path, target in uploads:
        print(f"uploading {target} ...", flush=True)
        api.upload_file(path_or_fileobj=str(path), path_in_repo=target, repo_id=args.repo,
                        repo_type="dataset", commit_message=f"Upload {target}")
    api.upload_file(path_or_fileobj=card(args.repo).encode("utf-8"), path_in_repo="README.md",
                    repo_id=args.repo, repo_type="dataset", commit_message="Dataset card")
    print(f"\nDone: https://huggingface.co/datasets/{args.repo}"
          + ("" if args.public else "  (private; share the link in the report once it is public or the staff can access it)"))


if __name__ == "__main__":
    main()
