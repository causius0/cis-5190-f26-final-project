"""Scrape NBC News article URLs for a given year from NBC's public sitemaps.

Sitemaps are declared in https://www.nbcnews.com/robots.txt and list every
article with its last-modified date. This is the same data search engines
crawl; we request ~1 file per month of the target year with a pause between
requests, which is a very light crawl.

Output: CSV with `url` (full link, same format as url_train.csv) and
`lastmod` (sitemap last-modified timestamp). Written to scraped/ (gitignored).
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import time
import urllib.request
import xml.etree.ElementTree as ET

SITEMAP_INDEX = "https://www.nbcnews.com/sitemap/nbcnews/sitemap-index"
NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
USER_AGENT = "cis5190-academic-project/1.0 (URL-collection for course dataset; low rate)"
PAUSE_SECONDS = 1.5


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def year_sitemaps(year: int) -> list[str]:
    """Return the sitemap URLs for the given year's monthly article sitemaps."""
    index = fetch(SITEMAP_INDEX).decode("utf-8", errors="replace")
    pattern = re.compile(rf"sitemap-{year}-\d{{2}}-article\.xml")
    seen = []
    for loc in re.findall(r"<loc>([^<]+)</loc>", index):
        if pattern.search(loc) and loc not in seen:
            seen.append(loc)
    return seen


def urls_from_sitemap(sitemap_url: str) -> list[tuple[str, str]]:
    """Extract (article_url, lastmod) from one sitemap file."""
    root = ET.fromstring(fetch(sitemap_url))
    out = []
    for url_el in root.findall("sm:url", NS):
        loc = url_el.findtext("sm:loc", "", NS).strip()
        lastmod = url_el.findtext("sm:lastmod", "", NS).strip()
        if loc.startswith("https://www.nbcnews.com/"):
            out.append((loc, lastmod))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--output", default="scraped/nbc_links.csv")
    args = parser.parse_args()

    sitemaps = year_sitemaps(args.year)
    print(f"Found {len(sitemaps)} sitemaps for {args.year}")
    if not sitemaps:
        raise SystemExit("No sitemaps found — check the index URL.")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    rows, seen = [], set()
    for i, sm in enumerate(sitemaps, 1):
        entries = urls_from_sitemap(sm)
        fresh = [(u, lm) for u, lm in entries if u not in seen]
        for u, lm in fresh:
            seen.add(u)
        rows.extend(fresh)
        print(f"[{i}/{len(sitemaps)}] {sm.rsplit('/', 1)[-1]}: {len(fresh)} new links")
        time.sleep(PAUSE_SECONDS)

    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["url", "lastmod"])
        writer.writerows(rows)
    print(f"Saved {len(rows)} links to {args.output}")


if __name__ == "__main__":
    main()
