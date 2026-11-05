"""Scrape Fox News article URLs for a given year from Fox's public sitemaps.

Fox's article sitemap is paginated newest-first:
https://www.foxnews.com/sitemap.xml?type=articles&page=N
Each entry carries a lastmod date, so we walk pages from page 1 (newest)
until every entry on a page is older than the target year, then stop.
Polite: sequential pages with a pause between requests.

Output: CSV with `url` (full link, same format as url_train.csv) and
`lastmod`. Written to scraped/ (gitignored).
"""
from __future__ import annotations

import argparse
import csv
import os
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

SITEMAP_TMPL = "https://www.foxnews.com/sitemap.xml?type=articles&page={page}"
NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
USER_AGENT = "cis5190-academic-project/1.0 (URL-collection for course dataset; low rate)"
PAUSE_SECONDS = 1.5
MAX_PAGES = 400


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def urls_from_page(page: int) -> list[tuple[str, str]]:
    """Extract (article_url, lastmod) from one sitemap page."""
    root = ET.fromstring(fetch(SITEMAP_TMPL.format(page=page)))
    out = []
    for url_el in root.findall("sm:url", NS):
        loc = url_el.findtext("sm:loc", "", NS).strip()
        lastmod = url_el.findtext("sm:lastmod", "", NS).strip()
        if loc.startswith("https://www.foxnews.com/") and "/video/" not in loc:
            out.append((loc, lastmod))
    return out


def parse_lastmod(lastmod: str) -> datetime | None:
    try:
        return datetime.fromisoformat(lastmod)
    except ValueError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--output", default="scraped/fox_links.csv")
    args = parser.parse_args()

    cutoff = datetime(args.year, 1, 1).astimezone()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    rows, seen = [], set()
    page = 1
    while page <= MAX_PAGES:
        entries = urls_from_page(page)
        if not entries:
            print(f"page {page}: empty, stopping")
            break
        fresh, in_year = [], 0
        for u, lm in entries:
            if u in seen:
                continue
            seen.add(u)
            fresh.append((u, lm))
            dt = parse_lastmod(lm)
            if dt and dt >= cutoff:
                in_year += 1
        rows.extend(fresh)
        print(f"page {page}: {len(fresh)} new links ({in_year} from {args.year}+)")
        # Stop when this page holds no entries from the target year at all:
        # pages are newest-first, so everything after is older too.
        if in_year == 0 and page > 1:
            break
        if in_year == 0 and page == 1:
            raise SystemExit("Page 1 has no articles from the target year — check the year.")
        page += 1
        time.sleep(PAUSE_SECONDS)

    rows = [(u, lm) for u, lm in rows if (dt := parse_lastmod(lm)) and dt >= cutoff]
    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["url", "lastmod"])
        writer.writerows(rows)
    print(f"Saved {len(rows)} links to {args.output}")


if __name__ == "__main__":
    main()
