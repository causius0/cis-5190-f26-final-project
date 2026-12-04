"""Collect Fox News / NBC News article links from the sites' public XML sitemaps.

Both sites list their sitemaps in robots.txt. We start from those entries, walk any
sitemap indexes recursively, and keep article URLs whose last-modified / publication
date falls inside [--since, --until]. Every request goes through robots.txt and waits
--delay seconds (plus jitter) after the previous one; raw sitemap responses are cached
under scraped/cache/ so a re-run does not hit the site again.

Fox's article sitemap is paginated newest-first (sitemap.xml?type=articles&page=N), so
we stop once a page is entirely older than --since. NBC has one sitemap per month and
type (sitemap-2024-10-article.xml, -video, -slideshow) plus sitemap-select.xml; months
outside the window are skipped without being fetched.

Usage:
    python scraping/scrape_links.py --site fox --since 2023-01-01   # -> scraped/fox_links.csv
    python scraping/scrape_links.py --site nbc --year 2026          # -> scraped/nbc_links.csv
    python scraping/scrape_links.py --site nbc --list-sitemaps      # just show what would be walked

Output CSV columns: url, lastmod, title, sitemap. Only `url` is needed for training
(the label comes from the website name, as in url_train.csv).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
import xml.etree.ElementTree as ET
from datetime import date, datetime

USER_AGENT = "cis5190-news-scraper/1.0 (UPenn CIS 5190 course project; polite sitemap reader)"

SITES = {
    "fox": {
        "host": "www.foxnews.com",
        # Sitemap types that list articles / live blogs / dated news. The rest
        # (categories, sections, personalities, shows, video players) are not articles.
        "keep_sitemap": re.compile(r"type=(articles|liveblogs|news)\b"),
        "skip_root": None,
    },
    "nbc": {
        "host": "www.nbcnews.com",
        # Monthly article/video/slideshow sitemaps and Select; not authors or static pages.
        "keep_sitemap": re.compile(r"/sitemap/nbcnews/sitemap-(\d{4}-\d{2}-(article|video|slideshow)|select)"),
        # The election-results sitemap is thousands of near-identical result pages.
        "skip_root": re.compile(r"election-results"),
    },
}

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "scraped", "cache")


class PoliteFetcher:
    def __init__(self, host: str, delay: float, use_cache: bool = True) -> None:
        self.delay = delay
        self.use_cache = use_cache
        self._last = 0.0
        self.robots = urllib.robotparser.RobotFileParser(f"https://{host}/robots.txt")
        self.robots_text = self._get(f"https://{host}/robots.txt", cache=False).decode("utf-8", "replace")
        self.robots.parse(self.robots_text.splitlines())

    def sitemaps_from_robots(self) -> list[str]:
        return [
            line.split(":", 1)[1].strip()
            for line in self.robots_text.splitlines()
            if line.lower().startswith("sitemap:")
        ]

    def fetch(self, url: str) -> bytes | None:
        if not self.robots.can_fetch(USER_AGENT, url):
            print(f"  robots.txt disallows {url}, skipping", file=sys.stderr)
            return None
        return self._get(url, cache=self.use_cache)

    def _get(self, url: str, cache: bool) -> bytes:
        path = os.path.join(CACHE_DIR, hashlib.sha1(url.encode()).hexdigest() + ".xml")
        if cache and os.path.exists(path):
            with open(path, "rb") as f:
                return f.read()
        for attempt in range(5):
            wait = self.delay + random.uniform(0, self.delay / 2) - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    body = resp.read()
                    if resp.headers.get("Content-Encoding") == "gzip" or body[:2] == b"\x1f\x8b":
                        body = gzip.decompress(body)
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                    backoff = 30 * (attempt + 1)
                    print(f"  HTTP {e.code} on {url}, backing off {backoff}s", file=sys.stderr)
                    time.sleep(backoff)
                    continue
                raise
            except urllib.error.URLError:
                if attempt < 4:
                    time.sleep(10 * (attempt + 1))
                    continue
                raise
        if cache:
            os.makedirs(CACHE_DIR, exist_ok=True)
            with open(path, "wb") as f:
                f.write(body)
        return body


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_date(text: str | None) -> date | None:
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.strip().replace("Z", "+00:00")).date()
    except ValueError:
        m = re.match(r"(\d{4})-(\d{2})-(\d{2})", text.strip())
        return date(int(m[1]), int(m[2]), int(m[3])) if m else None


def parse_sitemap(body: bytes) -> tuple[str, list[dict]]:
    """Return ("index" | "urlset", entries); entries carry loc, date, title."""
    root = ET.fromstring(body)
    kind = "index" if _local(root.tag) == "sitemapindex" else "urlset"
    entries = []
    for node in root:
        entry = {"loc": None, "date": None, "title": ""}
        for child in node.iter():
            name = _local(child.tag)
            if name == "loc" and entry["loc"] is None:
                entry["loc"] = (child.text or "").strip()
            elif name in ("lastmod", "publication_date") and child.text:
                entry["date"] = entry["date"] or _parse_date(child.text)
            elif name == "title" and child.text:
                entry["title"] = child.text.strip()
        if entry["loc"]:
            entries.append(entry)
    return kind, entries


def _dates_in_url(url: str) -> tuple[date, date] | None:
    """Date range implied by a sitemap URL like .../sitemap-2024-10 or ...?yyyy=2024&mm=10."""
    m = re.search(r"(20\d\d)[-_/](0[1-9]|1[0-2])(?!\d)", url)
    if m:
        y, mo = int(m[1]), int(m[2])
        end = date(y + (mo == 12), mo % 12 + 1, 1)
        return date(y, mo, 1), date.fromordinal(end.toordinal() - 1)
    m = re.search(r"(?<!\d)(20\d\d)(?!\d)", url)
    if m:
        return date(int(m[1]), 1, 1), date(int(m[1]), 12, 31)
    return None


def _page_key(url: str) -> tuple[str, int]:
    """Group paginated children (…&page=N) so we can stop once pages get too old."""
    m = re.search(r"([?&])page=(\d+)", url)
    if not m:
        return url, 0
    return url[: m.start()] + url[m.end():], int(m[2])


def walk(fetcher: PoliteFetcher, roots: list[str], keep_sitemap: re.Pattern, since: date, until: date,
         host: str, list_only: bool = False):
    """Yield (url, date, title, sitemap) for article links in the date window."""
    seen_maps: set[str] = set()
    queue = list(roots)
    while queue:
        sm = queue.pop(0)
        if sm in seen_maps:
            continue
        seen_maps.add(sm)
        body = fetcher.fetch(sm)
        if body is None:
            continue
        try:
            kind, entries = parse_sitemap(body)
        except ET.ParseError as e:
            print(f"  could not parse {sm}: {e}", file=sys.stderr)
            continue
        print(f"{kind:7s} {len(entries):6d} entries  {sm}", file=sys.stderr)

        if kind == "index":
            children = []
            for e in entries:
                loc = e["loc"]
                if not keep_sitemap.search(loc):
                    continue
                if e["date"] and e["date"] < since:
                    continue  # nothing in this child changed since our window started
                span = _dates_in_url(loc)
                if span and (span[1] < since or span[0] > until):
                    continue
                children.append(loc)
            # Paginated families are newest-first: walk each family in page order and
            # stop once a page is entirely older than --since.
            children.sort(key=_page_key)
            if list_only:
                for c in children:
                    print(f"  would walk {c}", file=sys.stderr)
                continue
            queue = _with_page_cutoff(children, fetcher, keep_sitemap, since, until, host, seen_maps) + queue
            continue

        if list_only:
            continue
        for e in entries:
            parsed = urllib.parse.urlparse(e["loc"])
            if parsed.netloc != host:
                continue
            if e["date"] and not (since <= e["date"] <= until):
                continue
            yield e["loc"], e["date"].isoformat() if e["date"] else "", e["title"], sm


def _with_page_cutoff(children, fetcher, keep_sitemap, since, until, host, seen_maps):
    """Expand paginated families lazily: fetch page N, and only queue page N+1 if page N
    still had entries inside the window. Non-paginated children are returned as-is."""
    out, families = [], {}
    for c in children:
        base, page = _page_key(c)
        if page:
            families.setdefault(base, []).append(c)
        else:
            out.append(c)
    for base, pages in families.items():
        for c in pages:
            body = fetcher.fetch(c)
            if body is None:
                continue
            _, entries = parse_sitemap(body)
            dates = [e["date"] for e in entries if e["date"]]
            if dates and max(dates) < since:
                print(f"  {c} is older than {since}; stopping this family", file=sys.stderr)
                break
            out.append(c)  # cached, so walk() re-reads it for free
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", choices=SITES, required=True)
    ap.add_argument("--since", type=date.fromisoformat, default=date(2023, 1, 1))
    ap.add_argument("--until", type=date.fromisoformat, default=date.today())
    ap.add_argument("--year", type=int, default=None, help="shorthand for --since YEAR-01-01 --until YEAR-12-31")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between requests (default 2)")
    ap.add_argument("--max-urls", type=int, default=0, help="stop after this many links (0 = no limit)")
    ap.add_argument("--output", "--out", default=None, help="output CSV (default scraped/<site>_links.csv)")
    ap.add_argument("--list-sitemaps", action="store_true", help="only print which sitemaps would be walked")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    if args.year:
        args.since, args.until = date(args.year, 1, 1), date(args.year, 12, 31)

    cfg = SITES[args.site]
    out = args.output or os.path.join("scraped", f"{args.site}_links.csv")
    fetcher = PoliteFetcher(cfg["host"], args.delay, use_cache=not args.no_cache)
    roots = [r for r in fetcher.sitemaps_from_robots() if not (cfg["skip_root"] and cfg["skip_root"].search(r))]
    print(f"sitemaps in robots.txt: {roots}", file=sys.stderr)

    rows, seen = 0, set()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["url", "lastmod", "title", "sitemap"])
        for url, d, title, sm in walk(fetcher, roots, cfg["keep_sitemap"], args.since, args.until,
                                      cfg["host"], list_only=args.list_sitemaps):
            url = url.split("#")[0].split("?")[0]
            if url in seen:
                continue
            seen.add(url)
            w.writerow([url, d, title, sm])
            rows += 1
            if args.max_urls and rows >= args.max_urls:
                break
    print(f"wrote {rows} links to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
