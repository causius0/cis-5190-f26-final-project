"""Turning article links into the same inputs the leaderboard sees.

Pure functions shared by the build script, the loaders and the experiments.

The headline reduction mirrors ``eval_project_b._hide_answers`` line for line,
because training inputs have to match test inputs (spec 2.3.2): the backend
keeps the last path segment of each link, drops its file extension,
percent-decodes it, splits it on - and _, and removes every word that contains
a digit (article IDs such as rcna118714, dates, counts).
"""
from __future__ import annotations

import re
from urllib.parse import unquote, urlparse

# Strict host match. The looser rule '"nbc" in host' also labels cnbc.com and
# nbcsports.com as NBC.
HOST_LABELS = {"www.foxnews.com": "FoxNews", "www.nbcnews.com": "NBC"}
LABEL_TO_ID = {"FoxNews": 0, "NBC": 1}  # same order as train_baseline.py's sorted labels

_EXTENSION = re.compile(r"\.(html?|shtml|php)$", re.IGNORECASE)
_SEPARATORS = re.compile(r"[-_]+")
_NBC_SITEMAP_MONTH = re.compile(r"sitemap-(\d{4})-(\d{2})-")
_NON_ARTICLE_SITEMAP = re.compile(r"sitemap-(curations|authors|static)\b")


def normalize(url: str) -> str | None:
    """Canonical form of a link, or None when it is not a Fox News or NBC News
    article link: https://www.<host>/<path> with no query string, fragment or
    trailing slash. Sitemap files also list images on CDN hosts; those fail
    the host check."""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if not host.startswith("www."):
        host = "www." + host
    if host not in HOST_LABELS or not parsed.path.strip("/"):
        return None
    return f"https://{host}{parsed.path.rstrip('/')}"


def label_for(url: str) -> str:
    """'FoxNews' or 'NBC', read off the website name as url_train.csv does."""
    return HOST_LABELS[urlparse(url).netloc.lower()]


def headline_words(url: str) -> list[str]:
    """The words the leaderboard keeps from a link (see module docstring)."""
    segments = [s for s in urlparse(url).path.split("/") if s]
    last = unquote(segments[-1]) if segments else ""
    last = _EXTENSION.sub("", last)
    return [w for w in _SEPARATORS.split(last) if w and not any(c.isdigit() for c in w)]


def headline(url: str) -> str:
    """headline_words joined with single spaces: the text every model sees."""
    return " ".join(headline_words(url))


def from_non_article_sitemap(sitemap: str | None) -> bool:
    """True for links listed in a sitemap that is not about articles: NBC's
    'curations' (section hubs such as /globalcitizen), author pages and static
    pages. robots.txt names these files, so the scraper reads them too."""
    return bool(_NON_ARTICLE_SITEMAP.search(sitemap or ""))


def section(url: str) -> str:
    """Top-level site section (politics, select, now, ...). The test set never
    shows it, but it tells us what kind of page a link is."""
    return urlparse(url).path.strip("/").split("/")[0]


def year_of(sitemap: str | None, lastmod: str | None) -> int | None:
    """Best available proxy for the year a link was published.

    For NBC the monthly sitemap file a link was listed in is the publication
    month. Everything else (Fox, NBC 'select') falls back to the sitemap's
    last-modified date, which is close to publication for recent links but can
    be a later bulk update for old ones.
    """
    month = _NBC_SITEMAP_MONTH.search(sitemap or "")
    if month:
        return int(month[1])
    year = re.match(r"(\d{4})", (lastmod or "").strip())
    return int(year[1]) if year else None
