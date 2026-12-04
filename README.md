# cis-5190-f26-final-project

Final project for CIS 5190 (Fall 2026) — Project B, News Source Classification (Fox vs. NBC).

## Collecting more training links

`data/url_train.csv` has 4,800 labeled links. We add more by reading each site's public
XML sitemaps (the doc requires scraping extra links, §4.3). Scraped data goes in `scraped/`,
which is git-ignored; rerun the commands below to rebuild it.

```bash
python3 scraping/scrape_links.py --site fox --since 2023-01-01   # -> scraped/fox_links.csv
python3 scraping/scrape_links.py --site nbc --since 2023-01-01   # -> scraped/nbc_links.csv
python3 scraping/merge_dataset.py
# -> scraped/url_train_combined.csv  (url, label, origin)
```

`--year 2026` is shorthand for one calendar year. `--list-sitemaps` previews which sitemaps
would be fetched without writing any links. Add more link files with `merge_dataset.py --extra …`;
`--no-balance` keeps every link.

### Method (for the report)

1. **Source.** Each site lists its sitemaps in `robots.txt`
   (`foxnews.com/sitemap.xml`, `nbcnews.com/sitemap/nbcnews/sitemap-index`, …). The
   scraper starts there and walks sitemap indexes recursively. It never downloads
   article pages: one sitemap request yields up to 5,000 links. For Fox it keeps the
   `articles`, `liveblogs` and `news` sitemaps; for NBC the monthly `article`, `video` and
   `slideshow` sitemaps plus `select` (not authors, static pages or election results).
2. **Politeness.** Every URL is checked against `robots.txt`. Requests are spaced 2 s
   apart (plus up to 1 s of random jitter), and 429/5xx responses back off for 30 s or longer. Responses are cached
   in `scraped/cache/`, so reruns don't hit the site. The user agent identifies the project.
   Collecting all Fox links from 2023 onward took ~45 requests (~2 min).
3. **Date window.** Links are kept only if their `lastmod`/publication date is within
   `--since`..`--until`. Most of `url_train.csv` is from 2024–2025, so we use 2023 onward.
   Fox's article sitemaps are paginated newest-first, so the scraper stops once a page
   is entirely older than `--since`.
4. **Merging** (`merge_dataset.py`). Normalize to `https://www.<host>/<path>` (no query
   string or trailing slash) and label from the host. Drop links from sections not in
   `url_train.csv` (e.g. NBC's top-level `/video/`, Fox `outkick-sports`, `deals`) and
   duplicate links; `url_train.csv` rows take priority. Finally the larger class is
   downsampled (fixed seed) so both labels have the same total. The output is still full
   links: turning them into the test format (§2.3.2) happens in preprocessing.

### Snapshot (2026-10-28 scrape)

| Source | Raw links (2023+) | After cleaning | In `url_train_combined.csv` |
|---|---|---|---|
| Fox sitemaps | 203,168 | 193,302 | 101,408 |
| NBC sitemaps | 129,265 | 101,352 | 101,352 |
| `url_train.csv` | 4,800 | 4,800 | 4,800 (2,372 Fox / 2,428 NBC) |

Total: 207,560 rows, 103,780 per class. Across both sites, merging dropped 33,729 links from
sections not in `url_train.csv` (mostly NBC `/video/` and `/author/` pages and Fox `outkick-*`)
and 4,049 duplicate links. Balancing then removed 91,894 Fox links.

After `src/preprocess.py` reduces these links to headline text, 5,530 rows repeat another
row's text (e.g. the same story under a new article ID) and 470 have fewer than 3 words, so
preprocessing should deduplicate after converting.

Known gaps vs. `url_train.csv`: NBC `select` is 18% of url_train's NBC rows but 2.6% of scraped NBC
(its sitemap has 4,649 links, ~3.3k of them from 2023 on), NBC `slideshow` (8%) is nearly absent from the sitemaps,
and Fox `live-news` is 5.1% → 0.3%. Mean headline length in `url_train.csv`: Fox 10.7 words,
NBC 7.6.

Sanity check on an earlier build that also deduplicated by headline (unigram+bigram Naive
Bayes, tested on a held-out 20% of `url_train.csv`): 0.768 trained on the other 80% of
url_train, 0.801 on scraped links only, 0.808 on both.
