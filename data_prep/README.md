# Shared dataset

`data_prep/build.py` turns the provided links and everything we scraped into
the tables every model trains on, so the logistic regression, the neural
networks and the NLP models are compared on the same rows. The row counts of
the latest build are in [REPORT.md](REPORT.md), which is rewritten on every
build; this file explains the steps and why we take them.

## Tables

| File | What it holds | Used for |
|---|---|---|
| `data/url_train.csv` | the 4,800 provided links, never modified | input |
| `processed/original.csv` | the provided links plus the derived columns; no row is ever removed | training |
| `processed/scraped_train.csv` | scraped links published 2023-2025 | training |
| `processed/scraped_val.csv` | scraped links published 2026 | validation |
| `processed/scraped_extended.csv` | scraped links published before 2023 | optional, kept apart |

Provided and scraped links never share a file. `load_split("train")` reads the
two training tables and tags every row with `source`, so each row can be
traced back to where it came from.

```python
from data_prep import load_split, texts_and_labels
X_train, y_train = texts_and_labels(load_split("train"))  # 0 = FoxNews, 1 = NBC
X_val, y_val = texts_and_labels(load_split("val"))
```

`processed/` is gitignored. Rebuild it with `python3 data_prep/build.py`.

## Why it is split by year

- **2026 is the validation set.** It is a different year from everything we
  train on, so a validation score shows how a model does on headlines it
  cannot have seen. The split is by publication year, which makes new 2026
  scrapes land in the validation table automatically: add the file and
  rebuild.
  ```bash
  python3 data_prep/build.py            # picks up scraped/*_links_all.csv
  python3 data_prep/build.py --scraped scraped/fox_links_all.csv scraped/nbc_links_all.csv scraped/more_2026.csv
  ```
- **Provided links and 2023-2025 links train together.** Most of
  `url_train.csv` is from 2024-2025, so the 2023-2025 scrape is the same era
  as the provided data.
- **Before 2023 is the extended set.** The sites changed their URL formats
  over the years: older links often have short or ID-only slugs, and before
  about 2013 the headline disappears entirely once words with digits are
  dropped (REPORT.md, "Link format by year"). Old links are therefore kept in
  their own table. Whether they help is measured, not assumed:
  `analysis/extended_set_check.py` scores the same model with and without
  them. Measured on 2026-12-04 (TF-IDF + logistic regression, scored on
  72,422 scraped 2026 links): training on the planned rows gives **0.847**;
  swapping them for as many pre-2023 rows gives 0.536; adding pre-2023 rows on
  top lowers the score to 0.761 (as many as the planned rows) and 0.745
  (more). Old links do not help on 2026 headlines, so the extended set stays
  out of training.
- **What the final model trains on is a team decision, and the default is the
  training table only.** In the same run, adding 90% of the 2026 links to the
  training rows raises the score on the other 10%, links the model never saw,
  from 0.847 to **0.878**. That is a real gain, but 2026 is the validation
  set, and the leaderboard's hidden links may come from 2026 as well, since
  the course drew from the same sitemaps. Training on them would risk
  contaminating the hidden set (see "Contamination" below).

## Contamination

Two different things can leak into a score.

- **Our validation set.** The build prevents this. 2026 links are never in the
  training tables, and training headlines that also occur in 2026 are removed
  (1,328 rows, plus 354 in the extended table). Do not train on
  `scraped_val.csv`.
- **The leaderboard's hidden links.** The course drew its links from the same
  public sitemaps we scrape: 4,350 of the 4,800 provided links are inside our
  scrape. A hidden link can therefore also be in our training data. We cannot
  see the hidden links, so we cannot remove them. What we can do is not go
  looking for them: train on the training table only, choose models on the
  validation set rather than on leaderboard scores, and say all of this in the
  report. Several leaderboard entries score far above what unseen headlines
  allow with a linear model, which suggests their training data contained the
  hidden links. We do not do that deliberately, and we report our validation
  score next to the leaderboard score.

One of our own checkpoints shows how large the effect is. `src/model.pt` of
2026-11-05 was trained on a 32k file of 2026 links, before the tables existed.
On validation links that were in that file it scores 0.950; on validation
links it never saw, 0.798. Its 0.858 on the whole table is therefore not a
valid score, it is left out of `results/models.jsonl`, and it is not
submitted. Models are trained from `load_split("train")` only.

## Processing steps and why

| # | Step | Why |
|---|---|---|
| 1 | **Normalize and label.** `https://www.<host>/<path>` with no query string or trailing slash; the label comes from the website name. | Deduplicates links that differ only in tracking parameters. Only `www.foxnews.com` and `www.nbcnews.com` count: sitemaps also list images, and the looser rule `"nbc" in host` would label cnbc.com as NBC. Links from sitemaps that do not list articles are dropped too (NBC's curation hubs such as `/globalcitizen`, author and static pages), because `robots.txt` names those files. |
| 2 | **Reduce each link to its headline**, exactly as the leaderboard does: last path segment, no file extension, percent-decoded, split on `-` and `_`, every word containing a digit removed. | The test set contains only this (`/some-headline`), so training inputs have to match it (spec 2.3.2). The build runs `src/preprocess.py`, the file that runs on the leaderboard, on every headline and stops if it produces a different `text`. That check caught two bugs in the earlier `src/preprocess.py`: it cut a headline at its last period (`u.s. and china strike ...` became `u.s`), and it used the website name as the text when a link had no headline left, which never happens at test time. |
| 3 | **Date the link and split by year.** NBC: the month in the sitemap file name. Otherwise: the sitemap's last-modified date. | Gives the train / validation / extended tables above. |
| 4 | **Drop scraped links that are copies of provided links, and links scraped twice.** | The provided row wins, so nothing is counted twice. |
| 5 | **Drop empty headlines from the extended table only.** | There they are an artifact of old ID-only URL formats that no longer exist. In the training and validation tables they are rare (under 0.5%) and part of the real distribution, so they stay. |
| 6 | **Drop training and extended headlines that also occur in the validation set.** | Some headlines recur every year or under several article IDs. Without this step a model could be scored on a headline it memorized. Provided links are never removed; the few that overlap get `in_val = True`, and `load_split` leaves them out of the training rows. |
| 7 | **Flag `in_original_section`.** True when the section also occurs in the provided data. | Sections such as Fox `outkick-sports` are absent from `url_train.csv`. We do not know whether the hidden test set has them, so the rows are kept and flagged, and the validation score can be computed with or without them. |

What we deliberately do not do here:

- **No lowercasing, stemming or stopword removal.** Each model's vectorizer
  does what suits it, and for the neural models the "style" words and the
  headline length are much of the signal (Fox headlines average 10.7 words,
  NBC 7.6).
- **No class balancing by deleting rows.** Scraped data has more Fox than NBC
  links. Deleting Fox rows throws examples away, so balance is left to class
  weights in each model.

## Columns

All four tables in `processed/` have the same columns.

| Column | Meaning |
|---|---|
| `url` | normalized link |
| `label` | `FoxNews` or `NBC` |
| `text` | the headline exactly as the leaderboard shows it; what every model sees |
| `n_words` | number of words in `text` |
| `section` | first path segment of the link (`politics`, `select`, ...); not available on the test set |
| `in_original_section` | the section also occurs in the provided data (step 7) |
| `in_val` | the same headline occurs in the validation set (provided links only) |
| `year`, `lastmod` | publication-year proxy (step 3) and the sitemap's last-modified date |
| `title` | article title from the NBC sitemap, when present |
| `source` | `original` or `scraped` |
| `scrape_file` | the scraped file the row came from |

## Caveats

- The year of a Fox link is its last-modified date. For recent links that is
  close to publication; for old ones it can be a later bulk update, which is
  one more reason to keep them in the extended table.
- NBC's `select` links come from one sitemap without a month, so they are
  dated by last-modified date too.
- Only exact headline matches count as leakage. The same story with a
  reworded slug is not detected.
- The scraped NBC links under-represent `select` and `slideshow` pages
  compared with the provided links, because those sitemaps are small
  (see the top-level README, "Known gaps").
