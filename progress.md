# Progress Log

Every agent or teammate who makes changes to this repo appends a one-liner here:
`MM/DD Name HH:MM am/pm — last thing they did`. Newest entry first.

- 12/04 Andrea 11:49 am — merged nelson-scraper into main (no conflicts); verified scrape_links.py + merge_dataset.py (compile-checked, synthetic edge cases, dry run on local 2026 scrape → 32,218 balanced rows)
- 11/05 Nelson (Claude) 4:20 pm — added a combined robots.txt-aware Fox/NBC scraper, scraping/scrape_links.py (per-site scripts kept) (2023–2026: 203k Fox, 129k NBC incl. video + select); merge_dataset.py now normalizes links and filters to url_train sections (no test-format processing) → 207k balanced rows in scraped/url_train_combined.csv
- 10/30 Andrea 3:10 pm — added sitemap scraper (scraping/scrape_nbc_links.py), scraped 13,740 NBC 2026 links to scraped/nbc_links.csv
- 10/30 Andrea 3:00 pm — added bigram features to hashed tokenizer (src/model.py + src/train_baseline.py), retrained (val acc 0.749 @ epoch 9), eval passes
- 10/29 Andrea 3:05 pm — unpacked starter template, verified baseline through eval_project_b.py (4,800 ex, 0.015 ms/ex), created this log
- 10/29 Andrea 2:45 pm — prepared files for submission
