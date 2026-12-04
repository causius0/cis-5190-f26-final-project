# Progress Log

Every agent or teammate who makes changes to this repo appends a one-liner here:
`MM/DD Name HH:MM am/pm — last thing they did`. Newest entry first.

- 12/04 Andrea 3:24 pm — BERT-base fine-tuned on the training table: 0.9172 on 72,422 unseen 2026 links through the official evaluator (course baseline 0.7234), 3.6 ms per link against the 52 ms the leaderboard allows; the float16 export scores the same (0.9172, 2 links differ) at half the upload size (218 MB vs 436 MB); results in results/finetune.jsonl + results/models.jsonl, analysis/line_charts.png
- 12/04 Andrea 2:16 PM — added nlp/: BERT-family encoder + WordPiece tokenizer in plain PyTorch (tokenizer exact and encoder within 6e-5 of Hugging Face on all 337k headlines), finetune.py (train table only, chosen on 2026 validation), export.py (model.py/preprocess.py/model.pt, passes eval_project_b.py), analysis/record_result.py + line_charts.py; course baseline 0.723 on 2026 validation; found src/model.pt of 11/05 was trained on 2026 links (0.950 on seen, 0.798 on unseen) and excluded it
- 12/04 Andrea 1:53 pm — contamination policy: the submitted model trains on the training table only, never on 2026 links; models are chosen on the validation set, not on leaderboard scores (data_prep/README.md "Contamination", AGENTS.md)
- 12/04 Andrea 12:58 pm — added data_prep/ (shared dataset: provided links kept apart from scraped, 2026 = validation set, pre-2023 = separate extended set; parity check with src/preprocess.py on all 2.0M headlines, 0 mismatches; fixed preprocess.py cutting "u.s." headlines), full 2014+ scrape (1.56M Fox, 458k NBC links), analysis/extended_set_check.py (pre-2023 links hurt: 0.847 → 0.761; +2026 links help: 0.878)
- 12/04 Andrea 11:49 am — merged nelson-scraper into main (no conflicts); verified scrape_links.py + merge_dataset.py (compile-checked, synthetic edge cases, dry run on local 2026 scrape → 32,218 balanced rows)
- 11/05 Nelson (Claude) 4:20 pm — added a combined robots.txt-aware Fox/NBC scraper, scraping/scrape_links.py (per-site scripts kept) (2023–2026: 203k Fox, 129k NBC incl. video + select); merge_dataset.py now normalizes links and filters to url_train sections (no test-format processing) → 207k balanced rows in scraped/url_train_combined.csv
- 10/30 Andrea 3:10 pm — added sitemap scraper (scraping/scrape_nbc_links.py), scraped 13,740 NBC 2026 links to scraped/nbc_links.csv
- 10/30 Andrea 3:00 pm — added bigram features to hashed tokenizer (src/model.py + src/train_baseline.py), retrained (val acc 0.749 @ epoch 9), eval passes
- 10/29 Andrea 3:05 pm — unpacked starter template, verified baseline through eval_project_b.py (4,800 ex, 0.015 ms/ex), created this log
- 10/29 Andrea 2:45 pm — prepared files for submission
