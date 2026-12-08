# Notes for the report

Everything the report needs, in the order of the template (data, models, evaluation, exploratory
component, contributions), each item with where it comes from. Numbers are on the 72,422 scraped
2026 validation links unless marked otherwise. The README has the fuller write-up of each part.

## 0. Rules for the report and the submission (course FAQ thread, Dec 6)

- **Template:** LaTeX, attached to the FAQ thread on Ed (`cis 519:419-project-report-template.tex`).
  Its sections are introduction, core components, exploratory components and team contributions;
  grading follows them.
- **Length:** the main body is at most 5 pages. Figures and tables count; references do not. An
  appendix is allowed, but the graders read the main body, so every finding that matters goes there.
- **Due December 8, 7:59 PM ET**, on a separate Gradescope assignment. One submission for the team:
  the report, the video as an uploaded file (not a link), the code as a zip or as a GitHub link in
  the report, the Hugging Face dataset link in the report. The final model stays on the leaderboard.
- **Video:** 10 minutes at most; shorter is fine. Every member presents a part.
- **Every number in the report comes from a file named in these notes.** Nothing is typed from
  memory; `report/model_table.md` is generated from the results files and is the first place to
  look.

## 1. Data collection

- **Provided:** `url_train.csv`, 4,800 links (2,372 Fox, 2,428 NBC).
- **Scraped** (Nelson's `scraping/scrape_links.py`): the public XML sitemaps that each site lists in
  its `robots.txt`; one request returns up to 5,000 links with their last-modified date, and no
  article page is downloaded. Requests are checked against `robots.txt`, spaced at least 2 s apart
  and cached. Result: 1,559,347 Fox links and 458,161 NBC links from 2014 on. (`README.md`,
  "Collecting more training links"; section 2 has the steps)
- **Why these two sources:** the task is to classify the link, and the test links are reduced to
  their headline words, so links alone are training data; headlines are never fetched.
- **On the Hub, public:** `https://huggingface.co/datasets/causius0/cis5190-fox-nbc-headlines`
  (810 MB; the provided links, the raw scraper output, the four tables and a card that explains the
  processing). A signed-out visitor can read it.

## 2. Data processing, by who did it

Three people processed data, in this order. Nelson's scraper collected the links and his first merge
made a balanced training file. Siri cleaned the link text in the baseline preprocessor and again in
her logistic-regression script. The shared tables that every model trains on now are
`data_prep/build.py`.

### Nelson: collecting the links (`scraping/scrape_links.py`, merged Nov 5)

1. Starts from the sitemap entries that each site lists in its `robots.txt` and walks sitemap
   indexes recursively.
2. Keeps only the sitemaps that list articles: Fox's `articles`, `liveblogs` and `news` types; NBC's
   monthly `article`, `video` and `slideshow` sitemaps and its `select` sitemap. Categories,
   sections, personalities, shows and video players are left out, and so is NBC's election-results
   sitemap, which is thousands of near-identical pages.
3. Every request is checked against `robots.txt`, identifies itself with a course user agent, waits
   2 s plus jitter after the previous one, backs off on errors and is cached under `scraped/cache/`,
   so a second run does not touch the site.
4. Fox's article sitemap is paginated newest first, so the walk stops when a page is entirely older
   than `--since`. NBC has one sitemap per month and type, so months outside the window are skipped
   without being fetched.
5. Output columns: `url`, `lastmod`, `title`, `sitemap`. Only the link is needed for training; the
   label comes from the website name.

### Nelson: the first merged file (`scraping/merge_dataset.py`, Nov 5)

1. Normalize each link to `https://www.<host>/<path>`, without query string or trailing slash.
2. Keep only `www.foxnews.com` and `www.nbcnews.com`; the label comes from the host.
3. Keep only top-level sections that occur in `url_train.csv` (this drops NBC's `/video/` and
   `/author/` pages and Fox's `outkick-*` sections).
4. Remove duplicates on the normalized link; a provided link wins over its scraped copy.
5. Subsample the larger outlet's scraped links, with a fixed seed, until both labels have the same
   total.

The result is `data/url_train_combined.csv`: 207,560 rows (`url`, `label`, `origin`), 103,780 per
outlet (101,408 scraped and 2,372 provided for Fox; 101,352 and 2,428 for NBC). It covers 2023 to
2026 in one file. It was the training file before the shared tables existed; because it mixes the
years, a score on a random split of it is not comparable with a score on the 2026 validation links.

### Siri: cleaning the link text

1. `baseline/preprocess.py` (pull request #1, opened Nov 11, merged Dec 4). After the link has been
   reduced to its words the leaderboard's way, a `clean_text` step lowercases it, replaces every
   character that is not a letter or a space with a space, and collapses whitespace. The NBC label
   rule was tightened from `"nbc" in host`, which would label cnbc.com as NBC, to `nbcnews.com` or
   `nbc.com`.
2. `analysis/logistic_regression.py` (branch `clean_data`, merged Dec 6). It reads
   `data/url_train_combined.csv` through `src/preprocess.py`, keeps rows labelled FoxNews or NBC,
   drops empty headlines, lowercases and strips, drops headlines that occur with both labels, and
   drops repeated headlines. Her run leaves 202,952 rows of the 207,560 (103,517 Fox, 99,435 NBC);
   on the current `src/preprocess.py` the same steps remove 2 empty headlines, 41 that occur with
   both labels and 4,567 repeats, and keep 202,950.
3. Her split is a stratified random 80/20 (seed 42): 162,361 training and 40,591 validation rows.
   The 2026 links are in both halves, which is why her score is reported apart (section 4).
4. Features: TF-IDF of word 1- and 2-grams, terms in at least 3 and at most 50% of the headlines,
   sublinear term frequency: 98,297 features. Classifier: logistic regression with L2 penalty
   (liblinear), the strength chosen by 5-fold cross-validation from 0.01 to 100: C = 10.
   (`results/logistic_regression_siri.txt` is the script's full output)

### Andrea: the shared tables (`data_prep/build.py`, `data_prep/links.py`, Dec 4)

The input is the provided links plus the two scraper files (2,017,508 links). Each row goes through
these steps in order; the counts of the latest build are in `data_prep/REPORT.md`.

1. **Normalize and label.** `https://www.<host>/<path>` with no query string or trailing slash; the
   label comes from the website name. Only `www.foxnews.com` and `www.nbcnews.com` count, because
   the sitemaps also list images and other hosts. Links from sitemaps that list no articles are
   dropped (563: NBC's curation hubs, author and static pages, which `robots.txt` names).
2. **Reduce each link to its headline**, exactly as the leaderboard does: last path segment, no file
   extension, percent-decoded, split on `-` and `_`, every word containing a digit removed. The
   build runs `src/preprocess.py`, the file that runs on the leaderboard, on all 2,016,945 headlines
   and stops if it disagrees with the `text` column: 0 mismatches. That check caught two bugs in the
   earlier `src/preprocess.py` (it cut a headline at its last period, and it used the website name
   as the text when a link had no headline left); both are fixed.
3. **Date the link and split by year.** NBC: the month in the sitemap file name. Otherwise: the
   sitemap's last-modified date. Before any removal: 265,292 links of 2023–2025, 72,447 of 2026,
   1,679,206 from before 2023.
4. **Drop scraped copies of provided links** (the provided row wins): 4,015 in training, 25 in
   validation, 310 in the extended table. No link was scraped twice.
5. **Drop empty headlines from the extended table only** (16,729), where they are an artifact of old
   ID-only link formats. In training and validation they are rare (under 0.5%) and part of the real
   distribution, so they stay.
6. **Drop training and extended headlines that also occur in the validation set** (1,328 and 354),
   because a model could otherwise be scored on a headline it has seen. Provided links are never
   removed: the 107 whose headline also occurs in 2026 are flagged `in_val` and left out of training
   by `load_split`.
7. **Flag `in_original_section`**, true when the section also occurs in the provided links.

Done on purpose in no step: no lowercasing, stemming or stopword removal, because each model's
vectorizer does what suits it and, for the neural models, the style words and the headline length
are much of the signal; and no class balancing by deleting rows, because balance is left to class
weights in each model.

Other facts from the build: the label is never stored separately from the host (`foxnews.com` is
FoxNews, `nbcnews.com` is NBC); Fox headlines average 10.7 words and NBC 7.6 in the provided links;
as WordPiece tokens the median length is 13 and the 99th percentile 22, so a maximum length of 48
never truncates. (`nlp/verify.py`)

## 3. Splitting, and the no-contamination rule

| Table | Rows | Fox | NBC | Years |
|---|---|---|---|---|
| provided (`original.csv`) | 4,800 | 2,372 | 2,428 | mostly 2025 (see below) |
| training (`train.csv`) | 259,949 | 162,039 | 97,910 | 2023–2025 |
| validation (`validation.csv`) | 72,422 | 41,480 | 30,942 | 2026 |
| extended (`extended.csv`) | 1,661,813 | 1,353,621 | 308,192 | 2014–2022 |

- Models train on the provided links plus `train.csv`: 264,642 headlines, 62% Fox. Provided and
  scraped links never share a file. (`data_prep/README.md`)
- **Why split by year:** the hidden set is collected later than the training data, so a model
  should be judged on links newer than it trained on.
- **Pre-2023 links do not help** (TF-IDF plus logistic regression, as a probe): planned training
  rows alone 0.847 on validation; old links alone 0.536; old links added one to one 0.761. They
  are kept apart as the extended set. (`analysis/extended_set_check.py`)
- **The validation set is 2026 only.** All 72,422 rows come from the scrape and carry a 2026 date:
  for NBC the month in the sitemap's file name, otherwise the sitemap's last-modified date, which
  for a recent link is close to publication. The dates run from Jan 1 to Dec 4, 2026, the scrape's
  last day. No provided link is in it. It holds everything the kept sitemaps list, so NBC video pages are
  31% of its NBC rows; the model sees only the headline words of each link.
- **The provided links have no date of their own.** 4,382 of the 4,800 can be dated through our
  scrape: 2,614 from 2025, 836 from 2023, 579 from 2024, 322 from before 2023 and 31 from 2026.
- **No contamination:** never train on 2026 links; choose models on the validation set, not on
  leaderboard scores. Adding 90% of the 2026 links to training would raise the probe from 0.847 to
  0.878, which is why the rule matters. The starter `src/model.pt` had been trained on 2026 links
  (0.950 on links it had seen, 0.798 on unseen ones) and is excluded. Checked on Dec 6: no headline
  of the 264,642 training rows occurs in the validation table. The 25 provided links that the build
  dates to 2026 are flagged and left out of training; six more whose last-modified date is in 2026
  remain in it. (`data_prep/README.md`, "Contamination")

## 4. Model design iterations

The complete table of every model is `report/model_table.md`, written by
`analysis/model_comparison.py` from the results files: all 30 models scored through the official
evaluator (with per-outlet recall, time and parameters, sorted by accuracy and with no names: who tried
what belongs in section 8 only), 24 classical
configurations, and all 58 training runs with their hyperparameter searches. This section sums it
up. In order, with validation accuracy; all through the official evaluator (`results/models.jsonl`):

| # | Model | Accuracy | ms per link | Parameters | Note |
|---|---|---|---|---|---|
| 1 | Course baseline | 0.7234 | 0.008 | | |
| 2 | BERT-base, 2 epochs | 0.9172 | 2.9 | 109M | fine-tuned, plain head |
| 3 | ELECTRA-small, 2 epochs | 0.9111 | 0.55 | 13.5M | |
| 4 | DistilBERT, 2 epochs | 0.9131 | 1.5 | 66M | |
| 5 | ELECTRA-small, Jev-style heads, 2 epochs | 0.9071 | 0.83 | 13.5M | three typed questions |
| 6 | Ensemble of 2, 3 and 4 | 0.9199 | 4.7 | | mean of class probabilities |
| 7–10 | The four models at 3 epochs | 0.9143 / 0.9150 / 0.9133 / 0.9097 | | | best checkpoint always before the end |
| 11 | Ensemble: BERT-base + ELECTRA-small (3 epochs) | 0.9222 | 3.3 | 122M | best on validation |
| 12 | Text CNN, from scratch | 0.8700 | 0.56 | 4.1M | no pretrained weights |
| 13 | Small transformer, from scratch | 0.8777 | 0.20 | 11.0M | no pretrained weights |
| 14–23 | Hyperparameter check (ELECTRA-small at three higher rates; BERT-base at two other rates, two weight decays, no warm-up, batch 32, second seed) | 0.9053 to 0.9169 | | | none beat the default |
| 24 | BERT-base, Jev-style heads, 3 epochs | 0.9130 | 5.3 | 110M | the typed heads on the bigger encoder |
| 25 | MLP (bag of tokens), from scratch | 0.8456 | 0.054 | 3.9M | no word order |
| 26 | MLP + hashed bigrams, from scratch | 0.8440 | 0.056 | 20.7M | pairs of neighbouring tokens |
| 27 | BiLSTM, from scratch | 0.8864 | 0.14 | 4.2M | best from-scratch model |
| 28 | BiGRU, from scratch | 0.8853 | 0.12 | 4.1M | |
| 29 | MLP, BERT-base word-piece embeddings | 0.8465 | 0.056 | 23.6M | pretrained token vectors only |
| 30 | BiGRU, BERT-base word-piece embeddings | 0.8910 | 0.13 | 24.1M | pretrained token vectors only |

Models 25–30 were scored on the validation table
rebuilt on Dec 5 from the scraper's output (72,391 links against 72,422; the course baseline scores
0.7234 on both). Their learning-rate searches, and a 768-wide from-scratch MLP as a control (0.8507),
are in `results/finetune.jsonl` and `nlp/HYPERPARAMETERS.md`.

**Siri's logistic regression** (validation only, not exported; `results/finetune.jsonl`). With her
vectorizer and classifier on the team's split, trained on the training table and scored on the 2026
links: **0.8416**, Fox recall 0.918, NBC recall 0.740, at C = 10, which is also the best of her grid
there (0.01, 0.1, 1, 10, 100 give 0.6942, 0.7959, 0.8382, 0.8416, 0.8252). Under her own protocol,
the random split of the November file, her script gives **0.8238** (training accuracy 0.9488; Fox
recall 0.839, NBC recall 0.808; 5-fold cross-validation picks C = 10 at 0.8187)
(`results/logistic_regression_siri.txt`). Her n-gram and dimensionality experiments, on both
protocols:

| Experiment | Her split | Team's split |
|---|---|---|
| Words only (C = 1) | 0.8079 | 0.8328 |
| Bigrams only (C = 1) | 0.7511 | 0.7624 |
| Words and bigrams (C = 1) | 0.8186 | 0.8382 |
| 2, 10, 25, 50, 100, 200 SVD components (C = 1) | 0.5443, 0.6171, 0.6709, 0.6917, 0.7128, 0.7325 | 0.5932, 0.7137, 0.7264, 0.7445, 0.7632, 0.7733 |

The two protocols differ in training size (264,642 rows against 162,361) and in class balance, so
a number in one column does not predict the other; the order of the variants is the same on both.

Other models not exported, validation only (`results/finetune.jsonl`): TF-IDF with logistic
regression as the team's probe, 0.8465 (Fox recall 0.904, NBC recall 0.770; class-weight balanced,
terms in at least 2 headlines); frozen BERT-base vectors with a logistic regression, 0.8370; PCA
before logistic regression or a perceptron (section 6, item 9).

**The chart** is `analysis/model_chart_main.png`: one bar per model, sorted by validation accuracy,
with the inference time per link in the side panel; 26 models, the baseline, Nelson's six and
Siri's logistic regression included. `analysis/model_chart.png` is the same with the ten
hyperparameter variants of BERT-base and ELECTRA-small added in pale. It replaces the earlier line
chart, which joined the models in the order they were recorded and so suggested a progression.

## 5. Evaluation protocol and results

- **Protocol:** train on the training table only; validate every 2,000 steps and keep the
  checkpoint with the best validation accuracy; report accuracy and Fox and NBC recall on the 2026
  validation links through the official `eval_project_b.py`, i.e. the leaderboard's own path from
  hidden CSV to `prepare_data` to `Model.predict`.
- **Inference time:** measured on the local CPU with nothing else running; the leaderboard allows
  52 ms per link (7 minutes for 8,000).
- **Leaderboard** (`url_val16k`, 8,000 hidden links; best per team):

| Submission | Date | Accuracy | ms per link there |
|---|---|---|---|
| Earlier model (provided links only) | Oct 30 | 0.735 | 0.03 |
| BERT-base, float16 | Dec 4 | 0.9502 | 6.2 |
| Ensemble: BERT-base + ELECTRA-small | Dec 5 | 0.9441 | 7.9 |

  Baseline 0.755; the team's entry is the BERT-base one, 10th of 44 on Dec 5; the top entry is
  0.9988. Checked on Dec 6: three successful submissions, none failed.
- **Reading the leaderboard against validation:** the hidden set is about 3 points above our
  validation set for the course baseline (0.755 against 0.7234) and for BERT-base (0.9502 against
  0.9172). The ensemble goes the other way: 0.5 points above BERT-base on validation, 0.6 below
  it on the hidden set. So ELECTRA-small is weaker on the hidden set's mix of links, and the
  validation set does not rank every pair of models as the hidden set does.
- **What a trained-on link is worth.** The course drew its links from the same sitemaps we scrape:
  4,382 of the 4,800 provided links are inside our scrape, and most of those are from 2023–2025,
  our training years. A hidden link can therefore be in our training rows, and we cannot see
  which. Measured on Dec 6 with the final model on 20,000 random links of each table
  (`analysis/seen_vs_unseen.py`, `results/seen_vs_unseen.txt`): 0.9708 on links it trained on,
  0.9198 on unseen 2026 links. So each hidden link that is in our training rows can add about 5
  points to its own prediction, and 0.9502 on the hidden set is an upper bound in that sense. The
  course baseline, which never saw our training rows, gains as much on the hidden set as BERT-base
  does (3.2 against 3.3 points), which fits the hidden set being easier than our 2026 links rather
  than memorization. That cannot be proven from here, which is why both scores are reported.
- **Why the validation set is harder:** it is one year, 2026, with its own news and a different
  section mix (Fox's `outkick-sports` is 14% of its Fox rows, NBC video pages 31% of its NBC rows).
  The cost of splitting by year is that validation understates the leaderboard by about 3 points,
  and that it ranks models as they behave on 2026 links. What it buys is that no validation link
  was ever trained on, so the validation score is a true score on unseen links.
- **Final model:** BERT-base, `submission/bert-base-uncased-half/` (`model.py`, `preprocess.py`,
  `model.pt`, 218 MB in float16, the same score as float32).

## 6. Exploratory components (any of these can carry the section)

1. **What pretraining buys.** Same tokenizer and vocabulary, no pretrained weights: text CNN
   0.8700, small transformer 0.8777, frozen BERT vectors with a linear classifier 0.8370,
   fine-tuned BERT-base 0.9172. Fine-tuning is worth 8 points over the frozen vectors of the same
   encoder. (`nlp/finetune.py --from-scratch`, `nlp/frozen_embeddings.py`)
2. **How much word order, and how much of pretraining, matters.** A ladder of architectures
   trained from scratch on the same data: MLP over a bag of tokens 0.8456, text CNN 0.8700, small
   transformer 0.8777, BiLSTM 0.8864. Reading the order is worth about 4 points over the bag of
   words, most on short and middle-length headlines (+7.4 and +6.0 points for the BiGRU over the
   MLP; +1.3 on 11 words or more), and the bag-of-words MLP leans on Fox (NBC recall 0.718).
   Pretraining split in two: BERT-base's word-piece vectors alone add 0.6 points to the BiGRU
   (0.8910) and nothing to the MLP (below a from-scratch control of the same width); fine-tuning
   the whole pretrained network adds the rest, 2.6 points more (0.9172). (`--head mlp`,
   `--head rnn`, `--init-embeddings`; README, "MLP and recurrent networks";
   `notebooks/neural_networks.ipynb`)
3. **A Jev-style decision head.** The headline is read together with a yes/no, a multiple-choice
   and an ordered question; one head per question type scores the candidates, nothing is generated.
   It stays behind the plain head on both encoders: on ELECTRA-small 0.9071 against 0.9111 after
   two epochs and 0.9097 against 0.9143 after three; on BERT-base 0.9130 against 0.9150 after
   three (0.9172 after two). The longer input costs 1.5 times the inference time on ELECTRA-small
   and nearly double on BERT-base, and it does not help an ensemble (BERT-base with both heads:
   0.9193). (`--head decision`, `nlp/transformer.py`, `DecisionClassifier`)
4. **Hyperparameters with their sources.** Each default is tied to the paper it comes from (BERT,
   RoBERTa, ELECTRA, the fine-tuning stability study, AdamW, Kim 2014, a class-imbalance study),
   and each was varied on validation: nothing beat the default. The BERT-base runs lie within
   0.9135 to 0.9172, about the size of the seed-to-seed difference. (`nlp/HYPERPARAMETERS.md`)
5. **Ensembles.** Mean of class probabilities inside one `Model`, as the leaderboard allows. Thirteen
   combinations were compared before exporting: BERT-base plus ELECTRA-small is best on validation
   (0.9222) and smallest (245 MB); more members lower it, because models trained alike share their
   mistakes. (`nlp/validation_predictions.py --ensemble`, `nlp/export.py` with several runs)
6. **Error analysis** of BERT-base by headline length, month and section, and the drift through
   2026. (`nlp/error_analysis.py`, README, "Where BERT-base's errors are")
7. **Does older data help:** pre-2023 links lower accuracy (section 3).
   (`analysis/extended_set_check.py`)
8. **Plain PyTorch in place of the `transformers` package**, since the leaderboard backend has
   none: encoder and WordPiece tokenizer written to match Hugging Face, tokenizer identical on
   every headline and encoder outputs within 6e-5; the same code trains and ships.
   (`nlp/transformer.py`, `nlp/verify.py`, `nlp/export.py`)
9. **Does dimensionality reduction help a simple classifier?** No. TF-IDF vectors (296,710
   features) with logistic regression score 0.8465; reduced first to 64, 128, 256 or 512
   dimensions (TruncatedSVD) they score 0.7620, 0.7715, 0.7829, 0.7989. Frozen BERT vectors
   (768) with logistic regression score 0.8365; reduced to 64, 128 or 256 (PCA): 0.7961, 0.8084,
   0.8268. A perceptron is lower throughout (0.63 to 0.81). Even 512 components keep only 13.7%
   of the TF-IDF variance: the directions of most variance are not the ones that separate the
   outlets. Siri's settings agree: 2 to 200 components give 0.59 to 0.77 against 0.84 unreduced.
   (`analysis/pca_classifiers.py`, `analysis/logistic_regression_shared.py`, README, "Principal
   component analysis")
10. **What a linear model keys on.** The largest logistic-regression coefficients, after stop
    words and tokens under three letters are left out, are recurring segment names and topics
    rather than style words: toward Fox, "dem", "dems", "anti israel", "illegal immigrants",
    "msnbc", "far left"; toward NBC, "dateline", "politics desk", "kornacki", "rundown", "morning
    rundown", "jobs report", "latino", "princess kate". (`analysis/logistic_coefficients.png`)
11. **Do the two outlets separate without labels?** TF-IDF vectors reduced to two dimensions and
    clustered with k-means (k = 2): the clusters follow topic and format (NBC's live blogs), not
    the outlet; adjusted Rand index against the true labels about 0.003. The figure is
    `analysis/pca_kmeans.png`; it was computed on Nov 7 on the November file and would have to be
    run on the training table before it goes in the report. (`analysis/pca_kmeans_explore.py`)
12. **Teaching: "Does word order matter?"** (Nelson) `notebooks/neural_networks.ipynb` is a
    hands-on lesson built from the MLP and recurrent models, for classmates who know logistic
    regression and an MLP but have not built a network for text. It loads the trained models, so it
    runs in about two minutes on a CPU or on Colab with no training. Approach: the reader first
    guesses the outlet of eight real 2026 headlines, which brings out the two clues the lesson then
    follows (3.0% of Fox headlines contain a small word such as "to" or "the", against 35.9% of
    NBC's; median length 11 words against 9). Each idea is checked in code before it is used: an
    embedding lookup is a one-hot vector times a matrix; an average of embeddings is a linear layer
    on a length-normalized bag of words, so the MLP's answer cannot change when words are reordered
    or a word is repeated, for any weights; a GRU updates its state once per word, so it can use
    order and can count. Visual and interactive elements: P(NBC) as the MLP and the BiGRU read a
    headline word by word; recall by headline length for each outlet; the ladder of every model; five
    check-your-understanding questions with hidden answers; a cell that takes any headline. What it
    found that the results table did not say: a rule that only counts words scores 0.7234 on
    validation (it ties the course baseline), the MLP cannot see length at all, and the BiGRU's
    gain is partly that it can count (it recognizes more NBC headlines at every length, fewer short
    Fox ones: recall 0.34 against the MLP's 0.58). Lesson learned: explaining the BERT-vector
    result forced the width control (section 6, item 2). **Feedback is Nelson's to add** (who tried
    it and what they said); nothing about feedback goes in the report unless it happened.
    (`notebooks/neural_networks.ipynb`; every number above is printed by one of its cells)

## 7. Hyperparameters and why

`nlp/HYPERPARAMETERS.md`: a table per setting (learning rate, optimizer, weight decay, schedule,
gradient clipping, batch size, epochs, dropout, maximum length, class weights, seed; and the
from-scratch models, the MLP and the recurrent networks) with the value, the reason and the arXiv
source with section, plus the list of references. The results of every search are at its end.
Siri's choices are in section 2 above and in `results/logistic_regression_siri.txt`.

## 8. Per-member contributions

From the git history; each member should write their own paragraph.

- **Andrea Causio:** the shared dataset (`data_prep/`), the split and the no-contamination rule,
  the whole `nlp/` track (transformers, text CNN, Jev-style head, ensembles, from-scratch and
  frozen-embedding comparisons), the analysis scripts, the chart and the table of every model, the
  Hugging Face dataset, the leaderboard submissions, and `nlp/HYPERPARAMETERS.md`.
- **Nelson Gou:** the robots.txt-aware sitemap scraper (`scraping/scrape_links.py`, merged Nov 5)
  and the earlier merged dataset (`scraping/merge_dataset.py`); the neural-network track: the MLP
  (with and without hashed bigrams) and the bidirectional LSTM/GRU (`MlpClassifier`,
  `RnnClassifier`), their learning-rate searches, the BERT word-piece-embedding variants with a
  width control, the word-order analysis, and `notebooks/neural_networks.ipynb`.
- **Siri Challa:** the cleaned text step and the tightened label rule in the baseline
  preprocessor (`baseline/preprocess.py`, pull request #1); the logistic-regression track:
  `analysis/logistic_regression.py` with its cleaning steps, the cross-validated regularization
  strength, the n-gram and dimensionality experiments and four figures (`analysis/logistic_*.png`).

## 9. Assets for the Dec 8 submission

- **Model:** `submission/bert-base-uncased-half/` (passes `eval_project_b.py` at 0.9172).
- **Table of every model:** `report/model_table.md`.
- **Charts:** `analysis/model_chart_main.png` and `analysis/model_chart.png`; Siri's four in
  `analysis/logistic_*.png`; `analysis/pca_kmeans.png`.
- **Notebook:** `notebooks/neural_networks.ipynb`, a lesson on the MLP and recurrent models
  (section 6, item 12; runs locally or on Colab in about two minutes, no training).
- **Dataset:** `https://huggingface.co/datasets/causius0/cis5190-fox-nbc-headlines`, public.
- **Code:** a zip of the committed files for Gradescope. The GitHub repository stays private, so
  the report carries no GitHub link. The zip leaves out data files and is built again after the
  last commit. `requirements-nlp.txt` covers the NLP track; torch 2.9.1 as on the backend.
- **Every number:** `report/model_table.md` (all of them in one place), `results/finetune.jsonl`
  (each training run and classical model), `results/models.jsonl` (each model through the official
  evaluator), `results/logistic_regression_siri.txt` (Siri's script output),
  `results/seen_vs_unseen.txt` (the final model on trained-on and on unseen links).

## 10. Still open

- Whether AI-generated training data is acceptable: the assignment text does not say; waiting for
  the course staff before anything is trained on it.
- Report text and the video, in which every member presents.
- Each member's paragraph in their own words.
- The code zip must be built again after the last commit; the GitHub repository stays private.
