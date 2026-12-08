# cis-5190-f26-final-project

Final project for CIS 5190 (Fall 2026) — Project B, News Source Classification (Fox vs. NBC).

## Shared dataset

`data_prep/build.py` turns the provided links and the scraped links into the tables every model
trains on: provided links plus scraped 2023-2025 links for training, scraped 2026 links for
validation, and scraped pre-2023 links kept apart as an extended set. Provided and scraped links
never share a file. The steps, the reasons and the columns are in
[`data_prep/README.md`](data_prep/README.md); the row counts of the latest build are in
[`data_prep/REPORT.md`](data_prep/REPORT.md).

The dataset is on the Hugging Face Hub, public, with a card that carries the write-up:
[causius0/cis5190-fox-nbc-headlines](https://huggingface.co/datasets/causius0/cis5190-fox-nbc-headlines).
It holds the provided links, the three processed tables, the raw scraper output and the build
report (810 MB). `data_prep/publish_hf.py` uploads it again after a rebuild.

```python
from data_prep import load_split, texts_and_labels
X_train, y_train = texts_and_labels(load_split("train"))  # 0 = FoxNews, 1 = NBC
X_val, y_val = texts_and_labels(load_split("val"))
```

## Every model in one table and one chart

`analysis/model_comparison.py` reads `results/models.jsonl`, `results/finetune.jsonl` and the saved
validation probabilities and writes [`report/model_table.md`](report/model_table.md): all 30 models
scored through the official evaluator (accuracy, Fox and NBC recall, time per link and parameters,
sorted by accuracy), the 24 classical configurations, and the 58 training runs with their
hyperparameter searches. The same script draws the charts. `analysis/model_chart_main.png` has one
bar per model, sorted by validation accuracy, with the inference time per link beside it: 26
models, the baseline, the transformers, the from-scratch networks, the ensembles and the logistic
regression included. `analysis/model_chart.png` adds the ten hyperparameter variants of BERT-base
and ELECTRA-small in pale.

## Logistic regression track (`analysis/logistic_regression.py`)

TF-IDF over word 1- and 2-grams (terms in 3 to 50% of the headlines, sublinear term frequency) and
a logistic regression whose strength is chosen by 5-fold cross-validation (C = 10). The script reads
`data/url_train_combined.csv`, the November merge of the provided links and the first scrape,
cleans it (empty headlines, headlines with both labels and repeated headlines are removed) and
splits it 80/20 at random. The links of 2026 are in both halves there, so its 0.8238 does not
compare with the table below. `analysis/logistic_regression_shared.py` runs the same vectorizer and
classifier on the team's split, trained on the training table and scored on the 2026 links:
**0.8416** (Fox recall 0.918, NBC recall 0.740), also the best of her grid there (C of 0.01, 0.1, 1,
10 and 100: 0.6942, 0.7959, 0.8382, 0.8416, 0.8252). Her other experiments on that split: words
alone 0.8328 and bigrams alone 0.7624 (C = 1), and 2 to 200 SVD components first, which lower the
score to between 0.5932 and 0.7733. The records are in `results/finetune.jsonl` (marked with her
script's name), her script's own output in `results/logistic_regression_siri.txt`, and her four
figures in `analysis/logistic_*.png` (confusion matrix, largest coefficients, regularization
strength, SVD dimensions).

## NLP track: transformers and a text CNN (`nlp/`)

The leaderboard backend has no `transformers` package, so `nlp/transformer.py` carries a
BERT-family encoder, a text CNN and the WordPiece tokenizer in plain PyTorch. `nlp/export.py` copies
that code verbatim into the submitted `model.py`, with the vocabulary embedded, so the code that
trains the model is the code that runs on the leaderboard. `nlp/verify.py` checks the tokenizer
and the encoder against Hugging Face on every headline of the training and validation tables.

```bash
uv venv --python 3.12 .venv                              # torch 2.9.1 is the backend's version
uv pip install --python .venv/bin/python -r requirements-nlp.txt
.venv/bin/python -m nlp.verify                           # tokenizer and encoder vs Hugging Face
.venv/bin/python -m nlp.finetune --pretrained bert-base-uncased
.venv/bin/python -m nlp.finetune --from-scratch --head cnn --epochs 8     # no pretrained weights
.venv/bin/python -m nlp.export runs/bert-base-uncased    # -> submission/<name>/, then eval_project_b.py
.venv/bin/python -m nlp.export runs/bert-base-uncased runs/distilbert-base-uncased --name ensemble   # several runs: one Model
```

Models train on `load_split("train")` only and are chosen on the 2026 validation table. Training
details go to `results/finetune.jsonl`; the score of each exported model on the leaderboard's own
path goes to `results/models.jsonl` (`analysis/record_result.py`), which
`analysis/model_comparison.py` turns into the table and the charts above. Where each hyperparameter
comes from, with the arXiv sources, is in
[`nlp/HYPERPARAMETERS.md`](nlp/HYPERPARAMETERS.md).

### Results on the 2026 validation links

`eval_project_b.py` on the 72,422 scraped 2026 links, which none of the models trained on. Time
per link is measured on the local CPU with nothing else running; the leaderboard allows 52 ms per
link (7 minutes for 8,000 links).

| Model | Parameters | Epochs | Accuracy | Fox recall | NBC recall | ms per link | Training time |
|---|---|---|---|---|---|---|---|
| Course baseline | — | — | 0.7234 | — | — | 0.008 | — |
| BERT-base | 109M | 2 | 0.9172 | 0.927 | 0.904 | 2.9 | 60 min |
| BERT-base | 109M | 3 | 0.9150 | 0.916 | 0.914 | 2.9 | 112 min |
| DistilBERT | 66M | 2 | 0.9131 | 0.925 | 0.897 | 1.5 | 30 min |
| DistilBERT | 66M | 3 | 0.9133 | 0.917 | 0.908 | 1.5 | 53 min |
| ELECTRA-small | 13.5M | 2 | 0.9111 | 0.919 | 0.901 | 0.55 | 9 min |
| ELECTRA-small | 13.5M | 3 | 0.9143 | 0.910 | 0.920 | 0.55 | 15 min |
| ELECTRA-small, Jev-style heads | 13.5M | 2 | 0.9071 | 0.916 | 0.895 | 0.83 | 17 min |
| ELECTRA-small, Jev-style heads | 13.5M | 3 | 0.9097 | 0.929 | 0.884 | 0.83 | 27 min |
| BERT-base, Jev-style heads | 110M | 3 | 0.9130 | 0.913 | 0.914 | 5.3 | 230 min |
| Ensemble: BERT-base (2 epochs) + ELECTRA-small (3 epochs) | 122M | — | 0.9222 | 0.925 | 0.918 | 3.3 | 75 min |
| Text CNN, from scratch | 4.1M | 8 | 0.8700 | 0.906 | 0.824 | 0.56 | 4 min |
| Small transformer, from scratch | 11.0M | 10 | 0.8777 | 0.882 | 0.871 | 0.20 | 18 min |
| MLP (bag of tokens), from scratch | 3.9M | 8 | 0.8456 | 0.941 | 0.718 | 0.054 | 10 min |
| MLP + hashed bigrams, from scratch | 20.7M | 8 | 0.8440 | 0.936 | 0.721 | 0.056 | 32 min |
| BiLSTM, from scratch | 4.2M | 8 | 0.8864 | 0.900 | 0.869 | 0.14 | 25 min |
| BiGRU, from scratch | 4.1M | 8 | 0.8853 | 0.898 | 0.868 | 0.12 | 19 min |
| MLP, BERT-base word-piece embeddings | 23.6M | 8 | 0.8465 | 0.903 | 0.770 | 0.056 | 34 min |
| BiGRU, BERT-base word-piece embeddings | 24.1M | 8 | 0.8910 | 0.910 | 0.865 | 0.13 | 46 min |

From scratch, with the same tokenizer and vocabulary but no pretrained weights: the text CNN
reaches 0.8700 and the small transformer 0.8777, both trained in under 20 minutes. That is 14 to
15 points above the course baseline and about 4 points below BERT-base, which is what pretraining
buys on 264k headlines. Their learning rates were chosen on validation among three values (at two
or three epochs: CNN 0.8674 to 0.8717, transformer 0.8466 to 0.8711). Neither helps the ensemble:
too weak to pull the average up.

Three epochs against two: in every three-epoch run the best checkpoint came at step 8,000 or
10,000 of 12,408 and validation fell afterwards, so these models start to overfit at about two
epochs. BERT-base lost 0.2 points, ELECTRA-small gained 0.3, and the other two moved less than
that. The binomial standard error on 72,422 links is 0.001, so differences of a few thousandths
can still be run-to-run noise.

Ensembles: `nlp/validation_predictions.py --ensemble` scored 13 combinations of the trained models
on the validation set before anything was exported. BERT-base plus ELECTRA-small is the best at
0.9222 and the smallest (245 MB in float16); adding DistilBERT, a second BERT or the Jev-style
model lowers it slightly (0.9183 to 0.9218), because models trained the same way share most of
their mistakes. The runs of the hyperparameter check below were tried as members later and did
not help either: up to eight BERT-base runs together score 0.9187 without ELECTRA-small.

Hyperparameters: the defaults were checked on the validation set overnight (Dec 4–5): BERT-base
at learning rates 2e-5 and 5e-5, weight decay 0 and 0.1, no warm-up, batch size 32 and a second
seed; ELECTRA-small at 1e-4 to 3e-4. Nothing beat the defaults: the BERT-base runs lie within
0.9135 to 0.9172, about the size of the seed-to-seed difference, and the higher ELECTRA-small
rates were worse. The values, the results and the source behind each default are in
[`nlp/HYPERPARAMETERS.md`](nlp/HYPERPARAMETERS.md).

Frozen embeddings: with the encoder left exactly as pretrained, each headline reduced to one
768-dimensional BERT-base vector and only a logistic regression trained on top
(`nlp/frozen_embeddings.py`), validation accuracy is 0.8370, whatever the regularization. So
converting the text to embeddings by itself does not help: fine-tuning the same encoder is worth
8 points on top, and even the from-scratch text CNN (0.8700) does better than a linear read-out
of frozen BERT.

### MLP and recurrent networks (`--head mlp`, `--head rnn`)

Two more architectures trained without pretrained weights, with the same tokenizer, vocabulary, training table and
protocol as the text CNN: a plain feed-forward network (MLP) and a bidirectional recurrent network. Together with the
CNN and the small transformer they form a ladder of how much of the word order a model reads:

| Model | What it reads | Validation accuracy |
|---|---|---|
| MLP | which word pieces occur (embeddings averaged, then one hidden layer of 256) | 0.8456 |
| MLP + hashed bigrams | the same plus pairs of neighbouring tokens (fastText's trick) | 0.8440 |
| Text CNN | windows of two to five tokens | 0.8700 |
| Small transformer | every token attending to every other | 0.8777 |
| BiLSTM / BiGRU | the whole headline in order, both ways (one layer, 128 per direction) | 0.8864 / 0.8853 |
| BiGRU, BERT-base word-piece embeddings | the same, its token vectors started from BERT's | 0.8910 |
| BERT-base, fine-tuned | the whole pretrained network | 0.9172 |

- **Word order is worth about 4 points.** The recurrent models beat the bag-of-words MLP by 4.1 points, and they are
  the best of the from-scratch models, ahead of the CNN and the small transformer. The gain is largest where the
  outlets overlap: on headlines of at most 6 words the BiGRU is 7.4 points ahead of the MLP (0.8485 against
  0.7742), on 7 to 10 words 6.0 (0.8256 against 0.7661), on 11 or more only 1.3 (0.9521 against 0.9393).
- **The MLP leans on Fox.** Its NBC recall is 0.718 against 0.941 for Fox. Averaging throws away the length of the
  headline, one of the strongest signals (Fox runs long), and what is left is mostly shared vocabulary.
- **Hashed bigrams do not help the MLP** (0.8440 against 0.8456): two-token phrases are not enough of the order, and
  the 131,072-row pair table mostly adds parameters.
- **LSTM or GRU makes no difference** (0.8864 and 0.8853, within the 0.0012 standard error).
- **Pretrained word vectors help the recurrent network a little and the MLP not at all.**
  `--init-embeddings bert-base-uncased` copies BERT-base's input embedding table (30,522 × 768, our vocabulary
  exactly) into the model before training; everything else starts at random. The BiGRU gains 0.6 points (0.8910
  against 0.8853). The MLP does not: at the same width and learning rate a from-scratch 768-wide MLP scores 0.8507
  and the BERT-initialized one 0.8361 (2e-3, three epochs); the wider table, not BERT's vectors, is what helps it.
  A likely reason: BERT's input vectors are made to be read in context by BERT's layers, and averaged without that
  context they are a worse start than random ones. Of the 3.1 points between the best from-scratch model (BiLSTM,
  0.8864) and fine-tuned BERT-base, BERT's word vectors account for about 0.6; the rest comes from its pretrained
  layers.
- Every run peaked at about two epochs (step 8,000 of 33,000) and declined after, like the transformers; the
  BiGRU with BERT's vectors overfits fastest (0.8910 at two epochs, 0.8655 at eight). All six take 0.05 to 0.15 ms
  per link, less than the CNN's 0.56 ms and far below the 52 ms the leaderboard allows.

Learning rates were chosen on validation among 2e-3, 1e-3 and 5e-4 at three epochs, extended by one step where the
best was at the edge (4e-3 for the MLPs and the recurrent models, 2.5e-4 for the BiGRU with BERT's vectors), then
each model ran eight epochs at its best rate; the values and results are in
[`nlp/HYPERPARAMETERS.md`](nlp/HYPERPARAMETERS.md). [`notebooks/neural_networks.ipynb`](notebooks/neural_networks.ipynb)
is a lesson built on these models, for readers who know an MLP but not a network for text: guess the outlet,
embeddings, why the bag-of-words MLP cannot see order or length, a BiGRU reading a headline word by word, accuracy
by length, and the width control, with questions and a cell for any headline. It loads the trained runs (about
two minutes on a CPU or Colab); its appendix retrains everything with the repo's own code.

These six were trained and scored on the 2026 validation table rebuilt from the scraper's output on Dec 5 (the
provided links plus 2023–2025 links from the Oct 28 scrape and 2026 links scraped again up to Dec 4): 72,391
validation links against 72,422 in the Dec 4 build, and 266,003 training headlines against 264,642. On it the
course baseline scores 0.7234, exactly as on the Dec 4 build, so the numbers compare.

```bash
.venv/bin/python -m nlp.finetune --head mlp --epochs 8 --lr 4e-3                      # -> runs/mlp-scratch
.venv/bin/python -m nlp.finetune --head rnn --cell gru --device cpu --epochs 8 --lr 2e-3   # LSTMs and GRUs train faster on the CPU than on the Mac GPU
.venv/bin/python -m nlp.finetune --head rnn --cell gru --device cpu --init-embeddings bert-base-uncased --epochs 8 --lr 5e-4
```

### Where BERT-base's errors are

`nlp/error_analysis.py` on the validation set. The section is not an input; the model sees only
the headline words, and learns a section's vocabulary from them.

| Links | Accuracy | Share that is Fox |
|---|---|---|
| at most 6 words (7,108) | 0.8741 | 18% |
| 7 to 10 words (32,411) | 0.8689 | 40% |
| 11 or more words (32,903) | 0.9742 | 83% |
| `politics` (12,748) | 0.9063 | 72% |
| `world` (4,782) | 0.8584 | 37% |
| `tech` (1,238) | 0.8021 | 58% |
| Fox `deals` (498) | 0.5120 | 100% |
| sections only one outlet has, e.g. `media` 0.9634, `entertainment` 0.9658, `us` 0.9295 | 0.93 to 0.97 | one outlet |

Length is a signal in itself: Fox headlines run long and NBC short, so the long ones are nearly
solved and the middle, where the outlets overlap, is the hardest. Accuracy slides gently through
the year, from 0.9335 in January 2026 to 0.9100 in November (0.9041 in December, 991 links). Fox's
`deals` pages read like NBC's shopping content, which is why half of them are called NBC.

The report's own write-up of all of this, in the template's order, is
[`report/notes.md`](report/notes.md).

### Principal component analysis before a simple classifier

`analysis/pca_classifiers.py`: TF-IDF vectors of the headlines (296,710 word and bigram features)
reduced with TruncatedSVD, and the frozen BERT-base vectors (768 dimensions) reduced with PCA,
each then classified by logistic regression or a perceptron.

| Features | Kept dimensions | Logistic regression | Perceptron |
|---|---|---|---|
| TF-IDF | none | 0.8465 | 0.8131 |
| TF-IDF | 64 | 0.7620 | 0.6272 |
| TF-IDF | 128 | 0.7715 | 0.6706 |
| TF-IDF | 256 | 0.7829 | 0.6999 |
| TF-IDF | 512 | 0.7989 | 0.6949 |
| BERT frozen | none | 0.8365 | |
| BERT frozen | 64 | 0.7961 | 0.6772 |
| BERT frozen | 128 | 0.8084 | 0.7050 |
| BERT frozen | 256 | 0.8268 | 0.7295 |

Reducing first costs accuracy at every size. Even 512 components keep only 13.7% of the TF-IDF
variance: in text the variance is spread over a very large number of directions, and the
directions of most variance are not the ones that tell the outlets apart. The fit takes under a
second either way, so there is no speed to gain, and the regularization strength made no
difference (0.0001). The perceptron stays below logistic regression throughout.

`--half` on `nlp/export.py` stores the weights in float16: half the upload size and the same score
(BERT-base 0.9172 either way, 218 MB instead of 436 MB).

On the leaderboard (Dec 4) the float16 BERT-base scored 0.9502 on `url_val16k` at 6.2 ms per link,
against 0.755 for the course baseline. The hidden set runs about 3 points above our validation set
for both models (0.7234 and 0.9172 here), which suggests it is a little easier for both rather than
measuring something else. Models are still chosen on the validation set.

The ensemble did not carry over: on Dec 5 it scored 0.9441 there at 7.9 ms per link, 0.6 points
below BERT-base alone, although it is 0.5 points above it on our validation set. ELECTRA-small
must be weaker on the hidden set's mix of links than on 2026 links, so the validation set does not
rank every pair of models the way the hidden set does. The leaderboard keeps a team's best
submission, and the final model is BERT-base: best there, and within noise of the ensemble on
validation.

`--head decision` trains a Jev-style variant on the same encoder: the headline is read together
with a yes/no, a multiple-choice and an ordered question, and one head per question type scores
every candidate without generating text. It is the same encoder with a different head, not a
different model family. After two epochs it scored 0.9071 against 0.9111 for the plain head on the
same ELECTRA-small encoder, and 0.9097 against 0.9143 after three. On BERT-base it is the same:
0.9130 after three epochs against 0.9150 for the plain head after three and 0.9172 after two. Its
longer input (question plus headline) costs about 1.5 times the inference time on ELECTRA-small
and close to double on BERT-base (5.3 against 2.9 ms per link), and it does not help the ensemble
either: BERT-base with both heads together scores 0.9193, below BERT-base with ELECTRA-small. On
this task the typed heads do not beat a single linear layer, on either encoder.

`--from-scratch` trains without pretrained weights, which the assignment does not require:
embeddings included, everything is learned from the training table, with the same tokenizer and
vocabulary as the fine-tuned models and nothing downloaded. `--head cnn` is then a text CNN (filters
two to five tokens wide over learned embeddings, Kim 2014) and `--head cls` a small transformer
encoder (4 layers, 256 wide). Both show what pretraining buys on this task; the CNN also adds an
architecture that is not a transformer. Their learning rate is chosen on the validation set among
three values before the full run.

`nlp/validation_predictions.py` stores each model's P(NBC) for every validation link and reports
what averaging several models would score; `nlp/export.py` given several runs then builds exactly
that as one `Model` (the leaderboard allows an ensemble inside one class): one vocabulary, one
`model.pt`, the mean of the members' class probabilities. `nlp/error_analysis.py` breaks one
model's errors down by headline length, month and section.

## Collecting more training links

`data/url_train.csv` has 4,800 labeled links. We add more by reading each site's public
XML sitemaps (the doc requires scraping extra links, §4.3). Scraped data goes in `scraped/`,
which is git-ignored; rerun the commands below to rebuild it.

```bash
python3 scraping/scrape_links.py --site fox --since 2014-01-01 --output scraped/fox_links_all.csv
python3 scraping/scrape_links.py --site nbc --since 2014-01-01 --output scraped/nbc_links_all.csv
python3 data_prep/build.py     # -> processed/*.csv and data_prep/REPORT.md
```

`--year 2026` is shorthand for one calendar year. `--list-sitemaps` previews which sitemaps
would be fetched without writing any links. `scraping/merge_dataset.py` is the earlier merge of
the links into one class-balanced file and is kept for reference; the shared dataset comes from
`data_prep/build.py`, which keeps every row and leaves class balance to the models.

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
4. **Building the dataset** (`data_prep/build.py`; every step with its reason in
   [`data_prep/README.md`](data_prep/README.md)). Normalize to `https://www.<host>/<path>` (no
   query string or trailing slash), label from the host, and reduce each link to its headline the
   way the leaderboard does. Scrape dates split the links by year: 2026 is the validation set,
   2023-2025 train together with `url_train.csv`, and older links form a separate extended set.
   Links that copy a `url_train.csv` link are dropped (`url_train.csv` rows take priority), and so
   are training headlines that also occur in the validation set. Every other row is kept;
   sections that do not occur in `url_train.csv` (e.g. Fox `outkick-sports`) are flagged rather
   than dropped.

### Snapshot of the 2026-10-28 scrape

Figures for an earlier build (2023 onward) that merged everything into one class-balanced file
with `merge_dataset.py`. Current counts are in [`data_prep/REPORT.md`](data_prep/REPORT.md).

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
