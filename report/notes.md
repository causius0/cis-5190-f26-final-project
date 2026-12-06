# Notes for the report

Everything the report needs, in the order of the template (data, models, evaluation, exploratory
component, contributions), each item with where it comes from. Numbers are on the 72,422 scraped
2026 validation links unless marked otherwise. The README has the fuller write-up of each part.

## 1. Data collection

- **Provided:** `url_train.csv`, 4,800 links (2,372 Fox, 2,428 NBC).
- **Scraped:** the public XML sitemaps that each site lists in its `robots.txt`; one request
  returns up to 5,000 links with their last-modified date, and no article page is downloaded.
  Requests are checked against `robots.txt`, spaced at least 2 s apart and cached. Result:
  1,559,347 Fox links and 458,161 NBC links from 2014 on. (`scraping/scrape_links.py`,
  `README.md`, "Collecting more training links")
- **Why these two sources:** the task is to classify the link, and the test links are reduced to
  their headline words, so links alone are training data; headlines are never fetched.
- **On the Hub:** the dataset with a card describing all of it:
  `causius0/cis5190-fox-nbc-headlines` (private for now; 810 MB).

## 2. Cleaning and preprocessing

- **Label:** from the host (`foxnews.com` = FoxNews, `nbcnews.com` = NBC).
- **Headline:** exactly the leaderboard's rule: last path segment, file extension removed,
  percent-decoded, split on `-` and `_`, words containing a digit dropped. Our version was checked
  against the official code on 2,016,945 headlines: 0 mismatches. The check caught a bug in the
  submitted `src/preprocess.py`, which cut headlines at a dot ("u.s. and china strike ..." became
  "u.s"); fixed. (`data_prep/links.py`, `data_prep/build.py --parity-sample 0`)
- **Removed:** scraped copies of provided links (4,015 training, 25 validation, 310 extended),
  links from sitemaps that list no articles (563 NBC hub pages), headlines that also occur in the
  validation set (1,328 training, 354 extended), and empty headlines from old URL formats
  (16,729, extended only). Every other row is kept. (`data_prep/REPORT.md`)
- **Headline length:** Fox mean 10.7 words, NBC 7.6 in the provided links; as WordPiece tokens the
  median is 13 and the 99th percentile 22, so a maximum length of 48 never truncates.
  (`nlp/verify.py`)

## 3. Splitting, and the no-contamination rule

| Table | Rows | Fox | NBC | Years |
|---|---|---|---|---|
| provided (`original.csv`) | 4,800 | 2,372 | 2,428 | 2023–2026 |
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
- **No contamination:** never train on 2026 links; choose models on the validation set, not on
  leaderboard scores. Adding 90% of the 2026 links to training would raise the probe from 0.847 to
  0.878, which is why the rule matters. The starter `src/model.pt` had been trained on 2026 links
  (0.950 on links it had seen, 0.798 on unseen ones) and is excluded. (`data_prep/README.md`,
  "Contamination")

## 4. Model design iterations

In order, with validation accuracy; all through the official evaluator (`results/models.jsonl`):

| # | Model | Accuracy | ms per link | Parameters | Note |
|---|---|---|---|---|---|
| 1 | Course baseline | 0.7234 | 0.008 | | |
| 2 | BERT-base, 2 epochs | 0.9172 | 2.9 | 109M | fine-tuned, plain head |
| 3 | ELECTRA-small, 2 epochs | 0.9111 | 0.55 | 13.5M | |
| 4 | DistilBERT, 2 epochs | 0.9131 | 1.5 | 66M | |
| 5 | ELECTRA-small, Jev-style heads, 2 epochs | 0.9071 | 0.83 | 13.5M | three typed questions |
| 6 | Ensemble of 2, 3 and 4 | 0.9199 | 4.7 | | mean of class probabilities |
| 7–10 | The four models at 3 epochs | 0.9143 / 0.9150 / 0.9133 / 0.9097 | | | best checkpoint always before the end |
| 11 | Ensemble: BERT-base + ELECTRA-small (3 epochs) | 0.9222 | 3.3 | 123M | best on validation |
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

Models 25–30 were scored on the validation table rebuilt on Dec 5 from the scraper's output (72,391
links against 72,422; the course baseline scores 0.7234 on both). Their learning-rate searches, and
a 768-wide from-scratch MLP as a control (0.8507), are in `results/finetune.jsonl` and
`nlp/HYPERPARAMETERS.md`.

Not exported, validation only (`results/finetune.jsonl`): frozen BERT-base vectors with a logistic
regression, 0.8370; PCA before logistic regression or a perceptron (section 6, item 8).

The chart for the report is `analysis/line_charts.png`: accuracy and inference time for all 30
recorded models, the baseline included, in iteration order.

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

  Baseline 0.755; the team's entry is the BERT-base one, 10th of 44; the top entry is 0.9988.
- **Reading the leaderboard against validation:** the hidden set is about 3 points above our
  validation set for the course baseline (0.755 against 0.7234) and for BERT-base (0.9502 against
  0.9172). The ensemble goes the other way: 0.5 points above BERT-base on validation, 0.6 below
  it on the hidden set. So ELECTRA-small is weaker on the hidden set's mix of links, and the
  validation set does not rank every pair of models as the hidden set does.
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
   outlets. (`analysis/pca_classifiers.py`, README, "Principal component analysis")

## 7. Hyperparameters and why

`nlp/HYPERPARAMETERS.md`: a table per setting (learning rate, optimizer, weight decay, schedule,
gradient clipping, batch size, epochs, dropout, maximum length, class weights, seed; and the
from-scratch models) with the value, the reason and the arXiv source with section, plus the list
of references. The results of every search are at its end.

## 8. Per-member contributions

From the git history; each member should write their own paragraph.

- **Andrea Causio:** the shared dataset (`data_prep/`), the split and the no-contamination rule,
  the whole `nlp/` track (transformers, text CNN, Jev-style head, ensembles, from-scratch and
  frozen-embedding comparisons), the analysis scripts, the chart, the Hugging Face dataset, the
  leaderboard submissions, and `nlp/HYPERPARAMETERS.md`.
- **Nelson Gou:** the robots.txt-aware sitemap scraper (`scraping/scrape_links.py`, merged Nov 5)
  and the earlier merged dataset (`scraping/merge_dataset.py`); the neural-network track: the MLP
  (with and without hashed bigrams) and the bidirectional LSTM/GRU (`MlpClassifier`,
  `RnnClassifier`), their learning-rate searches, the BERT word-piece-embedding variants with a
  width control, the word-order analysis, and `notebooks/neural_networks.ipynb`.
- **Siri Challa:** the cleaned text variant of the baseline preprocessing (`clean_data`, merged
  Dec 4); the logistic-regression track.

## 9. Assets for the Dec 8 submission

- **Model:** `submission/bert-base-uncased-half/` (passes `eval_project_b.py` at 0.9172).
- **Chart:** `analysis/line_charts.png`.
- **Notebook:** `notebooks/neural_networks.ipynb`, the MLP and recurrent models step by step (runs
  locally or on Colab).
- **Dataset:** `causius0/cis5190-fox-nbc-headlines` on the Hub; must be readable by the graders
  when the report links to it.
- **Code:** this repository; `requirements-nlp.txt` for the NLP track, torch 2.9.1 as on the
  backend.
- **Every number:** `results/finetune.jsonl` (each training run), `results/models.jsonl` (each
  model through the official evaluator), `progress.md` (what happened when).

## 10. Still open

- Whether AI-generated training data is acceptable: the assignment text does not say; waiting for
  the course staff before anything is trained on it.
- Report text and the video, in which every member presents.
- Siri's results and paragraph; Nelson's paragraph in Nelson's own words (the results are in).
- The dataset is private on the Hub; it has to be readable by the graders when the report links
  to it.
