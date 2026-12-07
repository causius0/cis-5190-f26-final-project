# AGENTS.md

Guidance for AI coding agents (and teammates) working in this repository.

**Progress log:** before you finish, append a one-liner to [`progress.md`](progress.md) — date, name, time, last thing you did. Log it under the name of the team member you are working for (`Andrea` when unspecified), never under the agent's own name: the work is theirs and they are accountable for it.

## Project

- **Course:** CIS 4190/5190 — Applied Machine Learning, University of Pennsylvania, Fall 2026 (instructor: Dinesh Jayaraman)
- **Track:** Project B — **News Source Classification** (NLP): classify news headlines by source (**Fox vs. NBC**)
- **Team:** 3 members — Andrea Causio (`causius`), `ng8165`, `spchalla`
- **Stack:** Python + PyTorch. Submissions are evaluated on CPU, so keep inference lightweight (no GPU-only ops in the eval path).

**The official spec is studied and summarized below.** Source PDF: `~/Desktop/cis5190/CIS_5190___2026_Fall_Written_Homeworks_modified.pdf` (misleading filename — it is the 18-page Final Project document, released Oct 13, 2026; also attached to the Ed Final Project announcement).

## Deadlines (ET)

| Date | What |
|---|---|
| Oct 22 | Leaderboards opened |
| Oct 31 | Checkpoint: team formation with Group ID `423273` and one leaderboard submission (done) |
| **Dec 8, 7:59 PM** | **Final submission**, on a separate Gradescope assignment, one per team: the report, the video as an uploaded file, the code as a zip or a GitHub link in the report, the Hugging Face dataset link in the report. The final model must be on the leaderboard. |

## The official I/O contract (spec §2 — build to this from day one)

Backend environment: `numpy`, `pandas`, `torch==2.9.1`, `torchvision`, `scikit-learn`, `opencv-python` — **CPU only, 7 minutes total inference**. Nothing else without an approved Ed post.

`preprocess.py` must expose:
```python
def prepare_data(csv_path: str) -> (X, y)
```
- Test CSV has a single `url` column containing **headline slugs only** (site, section, and any word containing a digit removed, e.g. `/some-headline`).
- **One output per input row, same order** — never filter/drop/reorder rows inside `prepare_data` (returns-fewer-rows = submission fails). Clean training data separately.
- `y` may be empty on test; backend ignores it.

`model.py` must provide either `get_model()` or a class named `Model` or `NewsClassifier`, instantiable **without arguments**. Backend calls `model.predict(batch)` if present, else `model(batch)` (argmax fallback over last dim). `model.pt`/`.pth` is loaded as a **state dict** on CPU — checkpoint keys must match parameter names.

Ensembles are allowed but must live inside the one `Model` class so all weights save into a single `model.pt`. Don't game the leaderboard — TAs review source.

## Scoring

- Metric: **accuracy** on a hidden Fox/NBC headline test set. About 15% of the grade is for beating the **baseline** entry (the small neural network in the News project folder): 0.755 on `url_val16k` (8,000 links). The team's entry is BERT-base at **0.9502** (Group ID `423273`, alias `Forza Bari`); the leaderboard keeps a team's best score. The rest of the grade comes from the Dec 8 Gradescope submission.
- Models are chosen on the 2026 validation links, never on leaderboard scores (see "Repo conventions").

## All Dec 8 deliverables (spec §1.6–1.7 and the Ed FAQ thread)

1. Best model on the leaderboard: done, `submission/bert-base-uncased-half/` (`model.py`, `preprocess.py`, `model.pt`, 218 MB in float16).
2. **5-page written report** on the LaTeX template attached to the Ed FAQ thread (`cis 519:419-project-report-template.tex`; its sections are introduction, core components, exploratory components and team contributions). The main body is at most 5 pages; figures and tables count, references do not; an appendix is allowed, but the graders read the main body. It must cover data collection, cleaning and splitting, the model design iterations, the evaluation protocol and results, **each member's contributions**, and exploratory component(s) (code, technique, analysis, teaching, application, datasets, comparison: a few, not all).
3. **Video, 10 minutes at most**, every member presents a part, uploaded as a file to Gradescope (not a link). It shows the problem, the data collection and cleaning, the final model and its leaderboard result, an exploratory component, and predictions on a few example inputs.
4. **Full code** as a zip for Gradescope. The repository stays private, so the report carries no GitHub link. Build the zip from the repository root after the last commit. It leaves out the course's baseline weights, the November link file, this file and `progress.md`, which stay in the repository only (56 files, 1.1 MB on Dec 6):

   ```bash
   git archive --format=zip -9 -o ~/Desktop/cis5190-project-code.zip HEAD -- ':(exclude)baseline/model.pt' ':!data/url_train_combined.csv' ':!AGENTS.md' ':!progress.md'
   ```
5. **Dataset** as a Hugging Face Dataset with its link in the report: done and public, `causius0/cis5190-fox-nbc-headlines`.
6. Spec §4.1 asks for the models' metrics in line charts, the baseline included. The team's chart is `analysis/model_chart_main.png`, one bar per model sorted by score, because a line through the models in iteration order reads as a progression that did not happen; `analysis/model_chart.png` adds the hyperparameter variants.

## Writing the report: where everything is

- **Start with [`report/notes.md`](report/notes.md).** It holds the rules above and all the material in the template's order: data collection; the data processing of Andrea, Nelson and Siri step by step; the split and the no-contamination rule; the model iterations; the evaluation protocol and the leaderboard; eleven candidate exploratory components; hyperparameters; each member's contributions; assets. Every number names the file it comes from.
- **[`report/model_table.md`](report/model_table.md)** is the table of every model: accuracy, per-outlet recall, time per link and parameters for all 30 models scored through the official evaluator, sorted by accuracy and carrying no names (who tried what is in the contributions section of the notes only); every classical configuration; every training run with its searches. `analysis/model_comparison.py` writes it and the charts from the results files. Do not edit it by hand.
- **Results files:** `results/models.jsonl` (the official evaluator on the 2026 validation links), `results/finetune.jsonl` (each training run and each classical model), `results/logistic_regression_siri.txt` (the output of Siri's script under her own split), `results/val_probs/` (saved validation probabilities, not in git).
- **Teammates' write-ups:** the README sections "MLP and recurrent networks" and `notebooks/neural_networks.ipynb` (Nelson); the README section "Logistic regression track", `analysis/logistic_regression.py` and the four `analysis/logistic_*.png` figures (Siri).
- **Each member's paragraph** is theirs to write. The notes list what each one did, from the git history.
- A number that is in none of these files does not go into the report.

## Project B requirements

1. Teams of exactly 3 students, one of two tracks (ours: B). **Group ID = random 6-digit number** — generate it, don't hand-pick: `python -c "import random; print(random.randint(100000, 999999))"`. Same ID on Gradescope and every leaderboard submission.
2. **Scraping extra Fox/NBC article links is required** (§4.3) — describe methodology in the report. Use `requests` + `BeautifulSoup`; pause between requests.
3. Test inputs are headline-only (§2.3.2); train on full links reduced the same way so training matches test.
4. The starter folder ships `url_train.csv` (4,800 links), a baseline small NN, and **`eval_project_b.py`** — a local evaluator mirroring the backend. Run it before every submission.

## Key references

- **Ed Discussion (course 102727):** https://edstem.org/us/courses/102727/discussion
  - [Final Project announcement](https://edstem.org/us/courses/102727/discussion/8397187) — teams, tracks, Gradescope deadline
  - [Project Leaderboards are Live!](https://edstem.org/us/courses/102727/discussion/8443846) — submission mechanics, data-collection tips, doc updates
  - [Project B: Digit Removal Clarification](https://edstem.org/us/courses/102727/discussion/8448298)
  - [Project Team Megathread](https://edstem.org/us/courses/102727/discussion/8402714)
- **Leaderboard (Project B):** https://huggingface.co/spaces/cis5190-fall26/NewsHeadlineClassifier
- **Course website:** https://www.engineering.upenn.edu/~cis5190/fall2026/index.html (syllabus, schedule, lecture slides `docs_f26/L*.pdf`)
- **Canvas:** https://canvas.upenn.edu/courses/1949819 (recordings under Class Recordings)
- **Gradescope:** https://www.gradescope.com/courses/1365966 (homeworks + final project submissions)
- **News project folder (starter, Project B):** https://drive.google.com/drive/folders/1CrpTTqGcI4T7lcrDCsgp_vbw4LAKmNJB — contains `url_train.csv`, `tested baseline/`, `eval_project_b.py`, `model_template.py`, `preprocess_template.py` (links extracted from the spec PDF; Project A's folder is `1xo0Q1SnaX15VqLNL5hyMOs1BscNqIDjO`)
- **Team information form:** [Template.tex](https://static.us.edusercontent.com/files/fJCWmF3pRd9KnRRWJwfu63hq)

## Repo conventions

- `main` is the working branch; push here directly or via short-lived branches + PRs.
- Python 3.11+; mirror the backend env (`torch==2.9.1`); keep `requirements.txt` in sync.
- Don't commit model checkpoints, datasets, or scraped caches — use `.gitignore`; keep the scraper + link lists in-repo so data collection is reproducible (the report must describe it).
- Any submission artifact must pass `eval_project_b.py` locally before upload.
- Train from the shared tables (`from data_prep import load_split`), not from a hand-merged CSV. New 2026 scrapes go to the validation set by way of `python3 data_prep/build.py --scraped …`.
- No contamination. Never train on `scraped_val.csv`, and choose models on the validation set rather than on leaderboard scores (see `data_prep/README.md`, "Contamination").
