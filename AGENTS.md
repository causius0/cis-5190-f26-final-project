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
| Oct 26 | Leaderboards opened |
| **Oct 31** | **Checkpoint:** (1) team formation + track selection on Gradescope incl. Group ID, (2) ≥1 leaderboard submission |
| Nov 10, 7:59 PM | Homework 3 (written + coding), late Nov 12 |
| Dec 7, 11:59 PM | Deep Dive (optional extra credit) |
| **Dec 8** | **Final submission:** best model on leaderboard + 5-page report + video demo + full code + Hugging Face Dataset link |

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

- Metric: **accuracy** on a hidden Fox/NBC headline test set. Beat the **Baseline** entry (small NN provided in the News project folder) for the ~15% benchmark portion of the grade; measured on `url_val` (1,200) and `url_val16k` (8,000) rows. Baseline as of Oct 27: **0.9325 / 0.755**; top students ~0.86 on `url_val16k`.
- Final grade mostly comes from the Dec 8 Gradescope submission, not the leaderboard position.

## All Dec 8 deliverables (spec §1.6–1.7)

1. Best model on the leaderboard (`model.py`, `preprocess.py`, `model.pt`).
2. **5-page written report** (template attached to Ed): data collection/cleaning/splitting, model design iterations, evaluation protocol and results, **per-member contributions**, plus ≥1 exploratory component (code / technique / analysis / teaching / application / datasets / comparison — pick a few).
3. **Line charts** of model metrics across iterations, **including the baseline** (explicitly required for Project B).
4. **Video demo ≤ 10 min**, every member presents, uploaded as a file to Gradescope (no links).
5. **Full code** (zip or GitHub link — this repo).
6. **Dataset as a Hugging Face Dataset** (provided links + scraped links + any scraped headlines), link in the report.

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

## Open items

- [ ] **Register the team with Group ID `423273`**: one member submits the Gradescope team-formation form (track: News Source Classification + Group ID `423273`), typing teammates' names in the group member selection bar. Due **Oct 31**.
- [ ] Get the **News project folder** (starter `url_train.csv`, baseline NN, `eval_project_b.py`) — linked from the spec as "News project folder"; ask on Ed/staff if the link isn't in the team's possession. Commit code here; keep raw data out of git.
- [ ] Make a first leaderboard submission (Group ID + alias + the three files) before **Oct 31** — baseline checkpoint is explicitly acceptable.
- [ ] Watch the [digit-removal clarification thread](https://edstem.org/us/courses/102727/discussion/8448298); meanwhile train digit-robust (augment with both variants).
- [ ] Decide the exploratory component early (it's a graded report section) — e.g. the scraped-headline linguistic analysis doubles as "datasets" + "analysis".

## Repo conventions

- `main` is the working branch; push here directly or via short-lived branches + PRs.
- Python 3.11+; mirror the backend env (`torch==2.9.1`); keep `requirements.txt` in sync.
- Don't commit model checkpoints, datasets, or scraped caches — use `.gitignore`; keep the scraper + link lists in-repo so data collection is reproducible (the report must describe it).
- Any submission artifact must pass `eval_project_b.py` locally before upload.
- Train from the shared tables (`from data_prep import load_split`), not from a hand-merged CSV. New 2026 scrapes go to the validation set by way of `python3 data_prep/build.py --scraped …`.
- No contamination. Never train on `scraped_val.csv`, and choose models on the validation set rather than on leaderboard scores (see `data_prep/README.md`, "Contamination").
