# AGENTS.md

Guidance for AI coding agents (and teammates) working in this repository.

## Project

- **Course:** CIS 4190/5190 — Applied Machine Learning, University of Pennsylvania, Fall 2026 (instructor: Dinesh Jayaraman)
- **Track:** Project B — **News Source Classification** (NLP): classify news headlines by source (**Fox vs. NBC**)
- **Team:** 3 members — Andrea Causio (`causius`), `ng8165`, `spchalla`
- **Stack:** Python + PyTorch. Submissions are evaluated on CPU, so keep inference lightweight (no GPU-only ops in the eval path).

## Deadlines (ET)

| Date | What |
|---|---|
| **Oct 31, 11:59 PM** | Team formation + track selection on Gradescope (one member submits; enter 6-digit Group ID; then add teammates via "View or edit group") — *and* first leaderboard submission |
| Nov 10, 7:59 PM | Homework 3 (written + coding), late Nov 12 |
| Dec 7, 11:59 PM | Deep Dive (optional extra credit), submissions + consent form |

## Assignment requirements

Distilled from the staff Ed announcements ([Final Project](https://edstem.org/us/courses/102727/discussion/8397187), [Project Leaderboards are Live!](https://edstem.org/us/courses/102727/discussion/8443846)):

1. **Teams of exactly 3 students** (the earlier "2–3" wording was corrected), one of two tracks: Project A (Image2GPS) or Project B (News Source Classification — ours).
2. **Data:** starter file `url_train.csv` has ~4,800 labeled Fox/NBC article links. **Scraping additional Fox/NBC article links is a required part of data collection** (project doc §4.3) — describe the collection methodology in the report. Be polite: add a pause between requests so the sites don't block you.
3. **Train/test distribution parity (important):** test inputs are the **headline portion of each URL only** — the site name, section path, and any word containing a digit (e.g. article IDs) are removed (§2.3.2). Preprocess training/scraped links the same way. (Open question whether in-headline numbers like "2024" are also stripped — see [clarification thread](https://edstem.org/us/courses/102727/discussion/8448298), no staff answer yet.)
4. **Deliverable:** a PyTorch model submitted to the leaderboard as three files — model state dict (`.pt`/`.pth`), `model.py` (model class definition), and `preprocess.py`.
5. **Evaluation:** accuracy, computed on the eval sets `url_val` (1,200 examples) and `url_val16k` (8,000 examples). Submissions run on **CPU with a 7-minute limit**. A **Baseline** entry exists on the leaderboard; **beating it is required for the benchmark part of the grade.** As of Oct 27 the baseline scores **0.9325** on `url_val` and **0.755** on `url_val16k`; current student leaders are at ~0.86 on `url_val16k`.
6. **Submission identity:** always use the team's 6-digit Group ID plus a display alias. Failed runs show an error reason; past submissions appear under the Submission Status tab.
7. **Test locally first:** the project folder ships a local evaluator — run it before uploading.
8. **Report:** written in LaTeX from the course [`Template.tex`](https://static.us.edusercontent.com/files/fJCWmF3pRd9KnRRWJwfu63hq), including the required AI-use disclosure per course policy.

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
- **Team information form:** [Template.tex](https://static.us.edusercontent.com/files/fJCWmF3pRd9KnRRWJwfu63hq)

## Open items

- [ ] Submit **Final Project (Team Formation + Track Selection)** on Gradescope before Oct 31 and pick the News Source Classification track.
- [ ] Obtain the official **project doc** (referenced as §1.2, §2.3.2, §3.3.1, §4.3) and the starter **project folder** (`url_train.csv`, local evaluator). These are distributed outside Ed (email/Drive) — as of Oct 27 they are not linked from Ed, Canvas files, or the course website. Get the latest version (they were revised after initial release) and commit the code here; keep large raw data files out of git.
- [ ] Agree on a 6-digit Group ID and leaderboard alias once the team registers.
- [ ] Resolve the open preprocessing question (are digits inside real headlines stripped from test data?) — watch the Ed thread.

## Repo conventions

- `main` is the working branch; push here directly or via short-lived branches + PRs.
- Python environment: Python 3.11+; keep dependencies in `requirements.txt`.
- Don't commit model checkpoints, datasets, or scraped caches — use `.gitignore` and document download/scraping steps in the README instead.
- Every scraped-data addition should be reproducible: keep the scraper + the link list in-repo (the report must describe the collection methodology).
