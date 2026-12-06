"""Every model's metrics in one table and one bar chart.

Reads results/models.jsonl (each model through the official evaluator),
results/finetune.jsonl (each training run, the classical models and the
frozen-vector probes) and the saved validation probabilities, and writes

  report/model_table.md        the table: every model scored through the
                               official evaluator, the classical models, and
                               every training run with its searches
  analysis/model_chart.png     validation accuracy of each model as one bar,
                               sorted by score, with the inference time per
                               link beside it
  analysis/model_chart_main.png  the same chart without the hyperparameter
                               variants of BERT-base and ELECTRA-small

A line drawn through the models in the order they were recorded reads as a
progression; one bar per model, sorted by score, does not.

Run from the repo root:  .venv/bin/python analysis/model_comparison.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: write PNG, don't open a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
MODELS = REPO_ROOT / "results/models.jsonl"
RUNS = REPO_ROOT / "results/finetune.jsonl"
PROBS = REPO_ROOT / "results/val_probs"
TABLE = REPO_ROOT / "report/model_table.md"
CHART = REPO_ROOT / "analysis/model_chart.png"
CHART_MAIN = REPO_ROOT / "analysis/model_chart_main.png"

FULL_VALIDATION = 72_422  # links in the validation table of the Dec 4 build
LIMIT_MS = 7 * 60 * 1000 / 8000  # the leaderboard's 7 minutes, per link
AXIS_START = 0.70  # where the bars begin; the course baseline is the lowest model
CLASSICAL = "TF-IDF or frozen vectors + linear classifier"
GROUPS = {  # kind of model, in legend order
    "course baseline": "dimgray",
    CLASSICAL: "tab:orange",
    "no pretrained weights": "tab:green",
    "pretrained word vectors only": "yellowgreen",
    "fine-tuned transformer": "tab:blue",
    "fine-tuned, Jev-style heads": "tab:cyan",
    "ensemble": "tab:purple",
}
# The models Nelson trained; the records of the official evaluator carry no author.
NELSON = {"MLP (from scratch)", "MLP + bigrams (from scratch)", "BiLSTM (from scratch)", "BiGRU (from scratch)",
          "MLP, BERT embeddings", "BiGRU, BERT embeddings"}
# Chart labels for the models whose record name reads like a BERT: they hold only BERT's word-vector table.
LABELS = {"MLP, BERT embeddings": "MLP on BERT's word vectors", "BiGRU, BERT embeddings": "BiGRU on BERT's word vectors"}
# Members of each exported ensemble, for the per-outlet recall from the saved probabilities.
MEMBERS = {"Ensemble (2-epoch members)": ["bert-base-uncased", "electra-small-discriminator", "distilbert-base-uncased"],
           "Ensemble: BERT-base + ELECTRA-small": ["bert-base-uncased", "electra-small-3ep"]}
# Classical models that stand in the chart; the table has every configuration.
IN_CHART = [("TF-IDF", "none", "logistic regression", "TF-IDF + logistic regression"),
            ("TF-IDF", "none", "perceptron", "TF-IDF + perceptron"),
            ("TF-IDF", "SVD 512", "logistic regression", "TF-IDF, 512 dims + logistic regression"),
            ("BERT frozen", "none", "logistic regression", "Frozen BERT-base + logistic regression"),
            ("BERT frozen", "PCA 256", "logistic regression", "Frozen BERT-base, 256 dims + logistic regression"),
            ("TF-IDF (Siri's settings)", "none", "logistic regression", "TF-IDF + logistic regression, Siri's settings")]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def millions(count) -> str:
    return "—" if count is None else (f"{count / 1e6:.1f}M" if count < 100e6 else f"{count / 1e6:.0f}M")


def milliseconds(value) -> str:
    return "—" if value is None else f"{value:.3g}"


def group(name: str, family: str) -> str:
    """The kind of model, from what the record says it is."""
    if family == "baseline":
        return "course baseline"
    if name.startswith("Ensemble"):
        return "ensemble"
    if "BERT embeddings" in name:
        return "pretrained word vectors only"
    if family == "neural" or "from scratch" in name:
        return "no pretrained weights"
    if "decision heads" in name:
        return "fine-tuned, Jev-style heads"
    return "fine-tuned transformer"


def variant(name: str) -> bool:
    """A second run of BERT-base or ELECTRA-small with one setting changed."""
    return re.search(r", (lr|seed|weight decay|no warm-up|batch)( |$)", name) is not None


def run_name(folder: str) -> str:
    """The training run behind an exported folder (three sweep folders were named after the encoder)."""
    return re.sub(r"^electra-small-discriminator-(lr)", r"electra-small-\1", folder)


def classical_models(runs: list[dict]) -> list[dict]:
    """One row per features, reduction and classifier: its best record by accuracy."""
    rows = {}
    for run in runs:
        if run.get("family") == "embedding probe":  # nlp/frozen_embeddings.py names its one record differently
            run = {**run, "features": "BERT frozen", "reduction": "none", "classifier": "logistic regression"}
        if run.get("family") not in ("classical", "embedding probe"):
            continue
        key = (run["features"], run["reduction"], run["classifier"])
        if key not in rows or run["accuracy"] > rows[key]["accuracy"]:
            rows[key] = run
    return sorted(rows.values(), key=lambda r: -r["accuracy"])


def who(name: str, settings=None) -> str:
    if settings or name.startswith("TF-IDF (Siri"):
        return "Siri"
    if name in NELSON or name.startswith(("mlp-", "bilstm-", "bigru-")):
        return "Nelson"
    return "Andrea"


def exported_parameters(record: dict, runs: list[dict]) -> int:
    """Parameters of the exported weights; for the models trained on another machine, of the run."""
    path = REPO_ROOT / record["weights"]
    if path.is_file():
        import torch
        state = torch.load(path, map_location="cpu", weights_only=True)
        return sum(tensor.numel() for tensor in state.values())
    folder = record["weights"].split("/")[-2]
    return next(run["parameters"] for run in runs if run["name"] == run_name(folder))


def per_outlet(record: dict, y_val: np.ndarray) -> tuple[float, float] | None:
    """Fox and NBC recall from the saved validation probabilities, when every member has them."""
    if record["name"].startswith("Ensemble"):
        names = MEMBERS[record["name"]]
    else:
        names = [run_name(record["weights"].split("/")[-2])]
    paths = [PROBS / f"{name}.npy" for name in names]
    if not all(path.is_file() for path in paths):
        return None
    pred = (np.mean([np.load(path) for path in paths], axis=0) > 0.5).astype(int)
    accuracy = float(np.mean(pred == y_val))
    if abs(accuracy - record["accuracy"]) > 0.001:  # then these are not this model's predictions
        print(f"warning: saved probabilities of {record['name']} score {accuracy:.4f}, the record says "
              f"{record['accuracy']:.4f}; no per-outlet recall for it", file=sys.stderr)
        return None
    return float(np.mean(pred[y_val == 0] == 0)), float(np.mean(pred[y_val == 1] == 1))


def write_table(models: list[dict], classical: list[dict], runs: list[dict], y_val: np.ndarray) -> list[dict]:
    """report/model_table.md; returns the rows of section 1 for the chart."""
    lines = ["# Every model's metrics", "",
             "Written by `analysis/model_comparison.py` from `results/models.jsonl`, `results/finetune.jsonl` and the "
             "saved validation probabilities (`results/val_probs/`); do not edit by hand. Accuracy is on the 2026 "
             f"validation links, which no model trained on. Per-outlet recalls come from the saved probabilities and "
             "are left out (—) where there are none.", ""]
    lines += ["## 1. Every model scored through the official evaluator", "",
              "| # | Model | Kind | By | Accuracy | Fox recall | NBC recall | ms per link | Parameters | Validation links |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for i, record in enumerate(models, 1):
        recalls = per_outlet(record, y_val)
        kind = group(record["name"], record["family"]) + (", one setting changed" if variant(record["name"]) else "")
        row = {**record, "group": group(record["name"], record["family"]), "kind": kind,
               "variant": variant(record["name"]), "parameters": exported_parameters(record, runs),
               "by": "the course" if record["family"] == "baseline" else who(record["name"]), "recall": recalls}
        rows.append(row)
        links = f"{int(record['num_examples']):,}" + ("" if int(record["num_examples"]) == FULL_VALIDATION else " (†)")
        lines.append(f"| {i} | {record['name']} | {kind} | {row['by']} | {record['accuracy']:.4f} | "
                     + (f"{recalls[0]:.3f} | {recalls[1]:.3f} | " if recalls else "— | — | ")
                     + f"{milliseconds(record['avg_infer_ms'])} | {millions(row['parameters'])} | {links} |")
    lines += ["", "† Scored on the validation table rebuilt on Dec 5 from the scraper's output: 72,391 links against "
              "72,422 in the Dec 4 build; the course baseline scores 0.7234 on both (README, \"MLP and recurrent "
              "networks\").", ""]

    lines += ["## 2. Classical models and frozen-vector probes (validation only, not exported)", "",
              "One row per configuration, at the regularization strength that scored best.", "",
              "| Features | Reduction | Classifier | C | Accuracy | Fox recall | NBC recall | Variance kept | By |",
              "|---|---|---|---|---|---|---|---|---|"]
    for run in classical:
        kept = run.get("variance_kept")
        lines.append(f"| {run['features']} | {run['reduction']} | {run['classifier']} | "
                     + ("—" if run.get("C") is None else f"{float(run['C']):g}") + f" | {run['accuracy']:.4f} | "
                     f"{run['fox_recall']:.3f} | {run['nbc_recall']:.3f} | "
                     + ("—" if kept is None else f"{kept:.1%}") + f" | {who('', run.get('settings'))} |")
    lines += ["", "Sources: `analysis/pca_classifiers.py` (TF-IDF with and without SVD, frozen BERT-base vectors with "
              "and without PCA); `nlp/frozen_embeddings.py` (the frozen BERT-base vectors alone); "
              "`analysis/logistic_regression_shared.py` (\"Siri's settings\": the vectorizer and classifier of "
              "`analysis/logistic_regression.py`, on the team's split).", ""]

    lines += ["## 3. Every training run, with the searches", "",
              "Accuracy is the best checkpoint's score on the validation links during training. \"Best at\" is the "
              "training step of that checkpoint, out of the run's total.", "",
              "| Run | By | Pretrained | Head | Epochs | Best at | Learning rate | Parameters | Accuracy | Training time |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for run in runs:
        if run.get("family") not in ("transformer", "neural"):
            continue
        pretrained = run.get("pretrained") or ""
        pretrained = ("none" if "none" in pretrained else pretrained.replace(" (word-piece embeddings only)", " word vectors"))
        lines.append(f"| {run['name']} | {who(run['name'])} | {pretrained} | {run.get('head')} | {run.get('epochs')} | "
                     f"{run.get('best_step'):,} of {run.get('steps'):,} | {run.get('lr'):g} | "
                     f"{millions(run.get('parameters'))} | {run['accuracy']:.4f} | {run.get('seconds', 0) / 60:.0f} min |")
    TABLE.write_text("\n".join(lines) + "\n")
    return rows


def chart_rows(models: list[dict], classical: list[dict]) -> list[dict]:
    """The models of section 1 plus the classical models that stand for the rest."""
    rows = list(models)
    for features, reduction, classifier, label in IN_CHART:
        match = next((r for r in classical if (r["features"], r["reduction"], r["classifier"]) == (features, reduction, classifier)), None)
        if match is None:
            print(f"warning: no record for {label}", file=sys.stderr)
            continue
        rows.append({"name": label, "accuracy": match["accuracy"], "group": CLASSICAL, "variant": False, "rebuilt": False})
    return sorted(rows, key=lambda r: r["accuracy"])


def draw(rows: list[dict], path: Path) -> None:
    """One bar per model (best on top) and, beside it, one marker for its inference time per link."""
    positions = np.arange(len(rows))
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 0.215 * len(rows) + 1.5), sharey=True,
                                      gridspec_kw={"width_ratios": [3.1, 1.3], "wspace": 0.03})
    for y, row in zip(positions, rows):
        color = (*to_rgb(GROUPS[row["group"]]), 0.4 if row["variant"] else 1.0)
        left.barh(y, row["accuracy"] - AXIS_START, left=AXIS_START, height=0.72, color=color)
        left.text(row["accuracy"] + 0.0015, y, f"{row['accuracy']:.4f}" + (" *" if row.get("rebuilt") else ""),
                  va="center", fontsize=7.2)
        if row.get("ms"):
            right.scatter(row["ms"], y, s=26, color=color, zorder=3)
    left.set_yticks(positions, [LABELS.get(row["name"], row["name"]) for row in rows], fontsize=7.8)
    low, high = min(r["accuracy"] for r in rows), max(r["accuracy"] for r in rows)
    left.set_xlim(AXIS_START - 0.002, high + 0.035)
    left.set_ylim(-0.7, len(rows) - 0.3)
    left.set_xlabel(f"validation accuracy (bars start at {AXIS_START:.2f})", fontsize=9)
    left.tick_params(axis="x", labelsize=8)
    left.grid(axis="x", alpha=0.3)
    left.set_axisbelow(True)
    right.set_xscale("log")
    right.set_xlim(0.01, 120)
    right.set_ylim(-0.7, len(rows) - 0.3)
    right.set_xlabel("inference time per link, ms (log scale; lower is faster)", fontsize=9)
    right.tick_params(axis="x", labelsize=8)
    right.grid(axis="x", alpha=0.3)
    right.set_axisbelow(True)
    right.axvline(LIMIT_MS, color="tab:red", linestyle="--", linewidth=1)
    right.text(LIMIT_MS / 1.25, -0.55, "leaderboard limit, 52 ms", color="tab:red", fontsize=7.5, ha="right", rotation=90,
               va="bottom")
    for spine in ("top", "right"):
        left.spines[spine].set_visible(False)
        right.spines[spine].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in GROUPS.values()]
    sizes = sorted({int(r["num_examples"]) for r in rows if r.get("num_examples")}, reverse=True)
    pale = " Pale bars are BERT-base or ELECTRA-small with one setting changed." if any(r["variant"] for r in rows) else ""
    fig.suptitle(f"Validation accuracy of {len(rows)} models, and their inference time", fontsize=11, y=0.998, va="top")
    fig.text(0.5, 0.962, f"Scored on {sizes[0]:,} unseen 2026 links through the official evaluator"
             + (f" (* a rebuilt table of {sizes[1]:,})" if len(sizes) > 1 else "")
             + f". The classical models were scored on the same links but not timed.{pale}", ha="center", fontsize=8)
    fig.legend(handles, GROUPS, loc="upper center", bbox_to_anchor=(0.5, 0.952), ncol=4, fontsize=8, frameon=False,
               handlelength=1.4, columnspacing=1.6)
    fig.subplots_adjust(top=0.895, left=0.215, right=0.985, bottom=0.075)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    from data_prep import load_split, texts_and_labels

    models, runs = load(MODELS), load(RUNS)
    if not models:
        raise SystemExit(f"No records in {MODELS}; score a model with analysis/record_result.py first.")
    y_val = np.array(texts_and_labels(load_split("val"))[1])
    classical = classical_models(runs)
    rows = write_table(models, classical, runs, y_val)

    rows = chart_rows(rows, classical)
    for row in rows:
        row.setdefault("rebuilt", int(row.get("num_examples") or FULL_VALIDATION) != FULL_VALIDATION)
        row.setdefault("ms", row.get("avg_infer_ms"))
    draw(rows, CHART)
    draw([row for row in rows if not row["variant"]], CHART_MAIN)
    print(f"wrote {TABLE.relative_to(REPO_ROOT)}: {len(models)} models through the official evaluator, "
          f"{len(classical)} classical configurations, {sum(r.get('family') in ('transformer', 'neural') for r in runs)} training runs")
    print(f"wrote {CHART.relative_to(REPO_ROOT)} with {len(rows)} models and {CHART_MAIN.relative_to(REPO_ROOT)} with "
          f"{sum(not row['variant'] for row in rows)}")


if __name__ == "__main__":
    main()
