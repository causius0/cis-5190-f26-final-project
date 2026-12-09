"""Every model's validation metrics as a line chart (the report's Figure 1).

The spec asks for "one or several line charts of your models' metrics, including metrics of the
baseline model" to show the improvement. The x-axis holds the models of
analysis/model_chart_main.png (the hyperparameter variants left out), sorted by validation
accuracy from the course baseline on the left to the best model on the right; the lines are
accuracy, Fox recall and NBC recall. The order is a ranking, not the order the models were built.

Accuracy comes from results/models.jsonl (each model through the official evaluator) and, for the
classical models, results/finetune.jsonl. The per-outlet recalls come from report/model_table.md,
which analysis/model_comparison.py writes from the saved validation probabilities; where the table
has none, from the model's training run in results/finetune.jsonl when that run's best checkpoint
scores the same accuracy as the exported model (it is then the same model on the same links).

Run from the repo root:  .venv/bin/python analysis/model_line_chart.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: write PNG, don't open a window
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
from model_comparison import IN_CHART, LABELS, MODELS, RUNS, TABLE, classical_models, load, run_name, variant

CHART = REPO_ROOT / "analysis/model_line_chart.png"
FULL_VALIDATION = 72_422
SHORT = {  # x-axis labels short enough to read at an angle
    "TF-IDF + logistic regression": "TF-IDF + log. reg.",
    "TF-IDF + logistic regression, filtered terms": "TF-IDF, filtered terms + log. reg.",
    "TF-IDF, 512 dims + logistic regression": "TF-IDF, 512 dims + log. reg.",
    "TF-IDF + perceptron": "TF-IDF + perceptron",
    "Frozen BERT-base + logistic regression": "Frozen BERT-base + log. reg.",
    "Frozen BERT-base, 256 dims + logistic regression": "Frozen BERT-base, 256 dims + log. reg.",
}
LABELLED = {"Course baseline", "TF-IDF + logistic regression", "BiLSTM (from scratch)", "BERT-base",
            "Ensemble: BERT-base + ELECTRA-small"}  # accuracy printed beside these points only
FINAL = "BERT-base"  # the submitted model
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e9e9e9"


def recall(cell: str) -> float:
    return float("nan") if cell.strip() in ("—", "-", "") else float(cell)


def table_recalls() -> tuple[dict, dict]:
    """Fox and NBC recall per model (section 1) and per classical configuration (section 2)."""
    models, classical, section = {}, {}, 0
    for line in TABLE.read_text().splitlines():
        if line.startswith("## "):
            section = int(line[3])
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not line.startswith("|") or cells[0] in ("#", "Features") or set(cells[0]) <= set("-"):
            continue
        if section == 1:
            models[cells[1]] = (recall(cells[4]), recall(cells[5]))
        elif section == 2:
            classical[(cells[0], cells[1], cells[2])] = (recall(cells[5]), recall(cells[6]))
    return models, classical


def rows() -> list[dict]:
    """The models of analysis/model_chart_main.png with accuracy and recalls, worst first."""
    scored = {record["name"]: record for record in load(MODELS)}  # the last record of a name wins
    runs = {run["name"]: run for run in load(RUNS)}
    from_table, classical_table = table_recalls()
    out = []
    for record in scored.values():
        if variant(record["name"]):
            continue
        fox, nbc = from_table.get(record["name"], (float("nan"), float("nan")))
        run = runs.get(run_name(record["weights"].split("/")[-2]))
        if np.isnan(fox) and run and run.get("fox_recall") is not None and abs(run["accuracy"] - record["accuracy"]) < 0.001:
            fox, nbc = run["fox_recall"], run["nbc_recall"]
        rebuilt = int(record.get("num_examples") or FULL_VALIDATION) != FULL_VALIDATION
        out.append({"name": record["name"], "accuracy": record["accuracy"], "fox": fox, "nbc": nbc, "rebuilt": rebuilt})
    classical = {(r["features"], r["reduction"], r["classifier"]): r for r in classical_models(load(RUNS))}
    for features, reduction, classifier, label in IN_CHART:
        match = classical.get((features, reduction, classifier))
        if match is None:
            print(f"warning: no record for {label}", file=sys.stderr)
            continue
        table_features = "TF-IDF, filtered terms" if features == "TF-IDF (Siri's settings)" else features
        fox, nbc = classical_table.get((table_features, reduction, classifier), (float("nan"), float("nan")))
        out.append({"name": label, "accuracy": match["accuracy"], "fox": fox, "nbc": nbc, "rebuilt": False})
    return sorted(out, key=lambda r: r["accuracy"])


def draw(models: list[dict], path: Path) -> None:
    x = np.arange(len(models))
    accuracy = np.array([m["accuracy"] for m in models])
    fig, ax = plt.subplots(figsize=(7.2, 4.3))  # about the printed size, so the fonts print at their size
    lines = [("NBC recall", "nbc", AQUA, "s", 1.2), ("Fox recall", "fox", ORANGE, "^", 1.2),
             ("Accuracy", "accuracy", BLUE, "o", 2.0)]
    for label, key, color, marker, width in lines:
        ax.plot(x, [m[key] for m in models], color=color, linewidth=width, marker=marker,
                markersize=5.5 if key == "accuracy" else 4.2, markeredgecolor="white", markeredgewidth=0.9,
                label=label, zorder=4 if key == "accuracy" else 3)
    for xi, m in zip(x, models):
        if m["name"] in LABELLED:
            text = f"{m['accuracy']:.4f}" + ("\nfinal model" if m["name"] == FINAL else "")
            below = xi == 0  # the baseline: no recall lines above it, and the rising line beside it
            ax.annotate(text, (xi, m["accuracy"]), xytext=(0, -9 if below else 9), textcoords="offset points",
                        ha="left" if below else "center", va="top" if below else "bottom", fontsize=6.5,
                        color=INK, linespacing=1.05, fontweight="bold" if m["name"] == FINAL else "normal")
    names = [SHORT.get(m["name"], LABELS.get(m["name"], m["name"])) + (" *" if m["rebuilt"] else "") for m in models]
    ax.set_xticks(x, names, rotation=55, ha="right", rotation_mode="anchor", fontsize=6.3, color=INK)
    ax.set_xlim(-0.6, len(models) - 0.4)
    ax.set_ylim(0.65, 1.0)
    ax.set_ylabel("score on the 2026 validation links", fontsize=7.5, color=MUTED)
    ax.tick_params(axis="y", labelsize=6.8, colors=MUTED, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(name) for name in ("Accuracy", "Fox recall", "NBC recall")]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", ncol=3, frameon=False,
              fontsize=7.2)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main() -> None:
    models = rows()
    draw(models, CHART)
    missing = [m["name"] for m in models if np.isnan(m["fox"])]
    print(f"wrote {CHART.relative_to(REPO_ROOT)} with {len(models)} models; no recalls for: {', '.join(missing) or 'none'}")


if __name__ == "__main__":
    main()
