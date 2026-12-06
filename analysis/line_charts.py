"""Line charts of our models' metrics across iterations, including the baseline (spec 4.1).

Reads results/models.jsonl, where analysis/record_result.py puts every score
from the official local evaluator on the 2026 validation links, and writes
analysis/line_charts.png: validation accuracy by iteration (one line per model
family) and inference time per example. Each point carries the number of its
model, and the models are listed under the charts with score and time, so the
charts stay readable as models are added. Only models with a clean validation
score belong in the file (see data_prep/README.md, "Contamination").

Run from the repo root:  python3 analysis/line_charts.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: write PNG, don't open a window
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results/models.jsonl"
OUT_PNG = REPO_ROOT / "analysis/line_charts.png"
COLORS = {"baseline": "tab:red", "classical": "tab:orange", "neural": "tab:green", "transformer": "tab:blue"}
LIST_COLUMNS_AFTER = 14  # models listed in one column up to this many, in two beyond


def main() -> None:
    records = [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]
    if not records:
        raise SystemExit(f"No records in {RESULTS}; score a model with analysis/record_result.py first.")
    # Iteration number = position in the file, which record_result.py appends to in time order.
    for i, record in enumerate(records):
        record["iteration"] = i + 1

    fig, (left, right) = plt.subplots(1, 2, figsize=(17, 8.5))
    for ax, key, title, ylabel in ((left, "accuracy", "Validation accuracy by iteration", "accuracy on 2026 links"),
                                   (right, "avg_infer_ms", "Inference time per example (log scale)", "ms per example")):
        for family in sorted({r["family"] for r in records}):
            points = [r for r in records if r["family"] == family]
            color = COLORS.get(family, "tab:purple")
            ax.plot([r["iteration"] for r in points], [r[key] for r in points], marker="o", color=color, label=family)
            for r in points:  # the number names the model in the list under the charts
                ax.annotate(str(r["iteration"]), (r["iteration"], r[key]), textcoords="offset points",
                            xytext=(0, -13), ha="center", fontsize=7.5, color=color)
        ax.set_xticks([r["iteration"] for r in records])
        ax.set_xlim(0.5, len(records) + 0.5)
        ax.set_xlabel("model iteration (order recorded in results/models.jsonl)")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        if key == "avg_infer_ms":
            ax.set_yscale("log")
            limit = 7 * 60 * 1000 / 8000
            ax.axhline(limit, color="tab:red", linestyle="--", linewidth=1)
            ax.annotate("leaderboard limit for 8,000 links (7 min)", (records[0]["iteration"], limit),
                        textcoords="offset points", xytext=(4, 4), fontsize=8, color="tab:red")
        else:
            low, high = min(r["accuracy"] for r in records), max(r["accuracy"] for r in records)
            ax.set_ylim(low - 0.02, high + 0.02)
    handles, labels = left.get_legend_handles_labels()
    left.legend(handles, labels, loc="lower right", frameon=True, title="model family")

    lines = [f"{r['iteration']:>2}  {r['name']:<48} {r['accuracy']:.4f}   {r['avg_infer_ms']:.3g} ms" for r in records]
    width = max(len(line) for line in lines)
    if len(lines) > LIST_COLUMNS_AFTER:
        half = (len(lines) + 1) // 2
        lines = [f"{a:<{width}}   {b}" for a, b in zip(lines[:half], lines[half:] + [""] * half)]
    header = f"{'no':>2}  {'model, in order recorded':<48} {'accuracy':<7}  ms per link"
    fig.text(0.03, 0.015, header + "\n" + "\n".join(lines), family="monospace", fontsize=8.5, va="bottom")

    # Models scored on a rebuild of the validation table have a slightly different count (see the README).
    sizes = " or ".join(f"{size:,}" for size in sorted({int(r["num_examples"]) for r in records}, reverse=True))
    fig.suptitle(f"CIS 5190 Project B: {len(records)} model iterations, scored on {sizes} "
                 "unseen 2026 links. The number on each point names the model in the list below.")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.90, bottom=0.47)
    fig.savefig(OUT_PNG, dpi=150)
    print(f"wrote {OUT_PNG.relative_to(REPO_ROOT)} with {len(records)} points: " + ", ".join(r["name"] for r in records))


if __name__ == "__main__":
    main()
