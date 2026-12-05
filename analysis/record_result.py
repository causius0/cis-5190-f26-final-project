"""Score a leaderboard-style model on the 2026 validation links and append the result to results/models.jsonl.

The report needs line charts of our models' metrics across iterations,
including the baseline model (spec 4.1). This keeps every score in one file:
it runs the official local evaluator (eval_project_b.py) on
processed/scraped_val.csv, i.e. exactly the path the leaderboard takes, and
appends name, accuracy and inference time. results/models.jsonl is what
analysis/line_charts.py draws.

    .venv/bin/python analysis/record_result.py --name "starter NN" --family neural \\
        --model src/model.py --preprocess src/preprocess.py --weights src/model.pt
    .venv/bin/python analysis/record_result.py --name "BERT-base" --family transformer \\
        --model submission/bert-base-uncased/model.py --preprocess submission/bert-base-uncased/preprocess.py \\
        --weights submission/bert-base-uncased/model.pt

A name already in the file is not scored again unless --replace is given; a model
scored again keeps its place in the file.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results/models.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="name shown in the charts")
    ap.add_argument("--family", required=True, help="one line in the charts: classical, neural, transformer, ...")
    ap.add_argument("--model", required=True, help="model.py with a Model or NewsClassifier class or get_model()")
    ap.add_argument("--preprocess", required=True, help="preprocess.py with prepare_data(csv_path)")
    ap.add_argument("--weights", default=None, help="model.pt, if the model has trained weights")
    ap.add_argument("--csv", default=str(REPO_ROOT / "processed/scraped_val.csv"), help="links with the website name")
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--replace", action="store_true", help="score again under a name that is already there, in place")
    args = ap.parse_args()

    known = ([json.loads(line)["name"] for line in args.results.read_text().splitlines() if line.strip()]
             if args.results.is_file() else [])
    if args.name in known and not args.replace:
        raise SystemExit(f"{args.name!r} is already in {args.results.name}; use --replace to score it again.")

    command = [sys.executable, str(REPO_ROOT / "eval_project_b.py"), "--model", args.model,
               "--preprocess", args.preprocess, "--csv", args.csv]
    print(f"$ eval_project_b.py --model {args.model} --preprocess {args.preprocess} --csv {args.csv}"
          + (f" --weights {args.weights}" if args.weights else ""), flush=True)
    run = subprocess.run(command + (["--weights", args.weights] if args.weights else []),
                         capture_output=True, text=True)
    print(run.stdout.strip() or run.stderr.strip())
    numbers = {key: float(value) for key, value in (line.split(": ") for line in run.stdout.splitlines() if ": " in line)}
    if run.returncode or "accuracy" not in numbers:
        raise SystemExit("The evaluator did not report an accuracy; nothing was recorded.")

    record = {"name": args.name, "family": args.family, "model": args.model, "weights": args.weights,
              **numbers, "val_csv": Path(args.csv).name, "when": datetime.now().isoformat(timespec="seconds")}
    # A model scored again (--replace) keeps its place; new ones go to the end. The file is read
    # here, not earlier: another model may have been recorded while the evaluator ran.
    lines = [line for line in args.results.read_text().splitlines() if line.strip()] if args.results.is_file() else []
    index = next((i for i, line in enumerate(lines) if json.loads(line)["name"] == args.name), None)
    if index is None:
        lines.append(json.dumps(record))
    else:
        lines[index] = json.dumps(record)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text("".join(line + "\n" for line in lines))
    print(f"recorded in {args.results.relative_to(REPO_ROOT) if args.results.is_relative_to(REPO_ROOT) else args.results}: "
          f"{record['name']} accuracy {record['accuracy']:.4f}")


if __name__ == "__main__":
    main()
