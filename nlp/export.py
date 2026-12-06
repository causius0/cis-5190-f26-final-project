"""Write the three files the leaderboard takes: model.py, preprocess.py and model.pt.

    .venv/bin/python -m nlp.export runs/distilbert-base-uncased
    -> submission/distilbert-base-uncased/{model.py, preprocess.py, model.pt}

    .venv/bin/python -m nlp.export runs/bert-base-uncased runs/distilbert-base-uncased --name ensemble
    -> one Model whose answer is the mean of the members' class probabilities

model.py is self-contained on purpose. The backend has no ``transformers``
package and takes exactly these three files, so the encoder and the tokenizer
are copied verbatim from nlp/transformer.py (the part between the SUBMISSION
markers; the same code that trained the model) and the WordPiece vocabulary is
embedded as a compressed string. preprocess.py is the repo's src/preprocess.py,
whose output the training text was built to match (data_prep/build.py).

Given several runs, the model is an ensemble (EnsembleClassifier): nothing is
trained at export time, the members are the fine-tuned runs as they are, and
they share one vocabulary and one model.pt. An ensemble is worth it only when
the members disagree on some links; nlp/validation_predictions.py --ensemble
says what a set of members would score before anything is exported.

Unless --no-eval is given, the local evaluator is then run on the 2026
validation links. That exercises exactly the leaderboard's path: hidden CSV ->
prepare_data -> load model.pt into Model -> predict. --half stores the weights
in float16, which halves the upload; the backend copies them into its float32
model, so use it only after checking that the evaluator's accuracy is unchanged.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from .transformer import vocab_to_b85

REPO_ROOT = Path(__file__).resolve().parents[1]

HEADER = '''"""{title}

Self-contained on purpose: the leaderboard backend has no ``transformers``
package, so this file carries the {encoders}, the WordPiece tokenizer and the
vocabulary and needs only PyTorch and the standard library. It was written by
nlp/export.py; the encoder and tokenizer between the SUBMISSION markers are
the same code that trained {the_trained} (nlp/transformer.py).
"""
from __future__ import annotations

import base64
import unicodedata
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Class 0 is FoxNews, 1 is NBC. The encoder settings come from the run's config.json.
{settings}
MAX_LEN = {max_len}

# The WordPiece vocabulary of bert-base-uncased, zlib-compressed and base85-encoded.
VOCAB_B85 = (
{vocab}
)

'''

FOOTER = '''
TOKENIZER = WordPieceTokenizer(vocab_from_b85(VOCAB_B85), MAX_LEN)


class Model({base}):
    """Instantiable without arguments, as the backend requires. It then loads
    model.pt into this object and calls predict(batch) with headline strings."""

    def __init__(self, *args, **kwargs):
        super().__init__({init})


def get_model() -> Model:
    return Model()
'''


def submission_code() -> str:
    """The encoder and tokenizer, verbatim from nlp/transformer.py."""
    lines = (Path(__file__).parent / "transformer.py").read_text(encoding="utf-8").split("\n")
    begin = next(i for i, line in enumerate(lines) if "submission code begins" in line)
    end = next(i for i, line in enumerate(lines) if "submission code ends" in line)
    return "\n".join(lines[begin + 1:end])


def load_runs(paths: list[Path]) -> list[dict]:
    """config.json and vocab.txt of each run folder, in the order given."""
    runs = []
    for path in paths:
        run = json.loads((path / "config.json").read_text())
        run["vocab"] = (path / "vocab.txt").read_text(encoding="utf-8").split("\n")
        run["dir"] = path
        runs.append(run)
    if len(runs) > 1:
        if any(run["vocab"] != runs[0]["vocab"] for run in runs[1:]):
            raise SystemExit("The members of an ensemble must share one vocabulary.")
        if len({run["max_len"] for run in runs}) > 1:
            raise SystemExit("The members of an ensemble must share one max_len.")
    return runs


def model_py_source(runs: list[dict]) -> str:
    """model.py for one run, or for the ensemble of several."""
    packed = vocab_to_b85(runs[0]["vocab"])
    literal = "\n".join(f'    "{packed[i:i + 100]}"' for i in range(0, len(packed), 100))
    configs = [run["model"] for run in runs]
    decision = [run["record"].get("head") == "decision" for run in runs]
    if len(runs) == 1:
        record = runs[0]["record"]
        head = record.get("head")
        base = {"decision": "DecisionClassifier", "cnn": "CnnClassifier", "mlp": "MlpClassifier",
                "rnn": "RnnClassifier"}.get(head, "BertClassifier")
        if record.get("from_scratch"):
            what = {"cnn": "A text CNN",
                    "mlp": "A plain feed-forward network (MLP) over a bag of tokens"
                           + (" and hashed token pairs" if configs[0].get("bigram_buckets") else ""),
                    "rnn": f"A bidirectional {configs[0].get('cell', 'lstm').upper()}"}.get(head, "A small transformer encoder")
            how = (f"trained with its token embeddings started from {record['init_embeddings']}'s and everything else from "
                   "random weights" if record.get("init_embeddings") else "trained from scratch, with no pretrained weights")
            title = f"{what}, {how}, to tell Fox News and NBC News headlines apart."
        else:
            title = f"{record['pretrained']} fine-tuned to tell Fox News and NBC News headlines apart."
        settings, init = f"CONFIG = {configs[0]}", "CONFIG, TOKENIZER"
        encoders, the_trained = "encoder", "the model"
    else:
        names = ", ".join(run["record"]["pretrained"].split("/")[-1] for run in runs)
        title = (f"An ensemble of {len(runs)} fine-tuned encoders ({names}) that tells Fox News and NBC News "
                 "headlines apart: the mean of the members' class probabilities is the answer.")
        settings, init = f"CONFIGS = {configs}\nDECISION = {decision}", "CONFIGS, TOKENIZER, DECISION"
        base, encoders, the_trained = "EnsembleClassifier", "encoders", "the members"
    return (HEADER.format(title=title, encoders=encoders, the_trained=the_trained, settings=settings,
                          max_len=runs[0]["max_len"], vocab=literal)
            + submission_code() + FOOTER.format(base=base, init=init))


def combined_state(runs: list[dict], half: bool) -> dict:
    """One plain state dict: the run's own, or the members' side by side under members.<i>."""
    state = {}
    for i, run in enumerate(runs):
        prefix = "" if len(runs) == 1 else f"members.{i}."
        for key, value in torch.load(run["dir"] / "model.pt", map_location="cpu", weights_only=True).items():
            state[prefix + key] = value.half() if half and value.is_floating_point() else value
    return state


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="+", type=Path, help="a folder written by nlp.finetune; several make an ensemble")
    ap.add_argument("--name", default=None, help="ensemble only: the folder name under submission/ (default: ensemble)")
    ap.add_argument("--out", type=Path, default=None, help="default: submission/<run name>")
    ap.add_argument("--eval-csv", type=Path, default=REPO_ROOT / "processed/scraped_val.csv",
                    help="links with the website name, for the local evaluator")
    ap.add_argument("--half", action="store_true",
                    help="store the weights in float16: half the upload size; the backend copies them into the float32 model")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()

    runs = load_runs(args.run)
    if args.out:
        out = args.out
    else:
        out = REPO_ROOT / "submission" / (runs[0]["record"]["name"] if len(runs) == 1 else (args.name or "ensemble"))
    out.mkdir(parents=True, exist_ok=True)

    torch.save(combined_state(runs, args.half), out / "model.pt")
    (out / "model.py").write_text(model_py_source(runs), encoding="utf-8")
    shutil.copyfile(REPO_ROOT / "src/preprocess.py", out / "preprocess.py")
    for name in ("model.py", "preprocess.py", "model.pt"):
        shown = (out / name).relative_to(REPO_ROOT) if (out / name).is_relative_to(REPO_ROOT) else out / name
        print(f"  {(out / name).stat().st_size / 1e6:8.2f} MB  {shown}")
    for run in runs:
        print(f"member {run['record']['name']}: recorded validation accuracy {run['record']['accuracy']:.4f}"
              if len(runs) > 1 else f"recorded validation accuracy of this run: {run['record']['accuracy']:.4f}")
    if args.no_eval:
        return

    shown = args.eval_csv.relative_to(REPO_ROOT) if args.eval_csv.is_relative_to(REPO_ROOT) else args.eval_csv
    print(f"\nrunning the local evaluator on {shown} ...", flush=True)
    subprocess.run([sys.executable, str(REPO_ROOT / "eval_project_b.py"), "--model", str(out / "model.py"),
                    "--preprocess", str(out / "preprocess.py"), "--csv", str(args.eval_csv),
                    "--weights", str(out / "model.pt")], check=True)


if __name__ == "__main__":
    main()
