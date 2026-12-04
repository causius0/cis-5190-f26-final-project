"""Write the three files the leaderboard takes: model.py, preprocess.py and model.pt.

    .venv/bin/python -m nlp.export runs/distilbert-base-uncased
    -> submission/distilbert-base-uncased/{model.py, preprocess.py, model.pt}

model.py is self-contained on purpose. The backend has no ``transformers``
package and takes exactly these three files, so the encoder and the tokenizer
are copied verbatim from nlp/transformer.py (the part between the SUBMISSION
markers; the same code that trained the model) and the WordPiece vocabulary is
embedded as a compressed string. preprocess.py is the repo's src/preprocess.py,
whose output the training text was built to match (data_prep/build.py).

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

HEADER = '''"""{name}: {pretrained} fine-tuned to tell Fox News and NBC News headlines apart.

Self-contained on purpose: the leaderboard backend has no ``transformers``
package, so this file carries the encoder, the WordPiece tokenizer and the
vocabulary and needs only PyTorch and the standard library. It was written by
nlp/export.py; the encoder and tokenizer between the SUBMISSION markers are
the same code that trained the model (nlp/transformer.py).
"""
from __future__ import annotations

import base64
import unicodedata
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Class 0 is FoxNews, 1 is NBC. The encoder settings come from the checkpoint's config.
CONFIG = {config}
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
        super().__init__(CONFIG, TOKENIZER)


def get_model() -> Model:
    return Model()
'''


def submission_code() -> str:
    """The encoder and tokenizer, verbatim from nlp/transformer.py."""
    lines = (Path(__file__).parent / "transformer.py").read_text(encoding="utf-8").split("\n")
    begin = next(i for i, line in enumerate(lines) if "submission code begins" in line)
    end = next(i for i, line in enumerate(lines) if "submission code ends" in line)
    return "\n".join(lines[begin + 1:end])


def model_py_source(run: dict, vocab: list[str]) -> str:
    packed = vocab_to_b85(vocab)
    literal = "\n".join(f'    "{packed[i:i + 100]}"' for i in range(0, len(packed), 100))
    record = run["record"]
    base = "DecisionClassifier" if record.get("head") == "decision" else "BertClassifier"
    return (HEADER.format(name=record["name"], pretrained=record["pretrained"], config=run["model"],
                          max_len=run["max_len"], vocab=literal)
            + submission_code() + FOOTER.format(base=base))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="a folder written by nlp.finetune, e.g. runs/bert-base-uncased")
    ap.add_argument("--out", type=Path, default=None, help="default: submission/<run name>")
    ap.add_argument("--eval-csv", type=Path, default=REPO_ROOT / "processed/scraped_val.csv",
                    help="links with the website name, for the local evaluator")
    ap.add_argument("--half", action="store_true",
                    help="store the weights in float16: half the upload size; the backend copies them into the float32 model")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()

    run = json.loads((args.run / "config.json").read_text())
    vocab = (args.run / "vocab.txt").read_text(encoding="utf-8").split("\n")
    out = args.out or REPO_ROOT / "submission" / run["record"]["name"]
    out.mkdir(parents=True, exist_ok=True)

    state = torch.load(args.run / "model.pt", map_location="cpu", weights_only=True)
    if args.half:
        state = {key: value.half() if value.is_floating_point() else value for key, value in state.items()}
    torch.save(state, out / "model.pt")

    (out / "model.py").write_text(model_py_source(run, vocab), encoding="utf-8")
    shutil.copyfile(REPO_ROOT / "src/preprocess.py", out / "preprocess.py")
    for name in ("model.py", "preprocess.py", "model.pt"):
        shown = (out / name).relative_to(REPO_ROOT) if (out / name).is_relative_to(REPO_ROOT) else out / name
        print(f"  {(out / name).stat().st_size / 1e6:8.2f} MB  {shown}")
    print(f"recorded validation accuracy of this run: {run['record']['accuracy']:.4f}")
    if args.no_eval:
        return

    shown = args.eval_csv.relative_to(REPO_ROOT) if args.eval_csv.is_relative_to(REPO_ROOT) else args.eval_csv
    print(f"\nrunning the local evaluator on {shown} ...", flush=True)
    subprocess.run([sys.executable, str(REPO_ROOT / "eval_project_b.py"), "--model", str(out / "model.py"),
                    "--preprocess", str(out / "preprocess.py"), "--csv", str(args.eval_csv),
                    "--weights", str(out / "model.pt")], check=True)


if __name__ == "__main__":
    main()
