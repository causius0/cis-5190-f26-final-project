"""Validation-set probabilities of fine-tuned runs, and what averaging them would score.

    .venv/bin/python -m nlp.validation_predictions runs/bert-base-uncased runs/distilbert-base-uncased
        -> results/val_probs/<run name>.npy, the model's P(NBC) for every 2026 validation link,
           in the order of processed/scraped_val.csv (the links are never trained on)
    .venv/bin/python -m nlp.validation_predictions --ensemble results/val_probs/bert-base-uncased.npy ...

The second form averages the stored probabilities. It is what one submitted Model
that called several models (an ensemble, which the leaderboard allows inside one
Model) would score, known before such a model is built. nlp/error_analysis.py
reads the same files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .finetune import DecisionHead, PlainHead
from .transformer import (BertClassifier, CnnClassifier, DecisionClassifier, MlpClassifier, RnnClassifier,
                          WordPieceTokenizer, pad_batch)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results/val_probs"
FOX, NBC = 0, 1


def load_run(run_dir: Path, device: str):
    """The fine-tuned model of runs/<name> and the head it was trained with."""
    run = json.loads((run_dir / "config.json").read_text())
    vocab = (run_dir / "vocab.txt").read_text(encoding="utf-8").split("\n")
    tokenizer = WordPieceTokenizer(vocab, max_len=run["max_len"])
    decision = run["record"].get("head") == "decision"
    kind = {"decision": DecisionClassifier, "cnn": CnnClassifier, "mlp": MlpClassifier,
            "rnn": RnnClassifier}.get(run["record"].get("head"), BertClassifier)
    model = kind(run["model"], tokenizer)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
    model.to(device).eval()
    return (DecisionHead if decision else PlainHead)(model), run["record"]


@torch.no_grad()
def probabilities(head, encoded: list[list[int]], device: str, batch_size: int = 256) -> np.ndarray:
    """P(NBC) for encoded headlines, in order, asked the question the model is scored with."""
    out = []
    for start in range(0, len(encoded), batch_size):
        ids = pad_batch(encoded[start:start + batch_size]).to(device)
        out.append(head.logits(ids, head.scored_as).softmax(dim=-1)[:, NBC].cpu().numpy())
    return np.concatenate(out)


def score(probs: np.ndarray, y: np.ndarray) -> str:
    preds = (probs > 0.5).astype(int)
    return (f"accuracy {np.mean(preds == y):.4f} | Fox recall {np.mean(preds[y == FOX] == FOX):.4f} | "
            f"NBC recall {np.mean(preds[y == NBC] == NBC):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path, help="folders written by nlp.finetune")
    ap.add_argument("--ensemble", nargs="+", type=Path, help="probability files from this script, averaged")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    args = ap.parse_args()

    if args.ensemble:
        from data_prep import load_split, texts_and_labels
        y = np.array(texts_and_labels(load_split("val"))[1])
        probs = [np.load(path) for path in args.ensemble]
        for path, p in zip(args.ensemble, probs):
            print(f"{path.stem:40s} {score(p, y)}")
        print(f"{'ensemble (mean of the above)':40s} {score(np.mean(probs, axis=0), y)}")
        if len(probs) >= 2:
            preds = [(p > 0.5).astype(int) for p in probs]
            print(f"models that disagree on a link: {np.mean(np.any([p != preds[0] for p in preds[1:]], axis=0)):.4f} of the links")
        return

    if not args.runs:
        ap.error("give run folders, or --ensemble")
    from data_prep import load_split, texts_and_labels
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    X_val, y_val = texts_and_labels(load_split("val"))
    y = np.array(y_val)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for run_dir in args.runs:
        head, record = load_run(run_dir, device)
        probs = probabilities(head, head.encode(X_val)[head.scored_as], device)
        path = OUT_DIR / f"{record['name']}.npy"
        np.save(path, probs.astype(np.float32))
        print(f"{record['name']:40s} {score(probs, y)} | saved {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
