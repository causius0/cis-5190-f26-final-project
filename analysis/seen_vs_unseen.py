"""How much the final model gains from having trained on a link.

Validation and leaderboard scores are only honest for links the model never
trained on. This measures what training on a link is worth: it scores an
exported model on a random sample of the training rows and on a random sample
of the 2026 validation rows, through the model's own preprocess.py and
model.py, i.e. the path the leaderboard takes. The difference is the most that
a test link which happens to be in our training rows can add to the score.

Run from the repo root:
    .venv/bin/python analysis/seen_vs_unseen.py
    .venv/bin/python analysis/seen_vs_unseen.py --submission submission/ensemble --sample 10000
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from data_prep import load_split  # noqa: E402

IDS = {"FoxNews": 0, "NBC": 1}  # the models' class ids


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(model, prepare, rows: list[dict], sample: int, batch_size: int) -> dict:
    """Accuracy on a random sample of rows, reached through a CSV as the evaluator reaches them."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "links.csv"
        pd.DataFrame(rows)[["url", "label"]].sample(n=min(sample, len(rows)), random_state=42).to_csv(path, index=False)
        X, y = prepare.prepare_data(str(path))
    started = time.perf_counter()
    preds = []
    for start in range(0, len(X), batch_size):
        preds += [int(p) for p in model.predict(X[start:start + batch_size])]
    seconds = time.perf_counter() - started
    frame = pd.DataFrame({"label": list(y), "pred": preds})
    return {"links": len(frame), "accuracy": float((frame["pred"] == frame["label"].map(IDS)).mean()),
            "fox_recall": float((frame["pred"][frame["label"] == "FoxNews"] == 0).mean()),
            "nbc_recall": float((frame["pred"][frame["label"] == "NBC"] == 1).mean()),
            "ms_per_link": seconds / len(frame) * 1000}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submission", type=Path, default=REPO_ROOT / "submission/bert-base-uncased-half",
                    help="an exported folder with model.py, preprocess.py and model.pt")
    ap.add_argument("--sample", type=int, default=20_000, help="links sampled from each table (seed 42)")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    model_module = load_module("scored_model", args.submission / "model.py")
    prepare = load_module("scored_preprocess", args.submission / "preprocess.py")
    model = model_module.Model() if hasattr(model_module, "Model") else model_module.get_model()
    state = torch.load(args.submission / "model.pt", map_location="cpu")
    model.load_state_dict(state, strict=False)  # as the evaluator loads it
    model.eval()
    print(f"model: {args.submission.relative_to(REPO_ROOT)} | {len(state)} tensors, "
          f"{next(iter(state.values())).dtype} | {sum(t.numel() for t in state.values()) / 1e6:.1f}M parameters")
    for name, split in (("trained on: the training table (2023-2025 and the provided links)", "train"),
                        ("never seen: the 2026 validation links", "val")):
        result = score(model, prepare, load_split(split), args.sample, args.batch_size)
        print(f"{name}: {result['links']:,} links, accuracy {result['accuracy']:.4f} | Fox recall "
              f"{result['fox_recall']:.4f} | NBC recall {result['nbc_recall']:.4f} | {result['ms_per_link']:.2f} ms per link")


if __name__ == "__main__":
    main()
