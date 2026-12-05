"""Frozen BERT embeddings plus a plain classifier: what does fine-tuning add?

    .venv/bin/python -m nlp.frozen_embeddings

nlp/finetune.py adapts every weight of the encoder to the task. Here the encoder
is left exactly as pretrained: each headline becomes one 768-dimensional vector
(the mean of its token vectors from the last layer), and only a logistic
regression is trained on those vectors. The gap to the fine-tuned model is what
fine-tuning buys on top of the pretrained representation. The regularization
strength is chosen on the validation set, like every other setting.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from .finetune import metrics, t
from .load_pretrained import fetch, load_encoder
from .transformer import PAD_ID, BertModel, WordPieceTokenizer, pad_batch

REPO_ROOT = Path(__file__).resolve().parents[1]
STRENGTHS = (0.01, 0.1, 1.0)  # inverse regularization; lower is more regularized


@torch.no_grad()
def embed(encoder: BertModel, tokenizer: WordPieceTokenizer, texts: list[str], device: str,
          batch_size: int = 256) -> np.ndarray:
    """One vector per text: the mean of the last layer's token vectors over the real tokens."""
    encoder.eval()
    ids = [tokenizer.encode(text) for text in texts]
    out = []
    for start in range(0, len(ids), batch_size):
        batch = pad_batch(ids[start:start + batch_size]).to(device)
        hidden = encoder(batch)
        keep = (batch != PAD_ID).unsqueeze(-1).to(hidden.dtype)
        out.append(((hidden * keep).sum(1) / keep.sum(1)).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main() -> None:
    from data_prep import load_split, texts_and_labels

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    config, vocab, state_dict = fetch("bert-base-uncased")
    tokenizer = WordPieceTokenizer(vocab, max_len=48)
    encoder = BertModel(**config)
    load_encoder(encoder, state_dict, "bert-base-uncased")
    encoder.to(device)

    X_train, y_train = texts_and_labels(load_split("train"))
    X_val, y_val = texts_and_labels(load_split("val"))
    y_train, y_val = np.array(y_train), np.array(y_val)
    t(f"encoding {len(X_train)} training and {len(X_val)} validation headlines with the frozen encoder ({device})")
    features_train, features_val = embed(encoder, tokenizer, X_train, device), embed(encoder, tokenizer, X_val, device)
    del encoder

    # Standardized columns make the regularization act evenly over the 768 dimensions.
    mean, std = features_train.mean(0), features_train.std(0) + 1e-6
    features_train, features_val = (features_train - mean) / std, (features_val - mean) / std

    results = []
    for strength in STRENGTHS:
        started = time.time()
        clf = LogisticRegression(C=strength, solver="liblinear", class_weight="balanced", max_iter=1000)
        clf.fit(features_train, y_train)
        result = metrics(clf.predict(features_val), y_val)
        results.append((strength, result))
        t(f"logistic regression C = {strength:<5g} | val accuracy {result['accuracy']:.4f} | Fox recall "
          f"{result['fox_recall']:.4f} | NBC recall {result['nbc_recall']:.4f} | {time.time() - started:.0f} s")
    strength, best = max(results, key=lambda r: r[1]["accuracy"])

    record = {"name": "bert-base-uncased-frozen + logistic regression", "family": "embedding probe", "head": "frozen embeddings",
              "pretrained": "bert-base-uncased (frozen)", "C": strength, "train_rows": len(y_train), "val_rows": len(y_val),
              "all": {str(c): r["accuracy"] for c, r in results}, **best,
              "when": datetime.now().isoformat(timespec="seconds")}
    with open(REPO_ROOT / "results/finetune.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
    t(f"best: C = {strength:g}, validation accuracy {best['accuracy']:.4f} (fine-tuned BERT-base: 0.9172); recorded")


if __name__ == "__main__":
    main()
