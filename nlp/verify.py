"""Check nlp/transformer.py against Hugging Face before it is trusted.

For each pretrained repo:
  1. tokenizer: our WordPieceTokenizer must return exactly the ids
     BertTokenizerFast returns for every headline in the training and
     validation tables;
  2. encoder: our BertModel with the checkpoint's weights must reproduce
     Hugging Face's last hidden states (largest absolute difference reported).

Run from the repo root:  python3 -m nlp.verify bert-base-uncased distilbert-base-uncased
"""
from __future__ import annotations

import sys
import time

import torch

from .load_pretrained import fetch
from .transformer import BertModel, WordPieceTokenizer, pad_batch

MAX_LEN = 48


def t(msg: str) -> None:
    """Timestamped progress print."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    from data_prep import load_split, texts_and_labels
    from transformers import AutoModel, AutoTokenizer

    repos = sys.argv[1:] or ["bert-base-uncased", "distilbert-base-uncased"]
    texts = []
    for split in ("train", "val"):
        texts += texts_and_labels(load_split(split))[0]
    t(f"{len(texts)} headlines from the training and validation tables")

    for repo in repos:
        config, vocab, state_dict = fetch(repo)
        tokenizer = WordPieceTokenizer(vocab, max_len=MAX_LEN)
        reference = AutoTokenizer.from_pretrained(repo)
        t(f"--- {repo}: {config}")

        ours = [tokenizer.encode(text) for text in texts]
        theirs = reference(texts, truncation=True, max_length=MAX_LEN)["input_ids"]
        wrong = [i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b]
        print(f"tokenizer: {len(texts)} headlines, {len(wrong)} differ"
              + (f"; first: {texts[wrong[0]]!r} ours {ours[wrong[0]]} theirs {theirs[wrong[0]]}" if wrong else ""))

        model = BertModel(**config)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        hf = AutoModel.from_pretrained(repo).eval()
        ids = pad_batch(ours[:256])
        mask = (ids != 0).long()
        with torch.no_grad():
            diff = (model(ids) - hf(input_ids=ids, attention_mask=mask).last_hidden_state).abs().max().item()
        print(f"encoder: largest absolute difference from Hugging Face on 256 headlines: {diff:.2e}")

        lengths = sorted(len(e) for e in ours)
        print(f"length: median {lengths[len(lengths) // 2]} tokens, 99th percentile {lengths[int(0.99 * len(lengths))]}, "
              f"max {lengths[-1]} (cap {MAX_LEN}); unknown words: "
              f"{sum(e.count(tokenizer.unk) for e in ours)} tokens in {sum(tokenizer.unk in e for e in ours)} headlines")


if __name__ == "__main__":
    main()
