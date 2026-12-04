"""Fine-tune a pretrained encoder on the shared training table; score it on the 2026 validation table.

Trains only on `load_split("train")`, the provided links plus the scraped
2023-2025 links. The 2026 links in `load_split("val")` are never trained on;
they are what the checkpoint is chosen on (data_prep/README.md,
"Contamination"). The weights with the best validation accuracy are kept.

    .venv/bin/python -m nlp.finetune --pretrained distilbert-base-uncased
    .venv/bin/python -m nlp.finetune --pretrained bert-base-uncased --epochs 2
    .venv/bin/python -m nlp.export runs/bert-base-uncased     # -> submission/<name>/

Runs on the Mac GPU (MPS) when there is one. Settings and results go to
runs/<name>/config.json and are appended to results/models.jsonl, the file
the report's line charts are drawn from (analysis/line_charts.py).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .load_pretrained import fetch, load_encoder
from .transformer import BertClassifier, WordPieceTokenizer, pad_batch

REPO_ROOT = Path(__file__).resolve().parents[1]
FOX, NBC = 0, 1


def t(msg: str) -> None:
    """Timestamped progress print."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pretrained", required=True,
                    help="Hugging Face repo, e.g. bert-base-uncased, distilbert-base-uncased, google/electra-small-discriminator")
    ap.add_argument("--name", default=None, help="run name (default: the last element of the repo id)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="default: 3e-5 for encoders of 100M+ parameters, else 5e-5")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1, help="fraction of the steps used to warm the learning rate up")
    ap.add_argument("--max-len", type=int, default=48)
    ap.add_argument("--eval-every", type=int, default=2000, help="optimizer steps between validations (0 = only per epoch)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (0 = run the epochs; for smoke tests)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    ap.add_argument("--runs", type=Path, default=REPO_ROOT / "runs")
    ap.add_argument("--results", type=Path, default=REPO_ROOT / "results/models.jsonl")
    return ap.parse_args()


def shown(path: Path) -> Path:
    """A path relative to the repo when it is inside it, else the path itself."""
    return path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path


def metrics(preds: np.ndarray, labels) -> dict:
    """Accuracy and per-outlet recall, as required for the report."""
    y = np.asarray(labels)
    return {"accuracy": float((preds == y).mean()),
            "fox_recall": float((preds[y == FOX] == FOX).mean()),
            "nbc_recall": float((preds[y == NBC] == NBC).mean())}


@torch.no_grad()
def predict(model: BertClassifier, encoded: list[list[int]], device: str, batch_size: int = 256) -> np.ndarray:
    """Class ids for encoded headlines, in order."""
    was_training = model.training
    model.eval()
    preds = []
    for start in range(0, len(encoded), batch_size):
        preds += model(pad_batch(encoded[start:start + batch_size]).to(device)).argmax(dim=-1).tolist()
    model.train(was_training)
    return np.array(preds)


def main() -> None:
    from data_prep import load_split, texts_and_labels

    args = parse_args()
    args.name = args.name or args.pretrained.rstrip("/").split("/")[-1]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    config, vocab, state_dict = fetch(args.pretrained)
    tokenizer = WordPieceTokenizer(vocab, max_len=args.max_len)
    model = BertClassifier(config, tokenizer)
    load_encoder(model.bert, state_dict, args.pretrained)
    parameters = sum(p.numel() for p in model.parameters())
    if args.lr is None:
        args.lr = 3e-5 if parameters >= 100e6 else 5e-5
    model.to(device)

    train_rows, val_rows = load_split("train"), load_split("val")
    X_train, y_train = texts_and_labels(train_rows)
    X_val, y_val = texts_and_labels(val_rows)
    t(f"{args.pretrained}: {parameters / 1e6:.1f}M parameters | {len(X_train)} training headlines | {len(X_val)} validation headlines | {device}")
    encoded_train = [tokenizer.encode(text) for text in X_train]
    encoded_val = [tokenizer.encode(text) for text in X_val]
    labels_train = np.array(y_train)

    # Class weights: the training table has more Fox than NBC links, and the
    # leaderboard's hidden set is roughly balanced (url_train.csv is 49/51).
    n = len(labels_train)
    class_weights = torch.tensor([n / (2 * (labels_train == FOX).sum()), n / (2 * (labels_train == NBC).sum())],
                                 dtype=torch.float32, device=device)

    steps_per_epoch = math.ceil(n / args.batch_size)
    total_steps = args.max_steps or args.epochs * steps_per_epoch
    warmup_steps = int(args.warmup * total_steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: step / warmup_steps if step < warmup_steps else (total_steps - step) / (total_steps - warmup_steps))

    def validate(step: int, best: dict) -> dict:
        result = metrics(predict(model, encoded_val, device), y_val)
        t(f"step {step:6d} | val accuracy {result['accuracy']:.4f} | Fox recall {result['fox_recall']:.4f} | NBC recall {result['nbc_recall']:.4f}")
        if result["accuracy"] > best["result"]["accuracy"]:
            best.update(result=result, step=step,
                        weights={key: value.detach().cpu().clone() for key, value in model.state_dict().items()})
        return best

    started = time.time()
    best: dict = {"result": {"accuracy": -1.0}, "step": 0, "weights": None}
    rng = np.random.default_rng(args.seed)
    step, running = 0, []
    model.train()
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(n)
        for start in range(0, n, args.batch_size):
            index = order[start:start + args.batch_size]
            logits = model(pad_batch([encoded_train[i] for i in index]).to(device))
            loss = F.cross_entropy(logits, torch.from_numpy(labels_train[index]).to(device), weight=class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            running.append(loss.item())
            if step % 200 == 0:
                t(f"epoch {epoch} step {step:6d}/{total_steps} | loss {np.mean(running):.4f} | lr {scheduler.get_last_lr()[0]:.2e} | {step / (time.time() - started):.2f} steps/s")
                running = []
            if args.eval_every and step % args.eval_every == 0:
                best = validate(step, best)
                model.train()
            if step >= total_steps:
                break
        if step >= total_steps:
            break
    best = validate(step, best)
    model.load_state_dict(best["weights"])

    # The score on the rows whose section also occurs in url_train.csv: the
    # closer proxy for the leaderboard (see data_prep/README.md, step 7).
    preds = predict(model, encoded_val, device)
    proxy = np.array([row["in_original_section"] == "True" for row in val_rows])
    proxy_accuracy = float((preds[proxy] == np.array(y_val)[proxy]).mean())

    run_dir = args.runs / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best["weights"], run_dir / "model.pt")
    seconds = round(time.time() - started)
    record = {"name": args.name, "family": "transformer", "pretrained": args.pretrained, "parameters": parameters, "device": device,
              "train_rows": len(X_train), "val_rows": len(X_val), "epochs": args.epochs, "steps": step,
              "batch_size": args.batch_size, "lr": args.lr, "max_len": args.max_len, "seconds": seconds,
              "best_step": best["step"], **best["result"], "val_accuracy_provided_sections": proxy_accuracy,
              "when": datetime.now().isoformat(timespec="seconds")}
    (run_dir / "config.json").write_text(json.dumps(
        {"model": config, "max_len": args.max_len, "vocab_size": len(vocab), "record": record}, indent=2) + "\n")
    (run_dir / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")  # nlp/export.py embeds it in model.py
    args.results.parent.mkdir(parents=True, exist_ok=True)
    with open(args.results, "a") as f:
        f.write(json.dumps(record) + "\n")
    t(f"done in {seconds} s | best step {best['step']} | val accuracy {best['result']['accuracy']:.4f} "
      f"(provided sections only {proxy_accuracy:.4f}) | saved {shown(run_dir)}")


if __name__ == "__main__":
    main()
