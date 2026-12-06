"""Train a classifier on the shared training table; score it on the 2026 validation table.

Trains only on `load_split("train")`, the provided links plus the scraped
2023-2025 links. The 2026 links in `load_split("val")` are never trained on;
they are what the checkpoint is chosen on (data_prep/README.md,
"Contamination"). The weights with the best validation accuracy are kept.

The classifiers; the first two are fine-tuned from a pretrained encoder by default:
  --head cls        one linear layer on the [CLS] state (BertClassifier)
  --head decision   Jev-style typed decision heads (DecisionClassifier): the
                    headline is read together with a yes/no, a multiple-choice
                    and an ordered question; each training batch asks one of
                    them, and the multiple-choice head is what is scored
  --head cnn        a text CNN over learned token embeddings (CnnClassifier)
  --head mlp        a plain feed-forward network over the averaged token
                    embeddings, i.e. a bag of words (MlpClassifier);
                    --bigram-buckets N adds hashed pairs of neighbouring tokens
  --head rnn        a bidirectional LSTM, or GRU with --cell gru (RnnClassifier)

    --init-embeddings REPO (with cnn, mlp or rnn) starts the token embedding
                    table from REPO's pretrained word-piece embeddings, e.g.
                    bert-base-uncased (768 wide) instead of random vectors;
                    the rest of the network is still trained from scratch.

    --from-scratch drops the pretrained weights: everything, embeddings
                    included, is learned from the training table. With it,
                    --head cls is a small transformer encoder (4 layers, 256
                    wide) and --head cnn the text CNN; --head mlp and --head
                    rnn are always from scratch. The vocabulary is read
                    from --vocab-from (a finished run folder), so nothing is
                    downloaded. Such a model needs a higher learning rate and
                    more epochs than a pretrained one; see SCRATCH below.

    .venv/bin/python -m nlp.finetune --pretrained distilbert-base-uncased
    .venv/bin/python -m nlp.finetune --pretrained bert-base-uncased --epochs 2
    .venv/bin/python -m nlp.finetune --pretrained google/electra-small-discriminator --head decision
    .venv/bin/python -m nlp.finetune --from-scratch --head cnn --epochs 8
    .venv/bin/python -m nlp.finetune --from-scratch --head mlp --epochs 8
    .venv/bin/python -m nlp.finetune --from-scratch --head rnn --cell gru --epochs 8
    .venv/bin/python -m nlp.finetune --head rnn --cell gru --init-embeddings bert-base-uncased --epochs 8
    .venv/bin/python -m nlp.export runs/bert-base-uncased     # -> submission/<name>/

Runs on the Mac GPU (MPS) when there is one. Settings and results go to
runs/<name>/config.json and are appended to results/finetune.jsonl (one line
per training run). Scores on the leaderboard's own path come from
nlp/export.py followed by analysis/record_result.py, which writes
results/models.jsonl, the file the report's table and charts are drawn from.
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

from .load_pretrained import fetch, load_encoder, word_embeddings
from .transformer import (BertClassifier, CnnClassifier, DecisionClassifier, MlpClassifier, RnnClassifier,
                          WordPieceTokenizer, pad_batch, segment_types)

REPO_ROOT = Path(__file__).resolve().parents[1]
FOX, NBC = 0, 1
# Encoders for --from-scratch; the vocabulary size is added per run. The
# transformer follows BERT's layout in miniature; the CNN is Kim (2014).
SCRATCH = {
    "transformer-small": dict(hidden_size=256, num_hidden_layers=4, num_attention_heads=4, intermediate_size=1024,
                              max_position_embeddings=64, type_vocab_size=2),
    "cnn": dict(embedding_size=128, filter_sizes=[2, 3, 4, 5], num_filters=128, dropout=0.5),
    # A deep averaging network (Iyyer et al., 2015): averaged embeddings, one hidden layer.
    "mlp": dict(embedding_size=128, hidden_sizes=[256], dropout=0.3, bigram_buckets=0),
    # One bidirectional layer, as wide as the CNN's embeddings.
    "rnn": dict(embedding_size=128, hidden_size=128, num_layers=1, cell="lstm", dropout=0.5),
}
CLASSES = {"cls": BertClassifier, "decision": DecisionClassifier, "cnn": CnnClassifier, "mlp": MlpClassifier,
           "rnn": RnnClassifier}
NEURAL = ("cnn", "mlp", "rnn")  # the heads that are whole models of their own, not heads on an encoder


def scratch_name(args: argparse.Namespace) -> str:
    """Default run name of a from-scratch model: cnn-scratch, mlp-scratch, mlp-bigrams-scratch, bilstm-scratch, ..."""
    if args.head == "mlp":
        return "mlp-bigrams-scratch" if args.bigram_buckets else "mlp-scratch"
    if args.head == "rnn":
        return f"bi{args.cell}-scratch"
    return ("cnn" if args.head == "cnn" else "transformer-small") + "-scratch"


def embedding_name(args: argparse.Namespace) -> str:
    """Default run name with --init-embeddings: mlp-bert-emb, bigru-bert-emb, ..."""
    model = scratch_name(args).removesuffix("-scratch")
    return f"{model}-{args.init_embeddings.rstrip('/').split('/')[-1].split('-')[0]}-emb"


def t(msg: str) -> None:
    """Timestamped progress print."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pretrained", default=None,
                    help="Hugging Face repo, e.g. bert-base-uncased, distilbert-base-uncased, google/electra-small-discriminator; "
                         "not needed with --from-scratch")
    ap.add_argument("--head", default="cls", choices=list(CLASSES), help="see the module docstring")
    ap.add_argument("--cell", default="lstm", choices=["lstm", "gru"], help="with --head rnn: the recurrent cell")
    ap.add_argument("--bigram-buckets", type=int, default=0,
                    help="with --head mlp: hash pairs of neighbouring tokens into this many embeddings (0 = words only)")
    ap.add_argument("--embedding-size", type=int, default=None,
                    help="with --head cnn, mlp or rnn from scratch: width of the token embeddings (default: SCRATCH's)")
    ap.add_argument("--init-embeddings", default=None, metavar="REPO",
                    help="with --head cnn, mlp or rnn: start the token embeddings from this checkpoint's word-piece embeddings")
    ap.add_argument("--from-scratch", action="store_true",
                    help="random initial weights: everything, embeddings included, is learned from the training table")
    ap.add_argument("--vocab-from", type=Path, default=REPO_ROOT / "runs/bert-base-uncased",
                    help="with --from-scratch: a run folder whose vocab.txt is used as the vocabulary")
    ap.add_argument("--name", default=None,
                    help="run name (default: the repo id's last element, or transformer-small-scratch / cnn-scratch; plus the head when it is not cls)")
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
    ap.add_argument("--results", type=Path, default=REPO_ROOT / "results/finetune.jsonl")
    return ap.parse_args()


def shown(path: Path) -> Path:
    """A path relative to the repo when it is inside it, else the path itself."""
    return path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path


class PlainHead:
    """BertClassifier, CnnClassifier, MlpClassifier or RnnClassifier as the training loop sees it: one question, the class itself."""
    kinds = ("class",)
    scored_as = "class"

    def __init__(self, model: BertClassifier):
        self.model = model

    def encode(self, texts: list[str]) -> dict:
        return {"class": [self.model.tokenizer.encode(text) for text in texts]}

    def logits(self, ids: torch.Tensor, kind: str) -> torch.Tensor:
        return self.model(ids)

    def target(self, kind: str, labels, n_words) -> np.ndarray:
        return labels

    def loss(self, ids, target, kind: str, class_weights: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(self.model(ids), target, weight=class_weights)


class DecisionHead:
    """DecisionClassifier as the training loop sees it: one question type per training batch."""
    kinds = ("noul", "choice", "score")
    scored_as = "choice"

    def __init__(self, model: DecisionClassifier):
        self.model = model

    def encode(self, texts: list[str]) -> dict:
        encoded = {}
        for kind in self.kinds:
            question, candidates = self.model.QUESTIONS[kind]
            prompt = question + "\n" + " | ".join(candidates)
            encoded[kind] = [self.model.tokenizer.encode_pair(prompt, text) for text in texts]
        return encoded

    def logits(self, ids: torch.Tensor, kind: str) -> torch.Tensor:
        return self.model(ids, segment_types(ids, self.model.tokenizer.sep), kind)

    def target(self, kind: str, labels, n_words) -> np.ndarray:
        if kind == "noul":
            return (labels == FOX).astype(np.int64)  # candidates ("no", "yes") to: Is this from Fox News?
        if kind == "choice":
            return labels  # candidates ("Fox News", "NBC News")
        return np.where(n_words <= 6, 0, np.where(n_words <= 10, 1, 2))  # at most 6 / 7 to 10 / 11 or more words

    def loss(self, ids, target, kind: str, class_weights: torch.Tensor) -> torch.Tensor:
        logits = self.logits(ids, kind)
        # class_weights are (Fox, NBC); the yes/no candidates are ordered (no, yes) = (NBC, Fox).
        weight = None if kind == "score" else class_weights.flip(0) if kind == "noul" else class_weights
        loss = F.cross_entropy(logits, target, weight=weight)
        if kind == "score":  # ordered candidates: the cumulative distribution should be right too
            levels = logits.shape[1] - 1
            cdf = logits.softmax(-1).cumsum(-1)[:, :levels]
            expected = (torch.arange(levels, device=target.device)[None, :] >= target[:, None]).float()
            loss = loss + 0.1 * ((cdf - expected) ** 2).mean()
        return loss


def metrics(preds: np.ndarray, labels) -> dict:
    """Accuracy and per-outlet recall, as required for the report."""
    y = np.asarray(labels)
    return {"accuracy": float((preds == y).mean()),
            "fox_recall": float((preds[y == FOX] == FOX).mean()),
            "nbc_recall": float((preds[y == NBC] == NBC).mean())}


@torch.no_grad()
def predict(head, encoded: list[list[int]], device: str, batch_size: int = 256) -> np.ndarray:
    """Class ids for encoded headlines, in order, asked the scored question."""
    was_training = head.model.training
    head.model.eval()
    preds = []
    for start in range(0, len(encoded), batch_size):
        ids = pad_batch(encoded[start:start + batch_size]).to(device)
        preds += head.logits(ids, head.scored_as).argmax(dim=-1).tolist()
    head.model.train(was_training)
    return np.array(preds)


def main() -> None:
    from data_prep import load_split, texts_and_labels

    args = parse_args()
    if args.head in ("mlp", "rnn"):
        args.from_scratch = True  # nothing pretrained exists for these
    if args.init_embeddings:
        if args.head not in NEURAL:
            raise SystemExit("--init-embeddings goes with --head cnn, mlp or rnn.")
        args.from_scratch = True  # everything but the embedding table starts at random
    if args.from_scratch and args.head == "decision":
        raise SystemExit("--from-scratch goes with --head cls (a small transformer), cnn, mlp or rnn.")
    if not args.from_scratch and not args.pretrained:
        raise SystemExit("--pretrained is needed unless --from-scratch is given.")
    if args.from_scratch:
        args.name = args.name or (embedding_name(args) if args.init_embeddings else scratch_name(args))
    else:
        args.name = args.name or args.pretrained.rstrip("/").split("/")[-1] + ("" if args.head == "cls" else f"-{args.head}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    if args.from_scratch:
        vocab = (args.vocab_from / "vocab.txt").read_text(encoding="utf-8").split("\n")
        config = {**SCRATCH[args.head if args.head in NEURAL else "transformer-small"], "vocab_size": len(vocab)}
        if args.head == "mlp":
            config["bigram_buckets"] = args.bigram_buckets
        if args.head == "rnn":
            config["cell"] = args.cell
        if args.embedding_size:
            if args.head not in NEURAL or args.init_embeddings:
                raise SystemExit("--embedding-size goes with --head cnn, mlp or rnn, without --init-embeddings.")
            config["embedding_size"] = args.embedding_size
        source = "from scratch"
        if args.init_embeddings:
            pretrained_vocab, table = word_embeddings(args.init_embeddings)
            if pretrained_vocab != vocab:
                raise SystemExit(f"{args.init_embeddings} has another vocabulary than {shown(args.vocab_from)}/vocab.txt.")
            config["embedding_size"] = table.shape[1]
            source = f"{args.init_embeddings} word-piece embeddings"
    else:
        config, vocab, state_dict = fetch(args.pretrained)
        source = args.pretrained
    tokenizer = WordPieceTokenizer(vocab, max_len=args.max_len)
    model = CLASSES[args.head](config, tokenizer)
    if not args.from_scratch:
        load_encoder(model.bert, state_dict, args.pretrained)
    if args.init_embeddings:
        with torch.no_grad():
            model.embeddings.weight.copy_(table)
    parameters = sum(p.numel() for p in model.parameters())
    if args.lr is None:  # from scratch wants a rate two orders of magnitude higher than fine-tuning
        args.lr = (1e-3 if args.head in NEURAL else 5e-4) if args.from_scratch else (3e-5 if parameters >= 100e6 else 5e-5)
    model.to(device)
    head = DecisionHead(model) if args.head == "decision" else PlainHead(model)

    train_rows, val_rows = load_split("train"), load_split("val")
    X_train, y_train = texts_and_labels(train_rows)
    X_val, y_val = texts_and_labels(val_rows)
    t(f"{source} + {args.head} head: {parameters / 1e6:.1f}M parameters | {len(X_train)} training headlines | "
      f"{len(X_val)} validation headlines | {device}")
    encoded = head.encode(X_train)
    encoded_val = head.encode(X_val)[head.scored_as]
    labels_train, n_words_train = np.array(y_train), np.array([int(row["n_words"]) for row in train_rows])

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
        result = metrics(predict(head, encoded_val, device), y_val)
        t(f"step {step:6d} | val accuracy {result['accuracy']:.4f} | Fox recall {result['fox_recall']:.4f} | NBC recall {result['nbc_recall']:.4f}")
        if result["accuracy"] > best["result"]["accuracy"]:
            best.update(result=result, step=step,
                        weights={key: value.detach().cpu().clone() for key, value in model.state_dict().items()})
        return best

    started = time.time()
    best: dict = {"result": {"accuracy": -1.0}, "step": 0, "weights": None}
    rng = np.random.default_rng(args.seed)
    step, batch_number, running = 0, 0, []
    model.train()
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(n)
        for start in range(0, n, args.batch_size):
            kind = head.kinds[batch_number % len(head.kinds)]  # one question type per batch
            index = order[start:start + args.batch_size]
            ids = pad_batch([encoded[kind][i] for i in index]).to(device)
            target = torch.from_numpy(head.target(kind, labels_train[index], n_words_train[index])).to(device)
            loss = head.loss(ids, target, kind, class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            batch_number += 1
            running.append(loss.item())
            if step % 200 == 0:
                t(f"epoch {epoch} step {step:6d}/{total_steps} | loss {np.mean(running):.4f} | "
                  f"lr {scheduler.get_last_lr()[0]:.2e} | {step / (time.time() - started):.2f} steps/s")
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

    # Also reported on the rows whose section occurs in url_train.csv, in case
    # the hidden set was collected the way url_train.csv was. The course
    # baseline scores no closer to its leaderboard value on them (0.708 there,
    # 0.723 on the whole table, 0.755 on the leaderboard), so the whole table
    # stays the main number.
    preds = predict(head, encoded_val, device)
    proxy = np.array([row["in_original_section"] == "True" for row in val_rows])
    proxy_accuracy = float((preds[proxy] == np.array(y_val)[proxy]).mean())

    run_dir = args.runs / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best["weights"], run_dir / "model.pt")
    seconds = round(time.time() - started)
    record = {"name": args.name, "family": "neural" if args.head in NEURAL else "transformer", "head": args.head,
              "pretrained": args.pretrained or (f"{args.init_embeddings} (word-piece embeddings only)" if args.init_embeddings
                                                   else "none (from scratch)"),
              "from_scratch": args.from_scratch, "init_embeddings": args.init_embeddings,
              "parameters": parameters, "device": device, "train_rows": len(X_train), "val_rows": len(X_val),
              "epochs": args.epochs, "steps": step, "batch_size": args.batch_size, "lr": args.lr, "max_len": args.max_len,
              "seconds": seconds, "best_step": best["step"], **best["result"],
              "val_accuracy_provided_sections": proxy_accuracy, "when": datetime.now().isoformat(timespec="seconds")}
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
