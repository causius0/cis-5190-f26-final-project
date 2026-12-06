"""Load Hugging Face checkpoints of the BERT family into nlp.transformer.BertModel.

Supported: BERT and the models with its architecture (MiniLM, TinyBERT, ...),
DistilBERT (its layer parameter names differ) and ELECTRA discriminators
(smaller word embeddings, projected up to the hidden size). All of them use
the same uncased WordPiece vocabulary.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from .transformer import BertModel

# DistilBERT layer parameter names -> the BERT names our encoder uses.
DISTILBERT = {
    ".attention.q_lin.": ".attention.self.query.",
    ".attention.k_lin.": ".attention.self.key.",
    ".attention.v_lin.": ".attention.self.value.",
    ".attention.out_lin.": ".attention.output.dense.",
    ".sa_layer_norm.": ".attention.output.LayerNorm.",
    ".ffn.lin1.": ".intermediate.dense.",
    ".ffn.lin2.": ".output.dense.",
    ".output_layer_norm.": ".output.LayerNorm.",
}
# Checkpoint entries the encoder does not have: pretraining and task heads
# (DistilBERT ships its masked-language-model head under vocab_*).
SKIPPED_PREFIXES = ("pooler.", "cls.", "classifier", "generator", "discriminator_predictions",
                    "vocab_transform", "vocab_layer_norm", "vocab_projector")


def model_config(config: dict) -> dict:
    """The keyword arguments BertModel needs for a Hugging Face config.json."""
    cfg = {
        "vocab_size": config["vocab_size"],
        "hidden_size": config.get("hidden_size", config.get("dim")),
        "num_hidden_layers": config.get("num_hidden_layers", config.get("n_layers")),
        "num_attention_heads": config.get("num_attention_heads", config.get("n_heads")),
        "intermediate_size": config.get("intermediate_size", config.get("hidden_dim")),
        "max_position_embeddings": config["max_position_embeddings"],
        "type_vocab_size": config.get("type_vocab_size", 2),
        "layer_norm_eps": config.get("layer_norm_eps", 1e-12),
    }
    if config.get("embedding_size"):
        cfg["embedding_size"] = config["embedding_size"]
    if config.get("model_type") == "distilbert":
        cfg["type_vocab_size"] = 0  # DistilBERT has no token-type embeddings
    return cfg


def convert_state_dict(state_dict: dict) -> dict:
    """Rename checkpoint keys to our names and drop what the encoder does not have."""
    out = {}
    for key, tensor in state_dict.items():
        key = re.sub(r"^(distilbert|bert|electra)\.", "", key)
        key = key.replace("transformer.layer.", "encoder.layer.")
        for old, new in DISTILBERT.items():
            key = key.replace(old, new)
        # The original BERT checkpoint keeps TensorFlow's LayerNorm names.
        key = key.replace("LayerNorm.gamma", "LayerNorm.weight").replace("LayerNorm.beta", "LayerNorm.bias")
        if key.endswith("position_ids") or key.startswith(SKIPPED_PREFIXES):
            continue
        out[key] = tensor
    return out


def fetch(repo_id: str) -> tuple[dict, list[str], dict]:
    """(model config, vocabulary, encoder state dict) for a Hugging Face repo."""
    config = json.loads(Path(hf_hub_download(repo_id, "config.json")).read_text())
    vocab = Path(hf_hub_download(repo_id, "vocab.txt")).read_text(encoding="utf-8").split("\n")
    if vocab and vocab[-1] == "":
        vocab.pop()
    try:
        from safetensors.torch import load_file
        weights = load_file(hf_hub_download(repo_id, "model.safetensors"))
    except Exception:  # some repos only ship a pickled state dict
        weights = torch.load(hf_hub_download(repo_id, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    return model_config(config), vocab, convert_state_dict(weights)


def load_encoder(bert: BertModel, state_dict: dict, repo_id: str) -> None:
    """Copy checkpoint weights into an encoder. Shape mismatches raise from
    load_state_dict; a key present on one side only is an error here."""
    missing, unexpected = bert.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{repo_id}: not in the checkpoint {missing[:4]}; not in the model {unexpected[:4]}")


def word_embeddings(repo_id: str) -> tuple[list[str], torch.Tensor]:
    """(vocabulary, input word-piece embedding table [vocab, width]) of a checkpoint:
    the pretrained vectors of the tokens alone, before any position, segment or context."""
    _, vocab, state_dict = fetch(repo_id)
    return vocab, state_dict["embeddings.word_embeddings.weight"].float()
