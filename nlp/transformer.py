"""Transformer encoder and WordPiece tokenizer in plain PyTorch.

The leaderboard backend has no ``transformers`` package (only numpy, pandas,
torch, torchvision, scikit-learn, opencv), so the submitted ``model.py`` has
to carry its own encoder and tokenizer. Everything between the two SUBMISSION
markers needs only PyTorch and the standard library and is copied verbatim
into ``model.py`` by ``nlp/export.py``, which makes the code that trains the
model and the code that runs on the leaderboard the same code.

Parameter names follow Hugging Face (``embeddings.word_embeddings.weight``,
``encoder.layer.0.attention.self.query.weight``, ...), so pretrained BERT,
DistilBERT, MiniLM and ELECTRA checkpoints load after a key rename
(``nlp/load_pretrained.py``). ``nlp/verify.py`` checks both the tokenizer and
the encoder against Hugging Face.
"""
from __future__ import annotations

import base64
import unicodedata
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# ======================= submission code begins =======================
PAD_ID = 0  # [PAD] in every BERT WordPiece vocabulary; padding is detected by this id


def vocab_from_b85(text: str) -> List[str]:
    """The tokenizer vocabulary packed into a string literal (zlib + base85)."""
    import zlib
    return zlib.decompress(base64.b85decode(text)).decode("utf-8").split("\n")


def vocab_to_b85(vocab: List[str]) -> str:
    import zlib
    return base64.b85encode(zlib.compress("\n".join(vocab).encode("utf-8"), 9)).decode("ascii")


def _is_whitespace(char: str) -> bool:
    if char in " \t\n\r":
        return True
    return unicodedata.category(char) == "Zs"


def _is_control(char: str) -> bool:
    if char in "\t\n\r":
        return False
    return unicodedata.category(char).startswith("C")


def _is_punctuation(char: str) -> bool:
    cp = ord(char)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(char).startswith("P")


def basic_tokenize(text: str) -> List[str]:
    """BERT's uncased BasicTokenizer: clean, space out CJK characters, split on
    whitespace, lowercase, strip accents, split off punctuation."""
    cleaned = []
    for char in text:
        cp = ord(char)
        if cp == 0 or cp == 0xFFFD or _is_control(char):
            continue
        cleaned.append(" " if _is_whitespace(char) else char)
    text = "".join(cleaned)

    spaced = []
    for char in text:
        cp = ord(char)
        if (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF
                or 0x2A700 <= cp <= 0x2B73F or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF
                or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F):
            spaced.extend((" ", char, " "))
        else:
            spaced.append(char)
    text = "".join(spaced)

    tokens = []
    for token in text.strip().split():
        token = "".join(c for c in unicodedata.normalize("NFD", token.lower()) if unicodedata.category(c) != "Mn")
        current = []
        for char in token:
            if _is_punctuation(char):
                if current:
                    tokens.append(current)
                tokens.append([char])
                current = []
            else:
                current.append(char)
        if current:
            tokens.append(current)
    return ["".join(chars) for chars in tokens]


class WordPieceTokenizer:
    """BERT's uncased tokenizer. ``encode`` returns [CLS] tokens [SEP] ids, at most max_len long."""

    def __init__(self, vocab: List[str], max_len: int = 64):
        self.ids = {token: i for i, token in enumerate(vocab)}
        self.max_len = max_len
        self.pad = self.ids["[PAD]"]
        self.cls = self.ids["[CLS]"]
        self.sep = self.ids["[SEP]"]
        self.unk = self.ids["[UNK]"]
        self._pieces: Dict[str, List[int]] = {}

    def wordpiece_ids(self, token: str) -> List[int]:
        """Greedy longest-match WordPiece; a word with a piece missing from the vocabulary is [UNK]."""
        cached = self._pieces.get(token)
        if cached is not None:
            return cached
        pieces = []
        if len(token) > 100:
            pieces = [self.unk]
        else:
            start = 0
            while start < len(token):
                end = len(token)
                while start < end and (token[start:end] if start == 0 else "##" + token[start:end]) not in self.ids:
                    end -= 1
                if start == end:  # no piece fits: the whole word is unknown
                    pieces = [self.unk]
                    break
                pieces.append(self.ids[token[start:end] if start == 0 else "##" + token[start:end]])
                start = end
        self._pieces[token] = pieces
        return pieces

    def encode(self, text: str) -> List[int]:
        ids = [self.cls]
        for token in basic_tokenize(text):
            ids.extend(self.wordpiece_ids(token))
            if len(ids) >= self.max_len - 1:  # keep room for [SEP]
                break
        return ids[: self.max_len - 1] + [self.sep]


def pad_batch(encoded: List[List[int]]) -> torch.Tensor:
    """[batch, longest sequence] with PAD_ID where a sequence is shorter."""
    longest = max(1, max(len(ids) for ids in encoded))
    batch = torch.full((len(encoded), longest), PAD_ID, dtype=torch.long)
    for row, ids in enumerate(encoded):
        batch[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return batch


class BertEmbeddings(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, max_position_embeddings: int, type_vocab_size: int,
                 layer_norm_eps: float):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        # DistilBERT has no token-type embeddings; BERT adds row 0 to every token.
        self.token_type_embeddings = nn.Embedding(type_vocab_size, hidden_size) if type_vocab_size else None
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.word_embeddings(input_ids) + self.position_embeddings.weight[: input_ids.shape[1]]
        if self.token_type_embeddings is not None:
            x = x + self.token_type_embeddings.weight[0]
        return self.LayerNorm(x)


class SelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_attention_heads: int):
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden: torch.Tensor, additive_mask: torch.Tensor) -> torch.Tensor:
        batch, length, _ = hidden.shape
        width = hidden.shape[-1] // self.num_attention_heads
        q, k, v = (proj(hidden).view(batch, length, self.num_attention_heads, width).transpose(1, 2)
                   for proj in (self.query, self.key, self.value))
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=additive_mask)
        return context.transpose(1, 2).reshape(batch, length, -1)


class Attention(nn.Module):
    def __init__(self, hidden_size: int, num_attention_heads: int, layer_norm_eps: float):
        super().__init__()
        self.self = SelfAttention(hidden_size, num_attention_heads)
        self.output = nn.Module()
        self.output.dense = nn.Linear(hidden_size, hidden_size)
        self.output.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, hidden: torch.Tensor, additive_mask: torch.Tensor) -> torch.Tensor:
        self_output = self.self(hidden, additive_mask)
        return self.output.LayerNorm(self.output.dense(self_output) + hidden)


class BertLayer(nn.Module):
    def __init__(self, hidden_size: int, num_attention_heads: int, intermediate_size: int, layer_norm_eps: float):
        super().__init__()
        self.attention = Attention(hidden_size, num_attention_heads, layer_norm_eps)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(hidden_size, intermediate_size)
        self.output = nn.Module()
        self.output.dense = nn.Linear(intermediate_size, hidden_size)
        self.output.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, hidden: torch.Tensor, additive_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.attention(hidden, additive_mask)
        return self.output.LayerNorm(self.output.dense(F.gelu(self.intermediate.dense(hidden))) + hidden)


class BertModel(nn.Module):
    """The encoder below BERT, DistilBERT, MiniLM and ELECTRA: embeddings, then
    post-LayerNorm transformer layers. Takes [batch, length] token ids padded
    with PAD_ID; returns the last hidden states [batch, length, hidden]."""

    def __init__(self, vocab_size: int = 30522, hidden_size: int = 768, num_hidden_layers: int = 12,
                 num_attention_heads: int = 12, intermediate_size: int = 3072, max_position_embeddings: int = 512,
                 type_vocab_size: int = 2, layer_norm_eps: float = 1e-12, embedding_size: Optional[int] = None):
        super().__init__()
        self.embeddings = BertEmbeddings(vocab_size, embedding_size or hidden_size, max_position_embeddings,
                                         type_vocab_size, layer_norm_eps)
        # ELECTRA embeds into a smaller space and projects up; the others do not.
        self.embeddings_project = nn.Linear(embedding_size, hidden_size) if embedding_size else None
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(
            [BertLayer(hidden_size, num_attention_heads, intermediate_size, layer_norm_eps) for _ in range(num_hidden_layers)])

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.embeddings(input_ids)
        if self.embeddings_project is not None:
            hidden = self.embeddings_project(hidden)
        # Padded keys get -1e9, i.e. no attention weight; padded queries still see the real tokens.
        keep = (input_ids != PAD_ID).to(hidden.dtype)
        additive_mask = (keep - 1.0)[:, None, None, :] * 1e9
        for layer in self.encoder.layer:
            hidden = layer(hidden, additive_mask)
        return hidden


class BertClassifier(nn.Module):
    """Encoder plus a two-class head on the [CLS] state. ``predict`` is what the
    leaderboard backend calls, with a batch of headline strings."""

    def __init__(self, config: dict, tokenizer: WordPieceTokenizer, num_classes: int = 2, dropout: float = 0.1):
        super().__init__()
        self.tokenizer = tokenizer
        self.bert = BertModel(**config)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(config.get("hidden_size", 768), num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(self.bert(input_ids)[:, 0]))

    @torch.no_grad()
    def predict(self, batch) -> List[int]:
        self.eval()
        encoded = [self.tokenizer.encode(str(text)) for text in batch]
        return self(pad_batch(encoded)).argmax(dim=-1).tolist()
# ======================== submission code ends ========================
