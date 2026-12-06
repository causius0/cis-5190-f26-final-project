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

    def _ids(self, text: str) -> List[int]:
        ids: List[int] = []
        for token in basic_tokenize(text):
            ids.extend(self.wordpiece_ids(token))
        return ids

    def encode(self, text: str) -> List[int]:
        return ([self.cls] + self._ids(text))[: self.max_len - 1] + [self.sep]

    def encode_pair(self, question: str, text: str) -> List[int]:
        """[CLS] question [SEP] text [SEP]. When the pair is too long, the longer
        of the two is shortened one token at a time, as BERT's pair encoding does."""
        first, second = self._ids(question), self._ids(text)
        while len(first) + len(second) > self.max_len - 3:
            (first if len(first) > len(second) else second).pop()
        return [self.cls] + first + [self.sep] + second + [self.sep]


def pad_batch(encoded: List[List[int]]) -> torch.Tensor:
    """[batch, longest sequence] with PAD_ID where a sequence is shorter."""
    longest = max(1, max(len(ids) for ids in encoded))
    batch = torch.full((len(encoded), longest), PAD_ID, dtype=torch.long)
    for row, ids in enumerate(encoded):
        batch[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return batch


def segment_types(ids: torch.Tensor, sep: int) -> torch.Tensor:
    """Token-type ids for a padded batch of encode_pair rows: 0 up to and
    including the first [SEP], 1 after it, 0 on padding."""
    first_sep = (ids == sep).long().argmax(dim=1)
    types = (torch.arange(ids.shape[1], device=ids.device)[None, :] > first_sep[:, None]).long()
    return types * (ids != PAD_ID).long()


class BertEmbeddings(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, max_position_embeddings: int, type_vocab_size: int,
                 layer_norm_eps: float):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        # DistilBERT has no token-type embeddings; BERT adds row 0 to every token.
        self.token_type_embeddings = nn.Embedding(type_vocab_size, hidden_size) if type_vocab_size else None
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, input_ids: torch.Tensor, token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.word_embeddings(input_ids) + self.position_embeddings.weight[: input_ids.shape[1]]
        if self.token_type_embeddings is not None:
            # Segment 0 for every token when no types are given; a pair has 0 then 1.
            x = x + (self.token_type_embeddings(token_type_ids) if token_type_ids is not None
                     else self.token_type_embeddings.weight[0])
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

    def forward(self, input_ids: torch.Tensor, token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        hidden = self.embeddings(input_ids, token_type_ids)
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


class DecisionClassifier(nn.Module):
    """A Jev-style decision model on the same encoder. The headline is read
    together with a question and its candidate answers, and one head per
    question type scores every candidate; nothing is generated. ``noul`` is a
    yes/no question, ``choice`` a multiple-choice one, ``score`` an ordered
    one. ``predict`` asks the choice question and takes the top candidate, so
    class 0 is Fox News and 1 is NBC News, as in BertClassifier."""

    QUESTIONS = {
        "noul": ("Is this headline from Fox News?", ("no", "yes")),
        "choice": ("Which outlet published this headline?", ("Fox News", "NBC News")),
        "score": ("How long is this headline?", ("at most 6 words", "7 to 10 words", "11 words or more")),
    }

    def __init__(self, config: dict, tokenizer: WordPieceTokenizer):
        super().__init__()
        self.tokenizer = tokenizer
        self.bert = BertModel(**config)
        hidden = config.get("hidden_size", 768)
        self.heads = nn.ModuleDict({
            kind: nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.Tanh(), nn.Dropout(0.1),
                                nn.Linear(hidden, len(candidates)))
            for kind, (_, candidates) in self.QUESTIONS.items()})

    def encode(self, kind: str, texts) -> tuple[torch.Tensor, torch.Tensor]:
        """Token ids and segment types for one question asked about every text."""
        question, candidates = self.QUESTIONS[kind]
        prompt = question + "\n" + " | ".join(candidates)
        ids = pad_batch([self.tokenizer.encode_pair(prompt, str(text)) for text in texts])
        return ids, segment_types(ids, self.tokenizer.sep)

    def forward(self, input_ids: torch.Tensor, token_type_ids: torch.Tensor, kind: str) -> torch.Tensor:
        """A score per candidate of the question, for every text: [batch, candidates]."""
        hidden = self.bert(input_ids, token_type_ids)
        keep = (input_ids != PAD_ID).unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * keep).sum(1) / keep.sum(1)  # mean over the real tokens
        return self.heads[kind](pooled)

    @torch.no_grad()
    def predict(self, batch) -> List[int]:
        self.eval()
        ids, types = self.encode("choice", [str(text) for text in batch])
        return self(ids, types, "choice").argmax(dim=-1).tolist()


class CnnClassifier(nn.Module):
    """A text CNN (Kim, 2014) over learned token embeddings: convolution filters
    two to five tokens wide, max-pooled over the headline, then one linear
    layer. Nothing in it is pretrained; ``predict`` is what the leaderboard
    backend calls, with a batch of headline strings."""

    def __init__(self, config: dict, tokenizer: WordPieceTokenizer, num_classes: int = 2, dropout: Optional[float] = None):
        super().__init__()
        self.tokenizer = tokenizer
        self.sizes = config.get("filter_sizes", [2, 3, 4, 5])
        width, filters = config.get("embedding_size", 128), config.get("num_filters", 128)
        self.embeddings = nn.Embedding(config["vocab_size"], width, padding_idx=PAD_ID)
        self.convolutions = nn.ModuleList(nn.Conv1d(width, filters, size, padding=size - 1) for size in self.sizes)
        self.dropout = nn.Dropout(config.get("dropout", 0.5) if dropout is None else dropout)
        self.classifier = nn.Linear(filters * len(self.sizes), num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        shortest = max(self.sizes)
        if input_ids.shape[1] < shortest:  # a headline of a word or two still needs a full window
            input_ids = F.pad(input_ids, (0, shortest - input_ids.shape[1]), value=PAD_ID)
        length = input_ids.shape[1]
        embedded = self.embeddings(input_ids).transpose(1, 2)  # [batch, width, tokens]
        # 1 on real tokens, 0 on padding; a padded position scores -1e9 and never wins the max.
        keep = (input_ids != PAD_ID).unsqueeze(1).to(embedded.dtype)
        pooled = []
        for size, convolution in zip(self.sizes, self.convolutions):
            # With padding size - 1, output position p is the window that ends at token p.
            features = F.relu(convolution(embedded))[:, :, size - 1:size - 1 + length]
            pooled.append((features * keep + (keep - 1.0) * 1e9).max(dim=2).values)
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))

    @torch.no_grad()
    def predict(self, batch) -> List[int]:
        self.eval()
        encoded = [self.tokenizer.encode(str(text)) for text in batch]
        return self(pad_batch(encoded)).argmax(dim=-1).tolist()


class MlpClassifier(nn.Module):
    """A plain feed-forward network (MLP) over a bag of tokens: the embeddings
    of the headline's word pieces are averaged, so word order is lost, and
    fully connected layers with ReLU and dropout classify the average (a deep
    averaging network, Iyyer et al., 2015). Averaging embeddings is the same
    as one linear layer on a length-normalized bag-of-words vector. With
    bigram_buckets above 0, each pair of neighbouring tokens is hashed into a
    second table and averaged in too (as in fastText), which gives back a
    little local order. Nothing in it is pretrained."""

    def __init__(self, config: dict, tokenizer: WordPieceTokenizer, num_classes: int = 2):
        super().__init__()
        self.tokenizer = tokenizer
        width, dropout = config.get("embedding_size", 128), config.get("dropout", 0.3)
        self.buckets = config.get("bigram_buckets", 0)
        self.embeddings = nn.Embedding(config["vocab_size"], width, padding_idx=PAD_ID)
        self.bigrams = nn.Embedding(self.buckets, width) if self.buckets else None
        layers: List[nn.Module] = []
        size = width
        for hidden in config.get("hidden_sizes", [256]):
            layers += [nn.Dropout(dropout), nn.Linear(size, hidden), nn.ReLU()]
            size = hidden
        layers += [nn.Dropout(dropout), nn.Linear(size, num_classes)]
        self.layers = nn.Sequential(*layers)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Only the words go in the bag: [CLS], [SEP] and padding are left out.
        words = (input_ids != PAD_ID) & (input_ids != self.tokenizer.cls) & (input_ids != self.tokenizer.sep)
        keep = words.unsqueeze(-1).to(self.embeddings.weight.dtype)
        total, count = (self.embeddings(input_ids) * keep).sum(1), keep.sum(1)
        if self.bigrams is not None:
            pair = keep[:, :-1] * keep[:, 1:]  # both tokens are words
            index = (input_ids[:, :-1] * 1000003 + input_ids[:, 1:]) % self.buckets
            total, count = total + (self.bigrams(index) * pair).sum(1), count + pair.sum(1)
        return self.layers(total / count.clamp(min=1.0))  # an empty headline is the zero vector

    @torch.no_grad()
    def predict(self, batch) -> List[int]:
        self.eval()
        encoded = [self.tokenizer.encode(str(text)) for text in batch]
        return self(pad_batch(encoded)).argmax(dim=-1).tolist()


class RnnClassifier(nn.Module):
    """A bidirectional recurrent network over learned token embeddings: an LSTM
    (Hochreiter and Schmidhuber, 1997) or a GRU (Cho et al., 2014) reads the
    headline left to right and right to left, and the two final states go to
    one linear layer. The padded batch is packed, so padding never enters the
    recurrence and a headline is read the same alone or in a batch. Nothing in
    it is pretrained."""

    def __init__(self, config: dict, tokenizer: WordPieceTokenizer, num_classes: int = 2):
        super().__init__()
        self.tokenizer = tokenizer
        width, hidden = config.get("embedding_size", 128), config.get("hidden_size", 128)
        layers = config.get("num_layers", 1)
        cell = {"lstm": nn.LSTM, "gru": nn.GRU}[config.get("cell", "lstm")]
        self.embeddings = nn.Embedding(config["vocab_size"], width, padding_idx=PAD_ID)
        self.rnn = cell(width, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                        dropout=config.get("dropout", 0.5) if layers > 1 else 0.0)
        self.dropout = nn.Dropout(config.get("dropout", 0.5))
        self.classifier = nn.Linear(2 * hidden, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        lengths = (input_ids != PAD_ID).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.embeddings(input_ids), lengths, batch_first=True,
                                                   enforce_sorted=False)
        _, state = self.rnn(packed)
        final = state[0] if isinstance(state, tuple) else state  # an LSTM returns (hidden, cell)
        both = torch.cat([final[-2], final[-1]], dim=1)  # the last layer's forward and backward states
        return self.classifier(self.dropout(both))

    @torch.no_grad()
    def predict(self, batch) -> List[int]:
        self.eval()
        encoded = [self.tokenizer.encode(str(text)) for text in batch]
        return self(pad_batch(encoded)).argmax(dim=-1).tolist()


class EnsembleClassifier(nn.Module):
    """Several classifiers that share one vocabulary, each asked the same
    headlines: the mean of their class probabilities is the answer. The
    members are fine-tuned one at a time and put together by nlp/export.py;
    nothing is trained here."""

    def __init__(self, configs: List[dict], tokenizer: WordPieceTokenizer, decision: Optional[List[bool]] = None):
        super().__init__()
        self.tokenizer = tokenizer
        decision = decision or [False] * len(configs)
        self.members = nn.ModuleList(
            (DecisionClassifier if use_decision else BertClassifier)(config, tokenizer)
            for config, use_decision in zip(configs, decision))

    @torch.no_grad()
    def probabilities(self, batch) -> torch.Tensor:
        """[batch, 2] class probabilities, averaged over the members."""
        texts = [str(text) for text in batch]
        total = None
        for member in self.members:
            if isinstance(member, DecisionClassifier):
                ids, types = member.encode("choice", texts)
                logits = member(ids, types, "choice")
            else:
                logits = member(pad_batch([self.tokenizer.encode(text) for text in texts]))
            probabilities = logits.softmax(dim=-1)
            total = probabilities if total is None else total + probabilities
        return total / len(self.members)

    @torch.no_grad()
    def predict(self, batch) -> List[int]:
        self.eval()
        return self.probabilities(batch).argmax(dim=-1).tolist()
# ======================== submission code ends ========================
