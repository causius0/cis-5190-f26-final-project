"""The rules of nlp/transformer.py as runnable examples.

    .venv/bin/python -m unittest nlp/test_transformer.py
"""
import unittest

import torch

from nlp.transformer import BertModel, WordPieceTokenizer, basic_tokenize, pad_batch, vocab_from_b85, vocab_to_b85

# A tiny WordPiece vocabulary in the layout of bert-base-uncased.
VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "u", ".", "s", "and", "china", "strike", "historic", "##ly",
         "caf", "##é", "cafe", "its", "it", "'", "t"]


class TokenizerTest(unittest.TestCase):
    def setUp(self):
        self.tok = WordPieceTokenizer(VOCAB, max_len=12)

    def test_punctuation_becomes_its_own_token(self):
        self.assertEqual(basic_tokenize("U.S. and China!"), ["u", ".", "s", ".", "and", "china", "!"])

    def test_encode_adds_cls_and_sep(self):
        self.assertEqual(self.tok.encode("china strike"), [2, 8, 9, 3])

    def test_length_is_capped_and_keeps_sep(self):
        ids = self.tok.encode(" ".join(["china"] * 20))
        self.assertEqual((len(ids), ids[0], ids[-1]), (12, 2, 3))

    def test_a_longer_word_is_split_into_pieces(self):
        self.assertEqual(self.tok.encode("historicly"), [2, 10, 11, 3])  # "historic" + "##ly"
        self.assertEqual(self.tok.encode("historically"), [2, 1, 3])  # "##ally" is missing: the whole word is [UNK]

    def test_a_word_with_a_missing_piece_is_unknown(self):
        self.assertEqual(self.tok.encode("china zzz"), [2, 8, 1, 3])

    def test_accents_are_stripped_and_the_replacement_character_dropped(self):
        self.assertEqual(self.tok.encode("café it�s"), [2, 14, 15, 3])

    def test_vocabulary_round_trip(self):
        self.assertEqual(vocab_from_b85(vocab_to_b85(VOCAB)), VOCAB)

    def test_pad_batch(self):
        self.assertEqual(pad_batch([[2, 8, 9], [2, 8]]).tolist(), [[2, 8, 9], [2, 8, 0]])


class EncoderTest(unittest.TestCase):
    def model(self, **overrides):
        torch.manual_seed(0)
        options = dict(vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                       intermediate_size=32, max_position_embeddings=32, type_vocab_size=2)
        return BertModel(**{**options, **overrides}).eval()

    def test_padded_positions_do_not_change_the_other_tokens(self):
        model = self.model()
        with torch.no_grad():
            alone = model(torch.tensor([[2, 8, 9, 3]]))
            next_to_padding = model(torch.tensor([[2, 8, 9, 3], [2, 8, 0, 0]]))
        self.assertTrue(torch.allclose(alone[0], next_to_padding[0], atol=1e-5))

    def test_distilbert_layout_has_no_token_type_embeddings(self):
        model = self.model(type_vocab_size=0)
        self.assertIsNone(model.embeddings.token_type_embeddings)
        self.assertEqual(tuple(model(torch.tensor([[2, 8, 9, 3]])).shape), (1, 4, 16))


if __name__ == "__main__":
    unittest.main()
