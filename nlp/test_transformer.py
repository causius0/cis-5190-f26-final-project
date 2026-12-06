"""The rules of nlp/transformer.py as runnable examples.

    .venv/bin/python -m unittest nlp/test_transformer.py
"""
import unittest

import torch

from nlp.transformer import (BertModel, CnnClassifier, DecisionClassifier, EnsembleClassifier, MlpClassifier,
                             RnnClassifier, WordPieceTokenizer, basic_tokenize, pad_batch, segment_types, vocab_from_b85, vocab_to_b85)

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

    def test_pair_encoding(self):
        self.assertEqual(self.tok.encode_pair("china strike", "china"), [2, 8, 9, 3, 8, 3])

    def test_a_long_pair_shortens_the_longer_side_first(self):
        tight = WordPieceTokenizer(VOCAB, max_len=7)  # room for 4 tokens besides [CLS] [SEP] [SEP]
        self.assertEqual(tight.encode_pair("china strike", "china and china"), [2, 8, 9, 3, 8, 7, 3])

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

    def test_segment_types_follow_the_first_sep(self):
        ids = torch.tensor([[2, 8, 9, 3, 8, 3], [2, 8, 3, 8, 0, 0]])
        self.assertEqual(segment_types(ids, sep=3).tolist(), [[0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 0, 0]])

    @unittest.skipUnless(torch.backends.mps.is_available() or torch.cuda.is_available(), "needs a device other than the CPU")
    def test_segment_types_follow_the_input_device(self):
        # The fine-tuning loop calls it on batches that are already on the GPU.
        device = "mps" if torch.backends.mps.is_available() else "cuda"
        ids = torch.tensor([[2, 8, 9, 3, 8, 3], [2, 8, 3, 8, 0, 0]]).to(device)
        types = segment_types(ids, sep=3)
        self.assertEqual(types.device.type, ids.device.type)
        self.assertEqual(types.cpu().tolist(), [[0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 0, 0]])

    def test_decision_heads_score_every_candidate(self):
        torch.manual_seed(0)
        config = dict(vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                      intermediate_size=32, max_position_embeddings=64, type_vocab_size=2)
        model = DecisionClassifier(config, WordPieceTokenizer(VOCAB, max_len=64)).eval()
        texts = ["china strike", "china"]
        for kind, (_, candidates) in DecisionClassifier.QUESTIONS.items():
            ids, types = model.encode(kind, texts)
            self.assertEqual(tuple(model(ids, types, kind).shape), (2, len(candidates)))
        self.assertTrue(all(prediction in (0, 1) for prediction in model.predict(texts)))

    def test_an_ensemble_averages_its_members_probabilities(self):
        torch.manual_seed(0)
        config = dict(vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                      intermediate_size=32, max_position_embeddings=64, type_vocab_size=2)
        tokenizer = WordPieceTokenizer(VOCAB, max_len=64)
        ensemble = EnsembleClassifier([config, config], tokenizer, decision=[False, True]).eval()
        plain, decision = ensemble.members  # one BertClassifier, one DecisionClassifier
        self.assertEqual({key.split(".")[0] for key in ensemble.state_dict()}, {"members"})
        texts = ["china strike", "china"]
        with torch.no_grad():
            expected = (plain(pad_batch([tokenizer.encode(text) for text in texts])).softmax(-1)
                        + decision(*decision.encode("choice", texts), "choice").softmax(-1)) / 2
        got = ensemble.probabilities(texts)
        self.assertTrue(torch.allclose(got, expected, atol=1e-6))
        self.assertTrue(torch.allclose(got.sum(-1), torch.ones(2)))
        self.assertEqual(ensemble.predict(texts), got.argmax(-1).tolist())

    def test_the_cnn_ignores_padding_and_copes_with_a_very_short_headline(self):
        torch.manual_seed(0)
        tok = WordPieceTokenizer(VOCAB, max_len=12)
        config = dict(vocab_size=len(VOCAB), embedding_size=16, filter_sizes=[2, 3, 4, 5], num_filters=8)
        model = CnnClassifier(config, tok).eval()
        texts = ["china strike", "china", ""]  # "", as encoded, is shorter than the widest filter
        with torch.no_grad():
            batched = model(pad_batch([tok.encode(text) for text in texts]))
            alone = torch.cat([model(pad_batch([tok.encode(text)])) for text in texts])
        self.assertEqual(tuple(batched.shape), (3, 2))
        self.assertTrue(torch.allclose(batched, alone, atol=1e-6))
        self.assertEqual(model.predict(texts), batched.argmax(dim=-1).tolist())


    def batched_and_alone(self, model, tok, texts):
        with torch.no_grad():
            batched = model(pad_batch([tok.encode(text) for text in texts]))
            alone = torch.cat([model(pad_batch([tok.encode(text)])) for text in texts])
        return batched, alone

    def test_the_mlp_ignores_padding_and_copes_with_an_empty_headline(self):
        torch.manual_seed(0)
        tok = WordPieceTokenizer(VOCAB, max_len=12)
        for buckets in (0, 7):  # words only, then words and hashed pairs
            model = MlpClassifier(dict(vocab_size=len(VOCAB), embedding_size=16, hidden_sizes=[8, 8],
                                       bigram_buckets=buckets), tok).eval()
            texts = ["china strike historicly", "china", ""]
            batched, alone = self.batched_and_alone(model, tok, texts)
            self.assertEqual(tuple(batched.shape), (3, 2))
            self.assertTrue(torch.allclose(batched, alone, atol=1e-6))
            self.assertEqual(model.predict(texts), batched.argmax(dim=-1).tolist())

    def test_the_mlp_bag_of_words_ignores_word_order_unless_it_has_bigrams(self):
        torch.manual_seed(0)
        tok = WordPieceTokenizer(VOCAB, max_len=12)
        words = MlpClassifier(dict(vocab_size=len(VOCAB), embedding_size=16), tok).eval()
        pairs = MlpClassifier(dict(vocab_size=len(VOCAB), embedding_size=16, bigram_buckets=101), tok).eval()
        a, b = pad_batch([tok.encode("china strike")]), pad_batch([tok.encode("strike china")])
        with torch.no_grad():
            self.assertTrue(torch.allclose(words(a), words(b), atol=1e-6))
            self.assertFalse(torch.allclose(pairs(a), pairs(b), atol=1e-6))

    def test_the_rnn_ignores_padding_for_both_cells(self):
        torch.manual_seed(0)
        tok = WordPieceTokenizer(VOCAB, max_len=12)
        for cell in ("lstm", "gru"):
            model = RnnClassifier(dict(vocab_size=len(VOCAB), embedding_size=16, hidden_size=8, cell=cell), tok).eval()
            texts = ["china strike historicly and china", "china", ""]
            batched, alone = self.batched_and_alone(model, tok, texts)
            self.assertEqual(tuple(batched.shape), (3, 2))
            self.assertTrue(torch.allclose(batched, alone, atol=1e-5))
            self.assertEqual(model.predict(texts), batched.argmax(dim=-1).tolist())

    def test_the_rnn_reads_word_order(self):
        torch.manual_seed(0)
        tok = WordPieceTokenizer(VOCAB, max_len=12)
        model = RnnClassifier(dict(vocab_size=len(VOCAB), embedding_size=16, hidden_size=8), tok).eval()
        with torch.no_grad():
            self.assertFalse(torch.allclose(model(pad_batch([tok.encode("china strike")])),
                                            model(pad_batch([tok.encode("strike china")])), atol=1e-6))

if __name__ == "__main__":
    unittest.main()
