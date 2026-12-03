"""Tests for the tabular encoding of variable-length token sequences."""

import unittest

import numpy as np

from acan.lm.tabular_text import TextFeatureEncoder, TextTabularClassifier


class TextTabularEncodingTest(unittest.TestCase):
    V = 16
    A, B, C = 1, 2, 3
    FILL = np.arange(4, V)

    def sequence(self, rng, ab_first=True, with_c=True, length=None):
        n = int(rng.integers(60, 140)) if length is None else int(length)
        ids = rng.choice(self.FILL, size=n).astype(np.int64)
        at = int(rng.integers(5, n - 6))
        ids[at:at + 2] = [self.A, self.B] if ab_first else [self.B, self.A]
        if with_c:
            choices = [p for p in range(n) if p not in (at, at + 1)]
            ids[int(rng.choice(choices))] = self.C
        return ids

    def ordered_dataset(self, rng, n):
        sequences, labels = [], []
        for _ in range(n):
            ab = bool(rng.integers(0, 2))
            c = bool(rng.integers(0, 2))
            sequences.append(self.sequence(rng, ab, c))
            labels.append('yes' if (ab and c) else 'no')
        return sequences, labels

    def segment_sequence(self, rng, order=True, with_c=True, length=96):
        ids = rng.choice(self.FILL, size=length).astype(np.int64)
        chunks = np.array_split(np.arange(length), 8)
        first, second = (1, 6) if order else (6, 1)
        left = int(rng.choice(chunks[first]))
        right = int(rng.choice(chunks[second]))
        ids[left], ids[right] = self.A, self.B
        if with_c:
            choices = [p for p in range(length) if p not in (left, right)]
            ids[int(rng.choice(choices))] = self.C
        return ids

    def segment_dataset(self, rng, n):
        sequences, labels = [], []
        for _ in range(n):
            order = bool(rng.integers(0, 2))
            c = bool(rng.integers(0, 2))
            sequences.append(self.segment_sequence(rng, order, c))
            labels.append('yes' if (order and c) else 'no')
        return sequences, labels

    def test_row_is_fixed_for_variable_lengths(self):
        embeddings = np.eye(self.V, 8, dtype=np.float32)
        encoder = TextFeatureEncoder(self.V, segments=8, token_bins=self.V, ngram_bins=0,
                                     ngram_orders=(), embeddings=embeddings, eos=0)
        short = encoder.encode(self.sequence(np.random.default_rng(1), length=20))
        long = encoder.encode(self.sequence(np.random.default_rng(2), length=400))
        self.assertEqual(short.shape, long.shape)
        self.assertEqual(short.shape[0], encoder.width)
        self.assertEqual(len(encoder.feature_names), encoder.width)
        self.assertTrue(np.isfinite(short).all() and np.isfinite(long).all())

    def test_global_content_and_local_order_are_learned(self):
        rng = np.random.default_rng(7)
        train_x, train_y = self.ordered_dataset(rng, 350)
        test_x, test_y = self.ordered_dataset(rng, 150)
        hybrid = TextFeatureEncoder(self.V, segments=0, token_bins=self.V, ngram_bins=0,
                                    ngram_orders=(1, 2), ngram_vocab=[(self.A, self.B), (self.B, self.A)])
        bag = TextFeatureEncoder(self.V, segments=0, token_bins=self.V, ngram_bins=0, ngram_orders=())
        accurate = []
        for encoder in (hybrid, bag):
            model = TextTabularClassifier(encoder, max_concepts=256, seed=3).fit(train_x, train_y)
            accurate.append(float(np.mean(model.predict(test_x) == np.asarray(test_y))))
        self.assertGreaterEqual(accurate[0], .9)                 # local order + global C
        self.assertLess(accurate[1], .8)                         # counts alone cannot see A B vs B A

    def test_segment_order_and_global_content_are_learned(self):
        rng = np.random.default_rng(11)
        train_x, train_y = self.segment_dataset(rng, 1000)
        test_x, test_y = self.segment_dataset(rng, 300)
        embeddings = np.eye(self.V, 8, dtype=np.float32)
        hybrid = TextFeatureEncoder(self.V, segments=8, token_bins=self.V, ngram_bins=0,
                                    ngram_orders=(), embeddings=embeddings,
                                    segment_vocab=[self.A, self.B, self.C], segment_tokens=False)
        bag = TextFeatureEncoder(self.V, segments=0, token_bins=self.V, ngram_bins=0, ngram_orders=())
        accurate = []
        for encoder in (hybrid, bag):
            model = TextTabularClassifier(encoder, max_concepts=256, seed=5).fit(train_x, train_y)
            accurate.append(float(np.mean(model.predict(test_x) == np.asarray(test_y))))
        self.assertGreaterEqual(accurate[0], .85)                # A before B in the segment blocks
        self.assertLess(accurate[1], .8)

    def test_a_concept_model_can_be_the_feature_extractor(self):
        class DummyEncoder:
            embeddings = np.eye(16, 8, dtype=np.float32)
            dim = 8

            def encode_document(self, ids, normalize=True):
                return np.zeros((len(ids), 8), np.float32)

        class DummyModel:
            vocabulary = 16
            eos = 0
            embed_dim = 8
            groups = np.zeros(16, np.int64)
            encoder = DummyEncoder()
            levels = []

        encoder = TextFeatureEncoder.from_model(DummyModel(), segments=4, token_bins=16,
                                                ngram_bins=0, ngram_orders=())
        row = encoder.encode([1, 2, 3, 4, 5, 6])
        self.assertEqual(row.shape, (encoder.width,))
        self.assertEqual(row.shape[0], len(encoder.feature_names))
        self.assertTrue(np.isfinite(row).all())
        self.assertGreater(encoder.width, 16 + 4 * 8 + 4)        # global and segment state added


if __name__ == '__main__':
    unittest.main()
