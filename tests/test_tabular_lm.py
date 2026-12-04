"""Tests for the pure tabular next-token model."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from acan.lm.tabular_lm import TabularNextTokenModel, train_tabular_next_token
from acan.lm.unified_concept_lm import build_token_space


class TabularNextTokenTest(unittest.TestCase):
    V = 16
    A, B, C, D = 1, 2, 3, 4
    FILL = np.arange(5, V)

    def sequence(self, rng, cue, target=None, length=40):
        ids = rng.choice(self.FILL, size=length).astype(np.int64)
        ids[-2] = cue
        if target is not None:
            ids[-1] = target
        return ids

    def test_pure_tabular_model_predicts_from_the_whole_window(self):
        rng = np.random.default_rng(7)
        train = [self.sequence(rng, self.A, self.C) for _ in range(160)]
        train += [self.sequence(rng, self.B, self.D) for _ in range(160)]
        model = TabularNextTokenModel(
            self.V, token_vocab=[self.A, self.B, self.C, self.D],
            ngram_vocab=[(self.A,), (self.B,)], segments=4, window=64,
            eos=0, max_concepts=64, seed=3,
        ).fit(train)
        test = [self.sequence(rng, self.A) for _ in range(60)]
        test += [self.sequence(rng, self.B) for _ in range(60)]
        expected = [self.C] * 60 + [self.D] * 60
        predicted = [model.next_token(seq) for seq in test]
        self.assertGreaterEqual(float(np.mean(np.asarray(predicted) == expected)), .9)

    def test_semantic_target_with_ppmi_embeddings_at_32k(self):
        vocabulary = 32000
        fill = np.arange(5, vocabulary)
        rng = np.random.default_rng(5)

        def sequence(cue, target=None, length=32):
            ids = rng.choice(fill, size=length).astype(np.int64)
            ids[-2] = cue
            if target is not None:
                ids[-1] = target
            return ids

        train = [sequence(self.A, self.C) for _ in range(10)]
        train += [sequence(self.B, self.D) for _ in range(10)]
        emb = build_token_space(np.concatenate(train), vocabulary, 16, eos=0)[0]
        model = TabularNextTokenModel(
            vocabulary, token_vocab=[self.A, self.B, self.C, self.D],
            ngram_vocab=[(self.A,), (self.B,)], segments=4, window=64,
            eos=0, semantic=True, embeddings=emb, max_concepts=16, seed=0,
        ).fit(train)
        test = [sequence(self.A) for _ in range(5)] + [sequence(self.B) for _ in range(5)]
        expected = [self.C] * 5 + [self.D] * 5
        predicted = [model.next_token(seq) for seq in test]
        self.assertGreaterEqual(float(np.mean(np.asarray(predicted) == expected)), .9)

    def test_rows_are_sampled_and_generation_is_incremental(self):
        rng = np.random.default_rng(11)
        seq = rng.integers(0, self.V, size=1200).astype(np.int64)
        model = TabularNextTokenModel(
            self.V, token_vocab=list(range(self.V)), segments=8, window=1200,
            eos=0, max_concepts=32, seed=0,
        ).fit([seq], max_rows=128)
        rows, labels = model._rows([seq], max_rows=128)
        self.assertLessEqual(len(rows), 128)
        self.assertEqual(len(rows), len(labels))
        cursor = model.cursor(seq[:50])
        distribution = cursor.distribution()
        self.assertEqual(distribution.shape, (self.V,))
        self.assertAlmostEqual(float(distribution.sum()), 1.0, places=6)
        cursor.observe(int(np.argmax(distribution)))
        self.assertEqual(len(cursor.ids), 51)
        self.assertEqual(model.logp(seq, np.array([1, 10, 50])).shape, (3,))

    def test_train_save_load_and_generate(self):
        vocabulary = 32000
        fill = np.arange(5, vocabulary)
        rng = np.random.default_rng(5)

        def sequence(cue, target=None, length=32):
            ids = rng.choice(fill, size=length).astype(np.int64)
            ids[-2] = cue
            if target is not None:
                ids[-1] = target
            return ids

        train = [sequence(self.A, self.C) for _ in range(8)]
        train += [sequence(self.B, self.D) for _ in range(8)]
        model = train_tabular_next_token(
            train, vocabulary, 16, semantic=True, token_vocab=[self.A, self.B, self.C, self.D],
            ngram_vocab=[(self.A,), (self.B,)], segments=4, window=64, eos=0,
            max_concepts=16, seed=0,
        )
        prompt = sequence(self.A)[:-1]
        expected = model.next_token(prompt)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pkl'
            model.save(path)
            loaded = TabularNextTokenModel.load(path)
        self.assertEqual(loaded.next_token(prompt), expected)
        generated = loaded.generate(prompt, steps=3)
        self.assertEqual(len(generated), len(prompt) + 3)
    def test_progress_callback_is_not_saved_in_the_checkpoint(self):
        rng = np.random.default_rng(13)
        seq = rng.integers(0, self.V, size=120).astype(np.int64)
        events = []
        model = TabularNextTokenModel(
            self.V, token_vocab=list(range(self.V)), segments=4, window=128,
            eos=0, max_concepts=32, seed=0,
        ).fit([seq], progress=events.append)
        self.assertTrue(events)
        self.assertIsNone(model.model.report)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pkl'
            model.save(path)
            loaded = TabularNextTokenModel.load(path)
        self.assertIsNone(loaded.model.report)
        self.assertTrue(loaded.graph(top=4).get('nodes'))

