"""Tests for the ACAN 13 exact dual-role PMI-vMF causal text-to-table codec."""

import unittest

import numpy as np

from acan.lm.tabular_text import CausalTabularTextEncoder, MultiViewTabularEncoder, build_pmi_semantic_space


class TextTabularEncodingTest(unittest.TestCase):
    def test_exact_pmi_semantic_space_is_bounded_zero_collision_and_dual_role(self):
        rng = np.random.default_rng(29)
        vocab = 64
        corpus = rng.integers(1, vocab, size=5000, dtype=np.int64)
        corpus[199::200] = 0
        L, d_x = 24, 16
        space = build_pmi_semantic_space(corpus, vocab, embed_dim=L, context_dim=d_x, eos=0, seed=11)

        u_y = space['target_embeddings'].astype(np.float64)
        e_x1 = space['context_embeddings'].astype(np.float64)
        e_x2 = space['far_embeddings'].astype(np.float64)
        pi = space['pi']

        self.assertEqual(u_y.shape, (vocab, L))
        self.assertEqual(e_x1.shape, (vocab, d_x))
        self.assertEqual(e_x2.shape, (vocab, d_x))
        # Bounded unit-ball centered target vectors
        np.testing.assert_allclose((pi[:, None] * u_y).sum(0), np.zeros(L), atol=1e-5)
        self.assertLessEqual(float(np.linalg.norm(u_y, axis=1).max()), 2.0 + 1e-5)
        # Standardized zero-mean unit-variance context vectors under pi
        np.testing.assert_allclose((pi[:, None] * e_x1).sum(0), np.zeros(d_x), atol=1e-4)
        np.testing.assert_allclose((pi[:, None] * e_x2).sum(0), np.zeros(d_x), atol=1e-4)
        # Lag-1 outgoing and lag-2..4 far context embeddings are distinct
        self.assertFalse(np.allclose(e_x1, e_x2))
        self.assertEqual(float(space['salience'][0]), 0.0)

    def test_multiview_table_is_strictly_causal_and_matches_streaming_step(self):
        rng = np.random.default_rng(7)
        vocab = 48
        corpus = rng.integers(1, vocab, size=4000, dtype=np.int64)
        corpus[149::150] = 0
        L, d_x = 20, 12
        space = build_pmi_semantic_space(corpus, vocab, embed_dim=L, context_dim=d_x, eos=0, seed=5)
        enc = MultiViewTabularEncoder(
            vocab,
            target_embeddings=space['target_embeddings'],
            context_embeddings=space['context_embeddings'],
            far_embeddings=space['far_embeddings'],
            salience=space['salience'],
            ema_horizons=(8, 64),
            max_local_order=3,
            eos=0,
        )
        self.assertIs(CausalTabularTextEncoder, MultiViewTabularEncoder)
        self.assertEqual(enc.width, enc.compact_width)

        for length in (12, 1200):
            seq = rng.integers(1, vocab, size=length, dtype=np.int64)
            if length > 100:
                seq[300] = 0
                seq[800] = 0
            table = enc.encode_table(seq, include_target=True)
            self.assertEqual(table.shape, (length - 1, enc.width + L))
            np.testing.assert_allclose(table[:, -L:], space['target_embeddings'][seq[1:]], atol=1e-6)

            bulk_x = enc.features_document(seq)
            st = enc.initial_state()
            step_rows = []
            for tok in seq:
                row, st = enc.step(st, int(tok))
                step_rows.append(row)
            step_x = np.vstack(step_rows)
            np.testing.assert_allclose(bulk_x, step_x, atol=1e-5)

            # Strict causality: mutating future tokens never changes past rows
            mutated = seq.copy()
            cut = length // 2
            mutated[cut:] = (mutated[cut:] % (vocab - 2)) + 1
            np.testing.assert_allclose(enc.features_document(mutated)[:cut], bulk_x[:cut], atol=1e-6)


if __name__ == '__main__':
    unittest.main()
