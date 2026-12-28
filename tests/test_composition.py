"""Ordered composition is fitted on training rows and reused at every prefix."""
import unittest

import numpy as np

from acan.core.composition import PairLayer, compose_rows, fit_pairs, split_relevance, concept_contrasts, relation_rows
from acan.core.concepts import ConceptModel, Encoder
from acan.lm.tabular_lm import TabularNextTokenModel
from acan.lm.tabular_text import CausalTabularTextEncoder, SequenceSample


class CompositionTests(unittest.TestCase):
    def test_numeric_pair_routing_is_the_tabular_posterior(self):
        rng = np.random.default_rng(42)
        rows = np.repeat([[-2., 3., 1., 0.], [1., 0., -2., 3.]], 100, axis=0)
        rows += .02 * rng.normal(size=rows.shape)
        cm = ConceptModel(max_concepts=8, seed=3, covariance=False, restarts=1)
        cm.fit(rows, encoder=Encoder().fit_chunks([rows]))
        layer = PairLayer.from_model(cm)
        ref, _ = cm.concept_coordinates(rows, rows, np.ones(len(rows)))
        np.testing.assert_allclose(layer.route(rows), ref, atol=1e-6)
        self.assertGreater(len(layer.mass), 1)
        self.assertNotEqual(ref[0].argmax(), ref[-1].argmax())

    def test_only_supported_specificity_gets_a_score(self):
        x = np.arange(600) % 3
        parent = np.zeros_like(x)
        self.assertGreater(split_relevance(parent, x, x, 3)[0], 1.)
        self.assertEqual(split_relevance(parent, x, (np.arange(600) // 3) % 2, 2), {})
        self.assertEqual(split_relevance(parent, np.arange(600), x, 3), {})

    def test_no_pair_crosses_document_boundaries(self):
        q = np.tile(np.eye(2), (100, 1))
        self.assertFalse(fit_pairs(q, np.ones(len(q), bool), seed=1))
        reservoir = SequenceSample(41, page_size=4, capacity=2)
        for _ in range(50):
            reservoir.add([1, 0, 3])
        ids, starts = reservoir.finish(0)
        self.assertLessEqual(len(ids), 8)
        self.assertTrue(starts[0] and starts[4])
        self.assertTrue(starts[1:][ids[:-1] == 0].all())
        self.assertTrue(starts[ids == 1].all())

    @staticmethod
    def layer(width):
        centre = np.zeros((2, width))
        centre[0, 0], centre[1, width // 2] = 2., 2.
        return PairLayer(np.zeros(width), np.ones(width), np.ones(2), centre, np.ones_like(centre))

    def test_parent_uses_two_ordered_children(self):
        layers = (self.layer(4), self.layer(4))
        q = np.eye(2)[[0, 1, 1, 0, 0, 0, 1, 0]]
        state = [(None, np.zeros(2)) for _ in layers]
        rows, _ = compose_rows(q, layers, state)
        lower = layers[0].route(q.reshape(4, 4))
        upper = layers[1].route(lower.reshape(2, 4))
        np.testing.assert_allclose(rows[1::2, :2], lower)
        np.testing.assert_allclose(rows[3::4, 2:], upper)
        np.testing.assert_array_equal(rows[:3, 2:], 0.)
        np.testing.assert_array_equal(rows[6], rows[5])

    def test_second_moment_binds_attributes_and_has_no_lookahead(self):
        parent = np.array([0, 1, 1, 2, 2])
        z = concept_contrasts(parent, parent > 0, np.zeros((5, 4)))
        np.testing.assert_array_equal(z[1] + z[2], 0.)
        np.testing.assert_array_equal(z[3] + z[4], 0.)
        ids = np.array([1, 3, 2, 4, 1])
        values, state = relation_rows(z[ids], z[ids])
        expected = []
        h, cross, answer = np.zeros(4), np.zeros((4, 4)), np.zeros(4)
        for row in z[ids]:
            if np.dot(row, row) > 1e-24:
                read = row @ cross
                rn = np.linalg.norm(read)
                if rn > 1e-8:
                    answer = read / max(1., rn)
            expected.append(answer.copy())
            cross += np.outer(h, row)
            h = .875 * h + row
        np.testing.assert_allclose(values, expected, atol=1e-6)
        swapped = relation_rows(z[[1, 4, 2, 3, 1]], z[[1, 4, 2, 3, 1]])[0]
        self.assertGreater((values[-1] - swapped[-1]) @ (z[3] - z[4]), 0.)
        self.assertEqual(state[1].shape, (4, 4))

    def test_relation_readout_stays_frozen_across_10000_filler_tokens(self):
        parent = np.array([0, 1, 1, 2, 2, 0])
        z = concept_contrasts(parent, (parent > 0) & (np.arange(6) < 5), np.zeros((6, 4)))
        filler = np.full(10_000, 5, dtype=np.int64)
        ids = np.concatenate(([1, 3, 2, 4, 1], filler))
        vals, _ = relation_rows(z[ids], z[ids])
        # Exact zero decay of retrieved binding across 10,000 intervening filler tokens
        np.testing.assert_allclose(vals[-1], vals[4], atol=1e-6)
        # Single-token streaming cursor matches bulk to float32 precision
        st = None
        for t in range(12):
            v1, st = relation_rows(z[ids[t:t + 1]], z[ids[t:t + 1]], state=st)
            np.testing.assert_allclose(v1[0], vals[t], atol=1e-6)

    def test_concept_bank_zero_decay_across_10000_filler_and_eos_reset(self):
        from acan.core.composition import bank_binding_keys, concept_bank_rows, fit_concept_bank
        V = 12
        # Two concepts: {1, 2, 3} and {4, 5, 6}; unassigned filler {7, 8, 9, 10, 11}; eos = 0
        parent = np.array([-1, 0, 0, 0, 1, 1, 1, -1, -1, -1, -1, -1], dtype=np.int32)
        rng = np.random.default_rng(7)
        res = rng.standard_normal((V, 8)).astype(np.float32)
        tgt = rng.standard_normal((V, 8)).astype(np.float32)
        counts = np.full(V, 100.0)
        sal = np.ones(V, dtype=np.float32)
        sal[0] = 0.0
        bank = fit_concept_bank(parent, res, tgt, counts, sal, eos=0, alpha=0.95)
        self.assertIsNotNone(bank)
        self.assertEqual(bank.n_slots, 2)
        self.assertEqual(int(bank.slot_of[7]), -1)
        keys = bank_binding_keys(bank, d_key=16, seed=7)
        np.testing.assert_array_equal(keys[7:], 0.0)

        filler = rng.integers(7, 12, size=10_000, dtype=np.int64)
        seq = np.concatenate(([1, 5], filler))
        bulk, _ = concept_bank_rows(seq, bank, eos=0)
        # Both concept slots stay bit-for-bit intact across 10,000 filler tokens
        np.testing.assert_allclose(bulk[-1], bulk[1], atol=1e-6)
        # Updating concept 1 with token 6 does NOT decay concept 0 (token 1)
        seq2 = np.concatenate((seq, [6]))
        bulk2, _ = concept_bank_rows(seq2, bank, eos=0)
        o0, o1 = int(bank.offsets[0]), int(bank.offsets[1])
        np.testing.assert_allclose(bulk2[-1, o0:o1], bulk2[1, o0:o1], atol=1e-6)
        # Streaming cursor parity + EOS reset through CausalTabularTextEncoder
        enc = CausalTabularTextEncoder(V, tgt, far_embeddings=res, concept_bank=bank, contrasts=keys, eos=0)
        doc = np.array([1, 5, 8, 9, 6, 0, 2, 4, 10], dtype=np.int64)
        rows = enc.features_document(doc)
        np.testing.assert_allclose(rows[6:], enc.features_document(doc[6:]), atol=1e-6)
        st = enc.initial_state()
        for i, tok in enumerate(doc):
            snap, st = enc.step_views(st, int(tok))
            np.testing.assert_allclose(enc.compact_row_from_snap(snap), rows[i], atol=1e-6)

    def test_compose_hidden_scales_and_reset_relations(self):
        layers = (self.layer(14), self.layer(4))
        enc = CausalTabularTextEncoder(5, np.eye(5), coordinates=np.c_[np.eye(5, 2), np.eye(5)],
                                       layers=layers, selected=(1,), contrasts=np.eye(5)[:, 1:])
        self.assertEqual(enc.pair_width, 7)
        self.assertNotIn('concept_pair_2_0', enc.feature_names)
        self.assertIn('concept_pair_4_0', enc.feature_names)
        doc = np.array([1, 3, 2, 4, 1, 0, 3, 4, 3])
        rows = enc.features_document(doc)
        np.testing.assert_array_equal(rows[6:], enc.features_document(doc[6:]))
        state = enc.initial_state()
        for i, t in enumerate(doc):
            snap, state = enc.step_views(state, t)
            np.testing.assert_allclose(enc.compact_row_from_snap(snap), rows[i], atol=1e-6)
        np.testing.assert_allclose(np.vstack([enc.compact_features_from_views(v)
                                              for _, v in enc.blocks(doc, size=2)]), rows, atol=1e-6)

    def test_singleton_values_can_be_associated_with_a_repeated_subject(self):
        # The values have no informative siblings of their own. They are
        # attributes, not subjects, and must remain distinct after encoding.
        z = np.array([[0.], [1.], [-1.], [0.], [0.]])
        enc = CausalTabularTextEncoder(5, np.eye(5), contrasts=z)
        x = enc.encode([1, 3, 2, 4, 1])[-enc.relation_width:]
        y = enc.encode([1, 4, 2, 3, 1])[-enc.relation_width:]
        self.assertGreater(x[3] - x[4], 0.)
        np.testing.assert_allclose(x[[3, 4]], y[[4, 3]])

    def cursor_model(self):
        m = TabularNextTokenModel(5, chunk_rows=128)
        enc = CausalTabularTextEncoder(5, np.eye(5), coordinates=np.c_[np.eye(5, 2), np.eye(5)],
                                       layers=(self.layer(14), self.layer(4)))
        m.causal_encoder = enc
        enc.relevance = np.array([0., .3, .7, 0., .2])
        head = dict(E=np.eye(5, dtype=np.float32), k_lags=6, horizons=(12, 64), d=5)
        m._active_disc_head = lambda: head
        return m, enc

    def test_prefill_continues_across_tiles_and_resets_after_eos(self):
        m, enc = self.cursor_model()
        ids = np.random.default_rng(42).integers(1, 5, size=8210)
        ids[[18, 19, 8000, 8204]] = 0
        ids[8001] = 2
        expected = enc.features_document(ids)
        sym = m._doc_sym_ctx(ids)
        cursor = m.cursor(iter(ids[:8195]))
        for i in range(8194, len(ids)):
            if i > 8194:
                cursor.observe(ids[i])
            np.testing.assert_allclose(enc.compact_row_from_snap(cursor.snap), expected[i], atol=1e-6)
            np.testing.assert_array_equal(cursor.disc_sym['lags'][0], sym['lags'][i])
            for a, b in zip(cursor.disc_sym['traces'], sym['traces']):
                np.testing.assert_allclose(a[0], b[i], atol=1e-6)

    def test_cursor_resume_and_sparse_reads_agree_across_blocks(self):
        m, enc = self.cursor_model()
        ids = np.random.default_rng(4).integers(1, 5, size=513)
        ids[[18, 19, 170, 321]] = 0
        cur = m.cursor()
        rows, lags = [], []
        for v in ids[:-1]:
            cur.observe(v)
            rows.append(enc.compact_row_from_snap(cur.snap))
            lags.append(cur.disc_sym['lags'][0])
        train = list(m._numeric_batches([ids], with_targets=True, skip=105, with_symbolic=True))
        np.testing.assert_allclose(np.vstack([x for x, y, s in train]), rows[105:], atol=1e-6)
        np.testing.assert_array_equal(np.vstack([s['lags'] for x, y, s in train]), lags[105:])
        pos = [127, 5, 19, 420, 127]
        np.testing.assert_array_equal(m._doc_sym_ctx(ids, pos)['lags'], np.array(lags)[pos])
        changed = ids.copy()
        changed[128:] = 3
        np.testing.assert_array_equal(enc.encode(changed, 127), enc.encode(ids, 127))
        np.testing.assert_array_equal(m._doc_sym_ctx(changed, [127])['lags'][0], lags[127])
        long_ids = np.r_[2, np.full(300_000, 3), 0, np.full(20, 1)]
        context = m._doc_sym_ctx(long_ids, [300000, 300002, 300020])
        np.testing.assert_array_equal(context['lags'][:, -1], [2, -1, 1])
