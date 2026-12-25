"""Regression checks for the training dictionary, causal blocks and tiled category reading."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from acan.core.concepts import ConceptModel, Encoder
from acan.lm.tabular_lm import TabularNextTokenModel
from acan.lm.tabular_text import CausalTabularTextEncoder


class CompositionTest(unittest.TestCase):
    def test_dictionary_is_order_independent_and_reconstructs_the_numeric_view(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(90, 4))
        x[:45] += 4.
        layer = ConceptModel(seed=3).fit(x, encoder=Encoder().fit_chunks([x]))
        mass = rng.integers(0, 10, len(x))
        values = x[:, :2]
        q, r = layer.concept_coordinates(x, values, mass)
        np.testing.assert_allclose(q.sum(1), 1., atol=1e-6)
        np.testing.assert_allclose(q, layer._level_memberships(x)[0], atol=1e-6)
        centres = ((q.T * mass) @ values) / (mass @ q)[:, None]
        np.testing.assert_allclose(q @ centres + r, values, atol=1e-6)
        rev = layer.concept_coordinates(x[::-1], values[::-1], mass[::-1])
        np.testing.assert_allclose(rev[1][::-1], r, atol=1e-6)
        with self.assertRaises(ValueError):
            layer.concept_coordinates(x, values, -mass)

    @staticmethod
    def codec():
        rng = np.random.default_rng(77)
        q = rng.dirichlet(np.ones(3), size=20)
        r = rng.normal(size=(20, 6))
        return CausalTabularTextEncoder(20, rng.normal(size=(20, 6)), coordinates=np.hstack((q, r)))

    def test_compiled_memberships_and_residuals_are_strictly_causal_across_blocks(self):
        enc = self.codec()
        ids = np.random.default_rng(8).integers(1, 20, 430)
        ids[[0, 6, 7, 80, 111, 254, 255, 256, -1]] = 0
        state = enc.initial_state()
        rows = []
        for token in ids:
            row, state = enc.step(state, token)
            rows.append(row)
        expected = np.stack(rows)
        for size in (1, 2, 17, 128, len(ids)):
            got = np.vstack([enc.compact_features_from_views(v) for _, v in enc.blocks(ids, size)])
            np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-7)
        at = enc.feature_names.index('ema_8_concept_0')
        np.testing.assert_array_equal(expected[8, at:at + 9], 0.)
        np.testing.assert_allclose(expected[9, at:at + 9], enc.coordinates[ids[8]] / 8.)
        take = [315, 17, 17, 0]
        np.testing.assert_array_equal(enc.features_document(ids, take), expected[take])
        ids[316:] = 1
        np.testing.assert_array_equal(enc.features_document(ids, take), expected[take])

    def test_training_skip_replays_prefix_and_one_symbol_has_a_prediction_row(self):
        enc = self.codec()
        m = TabularNextTokenModel(20, chunk_rows=128)
        m.causal_encoder = enc
        m._names = enc.feature_names
        ids = np.random.default_rng(32).integers(1, 20, 987)
        ids[441] = 0
        blocks = list(m._numeric_batches([ids], with_targets=True, skip=187))
        np.testing.assert_array_equal(np.vstack([x for x, _ in blocks]), enc.features_document(ids)[187:-1])
        np.testing.assert_array_equal(np.concatenate([y for _, y in blocks]), ids[188:])
        np.testing.assert_array_equal(m._numeric_rows(ids[:1], [0]), enc.features_document(ids[:1]))
        cursor = m.cursor(ids)
        self.assertLessEqual(len(cursor.state['history']), enc.max_local_order)
        self.assertFalse(hasattr(cursor, 'ids'))

    def test_training_profile_does_not_pair_separate_documents(self):
        from acan.lm.tabular_text import build_pmi_semantic_space
        model = TabularNextTokenModel(10)
        seq = [np.array([2, 3]), np.array([4, 5]), np.array([6, 7])]
        ids, starts = model._sample_tokens(lambda: iter(seq), limit=5)
        np.testing.assert_array_equal(starts, [True, False, True, False, True])
        with patch('acan.lm.tabular_text.csr_matrix', wraps=sparse.csr_matrix) as build:
            build_pmi_semantic_space(ids, 10, starts=starts)
        _, (left, right) = build.call_args_list[0].args[0]
        self.assertEqual(list(zip(left, right)), [(2, 3), (4, 5)])


class TiledReadingTest(unittest.TestCase):
    def test_one_partition_across_tiles_including_empty_leaves_and_many_parents(self):
        rng = np.random.default_rng(9)
        k, v = 75, 309
        model = ConceptModel()
        model.levels = [{}, dict(parents=rng.dirichlet(np.ones(4), size=k).T)]

        def stats(n):
            counts = sparse.csr_matrix(rng.poisson(.03, (n, v)).astype(np.float32))
            mass, distinct = model._count_mass_distinct(counts)
            return dict(counts=counts, mass=mass[:, None], distinct=distinct[:, None])

        head = dict(stats(k), prior=rng.dirichlet(np.ones(v)), kappa=2., shallow=[stats(4)],
                    embeddings=rng.normal(size=(v, 7)), target_sum=rng.normal(size=(k, 7)))
        head['counts'].data[:head['counts'].indptr[1]] = 0.
        head['counts'].eliminate_zeros()
        head['mass'][0] = head['distinct'][0] = 0.
        cols = rng.integers(v, size=470)
        weights = rng.dirichlet(np.ones(k), size=5)
        for graph in (False, True):
            for weight in (0., .25, 1.):
                head.update(graph=graph, semantic_weight=weight)
                dense = model._head_read(head)
                with patch.object(model, '_tile_width', return_value=73):
                    reading = model._prepare_reading(head)
                    self.assertFalse(isinstance(reading, np.ndarray))
                    mixed = model._mix_reading(weights, reading)
                    unit = np.eye(k)[[0, 3, 5]]
                    np.testing.assert_allclose(model._mix_reading(unit, reading), unit @ dense,
                                               rtol=1e-5, atol=1e-8)
                    np.testing.assert_allclose(mixed.sum(axis=1), 1., atol=1e-6)
                    np.testing.assert_allclose(mixed, weights @ dense, rtol=1e-5, atol=1e-8)
                    np.testing.assert_allclose(model._reading_columns(reading, cols), dense[:, cols],
                                               rtol=1e-5, atol=1e-8)
