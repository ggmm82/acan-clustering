"""Regression checks for the training dictionary, causal blocks and tiled category reading."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from acan.core import innovation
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


class ProfileSamplingTest(unittest.TestCase):
    def test_queue_shuffles_original_ranges_once_and_keeps_long_documents_intact(self):
        from acan.lm.tabular_trainer import _training_pieces, _split_documents
        docs = [np.r_[np.full(n, i + 1), 0] for i, n in enumerate((4096, 301000, 5678, 8200, 153))]
        stream = np.concatenate(docs)
        pieces = _training_pieces(stream, len(stream), 0, 42, 400000, 2)
        for _ in range(2):
            seen = [doc[1:] for part in pieces() for doc in _split_documents(part, 0, 400000)]
            self.assertEqual(len(seen), len(docs))
            for actual, expected in zip(sorted(seen, key=lambda a: a[0]), docs):
                np.testing.assert_array_equal(actual, expected)

    def test_spread_calibration_excludes_every_judge_without_joining_prefixes(self):
        from acan.lm.concept_trainer import calibration_pieces, judged_pieces
        from acan.lm.corpus_data import Blocks
        blocks = object.__new__(Blocks)
        blocks.length = 5
        for n in (1, 2, 31, 32, 33, 161, 1975):
            blocks.counts = {'validation': n}
            blocks.tokens = {'validation': np.repeat(np.arange(n), 6)}
            tune, judge = judged_pieces(blocks, 16, disjoint=True)
            selected = calibration_pieces(blocks, 16)
            if n == 1:
                self.assertIsNone(selected)
                self.assertEqual(len(tune[0]) + len(judge[0]), 6)
                continue
            pool = np.setdiff1d(np.arange(n), [doc[0] for doc in judge])
            want = pool[np.linspace(0, len(pool) - 1, min(len(pool), 128), dtype=int)]
            np.testing.assert_array_equal(np.array(selected), np.repeat(want[:, None], 6, axis=1))

    def test_population_includes_rare_tail_and_preserves_real_contexts(self):
        from acan.lm.tabular_text import profile_events
        docs = [np.tile([1, 2, 1, 3], 100), np.arange(4, 25), np.array([4, 0, 7])]
        windows, mass = profile_events(iter(docs), 28, 0, 11, limit=9)
        np.testing.assert_array_equal(mass, np.bincount(np.concatenate(docs), minlength=28))
        self.assertSetEqual(set(windows[:, 0]), set(np.flatnonzero(mass)))
        self.assertLessEqual(len(windows), 9 + np.count_nonzero(mass))
        self.assertEqual(len(windows[windows[:, 0] == 24]), 1)
        np.testing.assert_array_equal(windows[windows[:, 0] == 24][0], [24, 23, 22, 21, 20])
        np.testing.assert_array_equal(windows[windows[:, 0] == 4][:, 1:], 0)
        again = profile_events(iter(docs), 28, 0, 11, limit=9)
        np.testing.assert_array_equal(windows, again[0])

    def test_exact_when_all_positions_fit_and_no_pairs_cross_boundaries(self):
        from acan.lm.tabular_text import profile_events, build_pmi_semantic_space
        docs = [np.array([1, 2, 0, 3, 4]), np.array([5, 6, 7, 8, 9])]
        events = profile_events(docs, 10, 0, 10, limit=10)
        with patch('acan.lm.tabular_text.csr_matrix', wraps=sparse.csr_matrix) as build:
            build_pmi_semantic_space([], 10, events=events)
        weights, (left, right) = build.call_args_list[0].args[0]
        self.assertEqual(list(zip(left, right)), [(1, 2), (2, 0), (3, 4), (5, 6), (6, 7),
                                                   (7, 8), (8, 9), (11, 0), (15, 7), (16, 8),
                                                   (17, 9), (15, 8), (16, 9), (15, 9)])
        np.testing.assert_allclose(weights, [1.] * 7 + [.5] * 4 + [.25] * 2 + [.15])

    def test_missing_evidence_has_distinct_inputs_and_no_spurious_target_preference(self):
        from acan.lm.tabular_text import profile_events, build_pmi_semantic_space
        docs = [np.tile([1, 2, 3, 2, 1, 5], 30)]
        events = profile_events(docs, 80, 0, 10, limit=16)
        space = build_pmi_semantic_space([], 80, events=events, seed=10, embed_dim=8)
        x, y = space['context_embeddings'][6:], space['target_embeddings'][6:]
        self.assertEqual(len(np.unique(x, axis=0)), len(x))
        np.testing.assert_allclose(y, np.broadcast_to(y[0], y.shape), atol=1e-6)

    def test_no_associations_do_not_generate_artificial_targets(self):
        from acan.lm.tabular_text import profile_events, build_pmi_semantic_space
        events = profile_events([[1], [2], [3]], 8, 0, 10)
        space = build_pmi_semantic_space([], 8, events=events)
        np.testing.assert_array_equal(space['target_embeddings'], 0)
        self.assertEqual(len(np.unique(space['context_embeddings'], axis=0)), 8)

    def test_calibration_spans_the_held_documents_and_never_uses_a_target_in_its_row(self):
        model = TabularNextTokenModel(20)
        model.causal_encoder = CompositionTest.codec()
        docs = [np.arange(1, 13), np.arange(5, 20)]
        x, y = model._collect_calibration(docs, limit=5)
        indices = np.linspace(0, 24, 5, dtype=np.int64)
        expected = np.vstack([model.causal_encoder.features_document(doc[:-1]) for doc in docs])
        np.testing.assert_array_equal(x, expected[indices])
        np.testing.assert_array_equal(y, np.concatenate([d[1:] for d in docs])[indices])

    def test_sampling_weights_reconstruct_the_relative_mass_of_each_symbol(self):
        from acan.lm.tabular_text import build_pmi_semantic_space
        windows = np.array([[1, 2, 0, 0, 0], [1, 3, 0, 0, 0], [3, 4, 0, 0, 0]], np.int32)
        counts = np.array([0, 99, 0, 1, 0])
        with patch('acan.lm.tabular_text.csr_matrix', wraps=sparse.csr_matrix) as build:
            build_pmi_semantic_space([], 5, events=(windows, counts))
        weights, (_, right) = build.call_args_list[0].args[0]
        np.testing.assert_allclose(np.bincount(right, weights, minlength=5), 3 * counts / 100)


class ReadingCalibrationTest(unittest.TestCase):
    def test_graph_frequency_and_local_tilt_match_the_full_softmax_newton_step(self):
        rng = np.random.default_rng(42)
        n, v = 4096, 9
        prior = rng.dirichlet(np.ones(v))
        p = rng.dirichlet(2 * np.ones(v), size=6)
        weights = np.eye(6)[rng.integers(6, size=n)]
        direction = rng.normal(size=(n, 3)).astype(np.float32)
        basis = rng.normal(size=(v, 3)).astype(np.float32)
        head = dict(prior=prior, probability=p)
        log_prior = np.broadcast_to(np.log(prior), (n, v))
        x = np.stack([np.log(weights @ p) - log_prior, .4 * (direction @ basis.T), log_prior], axis=2)
        def probabilities(scales):
            out = np.exp(x @ scales)
            return out / out.sum(1, keepdims=True)
        truth = probabilities([.8, 1.25, .6])
        y = (rng.random((n, 1)) > truth.cumsum(1)).sum(1)
        forecast = probabilities(np.ones(3))
        mu = np.einsum('nv,nvk->nk', forecast, x)
        gradient = np.sum(mu - x[np.arange(n), y], axis=0)
        residual = x - mu[:, None, :]
        hessian = np.einsum('nv,nvi,nvj->ij', forecast, residual, residual)
        expected = 1. - np.linalg.solve(hessian, gradient)
        model = ConceptModel()
        result, loss = model._joint_reading_step(weights, head, direction, y, basis, .4, 1.)
        np.testing.assert_allclose(result, expected, rtol=1e-5)
        self.assertAlmostEqual(loss, -np.log(probabilities(result)[np.arange(n), y]).mean(), places=6)
        self.assertIsNone(model._joint_reading_step(weights, head, direction * 0, y, basis, .4, 1.))
        # A balanced sample from the current reading should not change it.
        y0 = (rng.random((n, 1)) > forecast.cumsum(1)).sum(1)
        self.assertIsNone(model._joint_reading_step(weights, head, direction, y0, basis, .4, 1.))


    def test_complement_is_uncorrelated_with_the_projection_and_adds_over_chunks(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(4096, 9)).astype(np.float32)
        x[:, 2] += x[:, 0]
        b = np.eye(9, 2)
        y = (x[:, 5] > 0).astype(int)
        self.assertIsNone(innovation.allocate(b, 10**6, 1024))
        stats = innovation.allocate(b, 3, 1 << 20)
        for sl in (slice(0, 513), slice(513, 3333), slice(3333, None)):
            innovation.accumulate(stats, x[sl], y[sl])
        np.testing.assert_array_equal(stats['count'], np.bincount(y, minlength=3))
        np.testing.assert_allclose(stats['gram'], x.T @ x, atol=.003)
        fitted = innovation.factor(stats, b)
        cov = np.cov(x.T, bias=True)
        h = cov + np.trace(cov) / 9 * np.sqrt(9 / len(y)) * np.eye(9)
        f = fitted['transform']
        np.testing.assert_allclose(f.T @ h @ b, 0., atol=1e-5)
        np.testing.assert_allclose(f.T @ h @ f, np.eye(7), atol=1e-5)
        rows = innovation.coordinates(x, fitted)
        scores = rows @ fitted['basis'].T
        np.testing.assert_array_equal(scores[:, 2], 0.)
        self.assertLessEqual(np.abs(scores).max(), 1.)
        self.assertGreater((scores.argmax(1) == y).mean(), .94)
        self.assertIsNone(innovation.factor(innovation.allocate(b, 3, 1 << 20), b))

    def test_the_complement_must_improve_the_calibrated_reading(self):
        rng = np.random.default_rng(17)
        n, v = 4096, 6
        weights = rng.dirichlet(np.ones(5), size=n)
        p = rng.dirichlet(np.ones(v), size=5)
        local = rng.normal(size=(n, 2)).astype('f')
        basis = rng.normal(size=(v, 2)).astype('f')
        z = rng.normal(size=(n, 1)).astype('f')
        code = np.linspace(-1, 1, v, dtype='f')[:, None]
        pred = np.log(weights @ p) + .2 * (local @ basis.T)
        head = dict(probability=p, prior=rng.dirichlet(np.ones(v)))
        for sign in [1, -1]:
            truth = np.exp(pred + sign * .65 * (z @ code.T))
            truth /= truth.sum(1, keepdims=True)
            y = (rng.random((n, 1)) > truth.cumsum(1)).sum(1)
            step = ConceptModel()._joint_reading_step(weights, head, local, y, basis, .2, 1., extra=(z, code))
            self.assertEqual(step is not None and len(step[0]) == 4, sign > 0)


class TiledReadingTest(unittest.TestCase):
    def test_scoring_reuses_each_tile_across_contexts_including_the_global_normalizer(self):
        rng = np.random.default_rng(42)
        k, v = 7, 29
        x = rng.normal(size=(520, 3))
        y = rng.integers(v, size=len(x))
        model = ConceptModel()
        model.encoder = Encoder().fit_chunks([x])
        model.labels = []
        counts = sparse.csr_matrix(rng.poisson(.5, (k, v)).astype(np.float32))
        mass, distinct = model._count_mass_distinct(counts)
        head = dict(counts=counts, mass=mass[:, None], distinct=distinct[:, None],
                    prior=rng.dirichlet(np.ones(v)), kappa=2., categories=np.arange(v))
        model.observed_targets = {'y': head}
        with patch.object(model, '_tile_width', return_value=8):
            head['probability'] = model._prepare_reading(head)
        def route(data, head):
            return np.full((len(data[0]), k), 1. / k), data[0].astype(np.float32)
        for beta, powers in ((0., None), (8., None), (8., (.85, 1.15))):
            head['conditional'] = dict(beta=beta, basis=rng.normal(size=(v, 3)).astype(np.float32), powers=powers)
            with patch.object(model, '_conditional_route', side_effect=route), \
                    patch.object(model, '_route', side_effect=lambda _, data, w: (route(data, head)[0],)), \
                    patch.object(model, '_seen', side_effect=lambda data: (data,)), \
                    patch.object(model, '_weights', return_value=None):
                model.statistics = {}
                expected = np.log(model.predict_proba(x, 'y')[0][np.arange(len(x)), y])
                with patch.object(model, '_reading_columns', wraps=model._reading_columns) as read:
                    actual = model.observed_logp(x, 'y', y)
                self.assertEqual(read.call_count, 4)
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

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
