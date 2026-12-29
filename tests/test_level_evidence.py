"""The graph and its conditional evidence have one categorical reading."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

from acan.core.concepts import ConceptModel
from acan.lm.tabular_lm import TabularNextTokenModel


def part(raw):
    a = np.array(raw, float)
    return dict(counts=sparse.csr_matrix(a), mass=a.sum(1, keepdims=True),
                distinct=(a > 0).sum(1, keepdims=True))


class LevelEvidenceTest(unittest.TestCase):
    def test_fractional_parents_and_two_simultaneous_concepts(self):
        cm = ConceptModel()
        edges = np.array([[.25, .6], [.75, .4]])
        cm.levels = [{}, dict(parents=edges)]
        prior = np.array([.5, .5])
        upper = part([[9, 1], [1, 9]])
        head = dict(part([[4, 6], [0, 0]]), prior=prior, shallow=[upper], kappa=1.)
        w = np.array([[.2, .8], [.7, .3]])
        features = cm._level_evidence(head, w, np.arange(2))
        p = (upper['counts'].toarray() + 2 * prior) / 12
        above = edges.T @ p
        child = (head['counts'].toarray() + 2 * above) / 12
        child[1] = above[1]
        np.testing.assert_allclose(features[:, :, 0], w @ edges.T @ np.log(p / prior))
        np.testing.assert_allclose(features[:, :, 1], w @ np.log(child / above))
        alpha = [.4, -.2]
        tiled = np.column_stack([cm._level_evidence(head, w, [i], alpha) for i in range(2)])
        np.testing.assert_allclose(tiled, features @ alpha)

    def test_holdout_rejects_reversals_and_identical_distributions(self):
        cm = ConceptModel()
        x = np.eye(2)[np.arange(100) % 2]
        def calibrated(counts, y):
            head = dict(part(counts), kappa=1., prior=np.array([.5, .5]))
            head['probability'] = cm._head_read(head)
            cm._calibrate_evidence(head, [([x], y, (x, x, x))], [None])
            return head.get('evidence')
        y = x.argmax(1)
        self.assertIsNone(calibrated([[5, 5], [5, 5]], y))
        self.assertIsNone(calibrated([[9, 1], [1, 9]], np.zeros(len(y), int)))
        self.assertGreater(calibrated([[9, 1], [1, 9]], y)[0], 0.)

    def test_checkpoint_and_tiled_scores_match_the_cursor(self):
        ids = np.random.default_rng(42).integers(1, 9, 801)
        m = TabularNextTokenModel(9, seed=3)
        m.fit([ids], calibration_sequences=[ids[:201]])
        head = m.model.observed_targets['y']
        head['evidence'] = [.25] * (1 + len(head.get('shallow', ())))
        expected = m.cursor(ids[:33]).distribution()
        self.assertAlmostEqual(expected.sum(), 1.)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'test.safetensors'
            m.save(path)
            restored = TabularNextTokenModel.load(path)
            np.testing.assert_allclose(restored.distribution(ids[:33]), expected, atol=1e-6)
            cm = restored.model
            h = cm.observed_targets['y']
            cm._evidence_width = lambda *args: 2
            data = restored._numeric_rows(ids, [32])
            sym = restored._doc_sym_ctx(ids, [32])
            score = cm._reading_logp(h, h['probability'], np.array([ids[33]]),
                                     lambda sl: cm.encoder.transform(data[sl]), sym_ctx=sym)
            self.assertAlmostEqual(score[0], np.log(expected[ids[33]]), places=5)

    def test_tiny_memberships_contribute_to_single_and_batched_conditionals(self):
        cm = ConceptModel()
        cm._predictor_matrix = lambda data, label: data
        for k in (3, 32):
            cond = dict(W=np.zeros((k, 1, 1)), b=np.zeros((k, 1)))
            cond['W'][-2:, 0, 0] = [1000., 2000.]
            w = np.zeros((2, k))
            w[:, -2:] = [5e-7, 5e-6]
            w[:, 0] = 1. - w.sum(1)
            x = np.array([[1.], [2.]])
            for n in (1, 2):
                out = cm._conditional_theta(cond, x[:n], w[:n])
                np.testing.assert_allclose(out, x[:n] * .0105, rtol=1e-6)

    def test_role_projection_matches_full_metric_and_ignores_empty_context(self):
        from acan.core.discriminative import RoleMetric
        rng = np.random.default_rng(42)
        basis = rng.normal(size=(11, 5)).astype(np.float32)
        prior = np.arange(1, 12) / 66.
        metric = RoleMetric(basis, prior)
        traces = [np.zeros((3, 5)), basis[[3, 6, 8]]]
        query = metric.project(traces)
        tiles = [metric.features(query, basis, slice(i, i + 3)) for i in range(0, 11, 3)]
        values = np.concatenate(tiles, axis=1)
        np.testing.assert_array_equal(values[:, :, 0], 0.)
        x = basis.astype(float) - prior @ basis
        inv = np.linalg.inv(basis.astype(float).T @ basis / len(basis) + 1e-6 * np.eye(5))
        gram = x @ inv @ x.T
        norm = np.sqrt(np.diag(gram))
        expected = np.maximum(0., gram / np.outer(norm, norm))**2 * np.sqrt(5.)
        np.testing.assert_allclose(values[:, :, 1], expected[[3, 6, 8]], atol=2e-6)

    def test_role_trace_selection_is_joint_and_can_abstain(self):
        cm = ConceptModel()
        # Two membership columns with identical outcome distributions.
        n = 256
        y = np.arange(n) % 4
        x = np.full((n, 2), .5)
        cm._apply_reading = lambda base, *args, **kwargs: base
        basis = np.eye(4, dtype=np.float32)
        def fit(trace):
            disc = dict(E=basis, k_lags=1, horizons=(12, 64))
            h = dict(part([[1] * 4] * 2), kappa=1., prior=np.full(4, .25), discriminative=disc)
            h['probability'] = cm._head_read(h)
            sym = dict(lags=y[:, None], traces=[trace, trace])
            cm._calibrate_evidence(h, [([x], y, (x, x, x))], [sym])
            self.assertNotIn('evidence', h)
            return disc.get('role_weights')
        self.assertIsNone(fit(np.zeros((n, 4))))
        params = fit(basis[y])
        self.assertGreater(params[0], 0.)
        self.assertAlmostEqual(params[0], params[1])

    def test_combined_reading_saved_restored_and_scored_without_future_rows(self):
        from acan.core.discriminative import ConceptExponentialFamily
        ids = np.random.default_rng(42).integers(1, 9, 801)
        model = TabularNextTokenModel(9, seed=3)
        model.fit([ids], calibration_sequences=[ids[:201]])
        head = model.model.observed_targets['y']
        disc = ConceptExponentialFamily(9, 8, k_lags=model._symbolic_width,
                                        d_num=model.causal_encoder.pair_width, horizons=(12, 64))
        head['discriminative'] = disc.export_reading(s_disc=.3)
        head['discriminative']['role_weights'] = [-.1, .6]
        head['evidence'] = [.15] * (1 + len(head.get('shallow', ())))
        doc = ids[:33].copy()
        doc[15] = 0
        expected = model.logp(doc)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'roles.safetensors'
            model.save(path)
            restored = TabularNextTokenModel.load(path)
            self.assertEqual(restored._active_disc_head()['role_weights'], [-.1, .6])
            np.testing.assert_allclose(restored.logp(doc), expected, atol=1e-5)
            np.testing.assert_allclose(restored.logp(doc[16:]), expected[16:], atol=1e-5)
            cur = restored.cursor()
            for i, t in enumerate(doc[:-1]):
                cur.observe(t)
                self.assertAlmostEqual(np.log(cur.distribution()[doc[i+1]]), expected[i], places=5)
            head['discriminative']['role_weights'] = [0., np.inf]
            model.save(path)
            with self.assertRaises(ValueError):
                TabularNextTokenModel.load(path)

    def test_fixed_level_table_matches_uncached_reading_and_honours_budget(self):
        cm = ConceptModel()
        h = dict(part([[7, 3], [1, 9]]), prior=np.array([.5, .5]), kappa=1., evidence=[.4])
        weights = np.array([[.25, .75]])
        cm._memory_budget_bytes = lambda: 1024
        uncached = np.zeros((1, 2))
        cm._apply_level_evidence(h, weights, uncached)
        self.assertNotIn('_level_table', h)
        cm._memory_budget_bytes = lambda: 1 << 20
        cm._evidence_width = lambda head, rows: 1
        for sign in [1, 1, -1]:
            h['evidence'] = [sign * .4]
            scores = np.zeros_like(uncached)
            cm._apply_level_evidence(h, weights, scores)
            self.assertIn('_level_table', h)
            np.testing.assert_allclose(scores, sign * uncached)
