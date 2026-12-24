"""Regression checks for the shared, streaming concept review."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from acan.core.concepts import ConceptModel, Encoder


class StreamingReviewTests(unittest.TestCase):
    def test_exact_merge_in_small_tiles_including_missing_values_and_ties(self):
        rng = np.random.default_rng(42)
        df = pd.DataFrame(rng.normal(size=(370, 9)))
        df['colour'] = rng.choice(['red', 'green', None], len(df))
        df.iloc[::7, 0] = np.nan
        m = ConceptModel(memory_budget=64 << 20)
        m.labels, m.encoder = [], Encoder().fit(df)
        data = m.encoder.transform(df)
        m._roots(data)
        k = 185
        stats = m._hard_statistics(np.arange(len(df)) % k, k, data)
        a, b = np.triu_indices(k, 1)
        ix = np.argmin(m._pair_costs(stats, a, b))
        with patch.object(m, '_pair_costs', wraps=m._pair_costs) as cost:
            self.assertEqual(m._best_merge_pair(stats), (a[ix], b[ix]))
            self.assertGreater(cost.call_count, 1)
            np.testing.assert_array_equal(np.concatenate([c.args[1] for c in cost.call_args_list]), a)
            np.testing.assert_array_equal(np.concatenate([c.args[2] for c in cost.call_args_list]), b)
        self.assertEqual(m._best_merge_pair({k: np.repeat(v[:1], 120, axis=0)
                                             for k, v in stats.items()}), (0, 1))

    def test_sparse_coarsening_conserves_each_target(self):
        counts = sparse.random(50, 32000, density=.01, random_state=3, format='csr', dtype=np.float32)
        with patch.object(sparse.csr_matrix, 'tolil', side_effect=AssertionError):
            for i, j in [(0, 49), (13, 14), (26, 3)]:
                merged = ConceptModel._count_merge_pair(counts, i, j)
                self.assertTrue(merged.has_canonical_format)
                np.testing.assert_allclose(merged.sum(axis=0), counts.sum(axis=0), rtol=1e-6)
                np.testing.assert_allclose(merged[i - int(j < i)].toarray(), (counts[i] + counts[j]).toarray())

    def test_live_reading_scores_the_same_positions_for_every_alternative(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(1200, 5))
        y = rng.integers(0, 300, len(x))
        basis = rng.normal(size=(300, 6)).astype(np.float32)
        m = ConceptModel(max_concepts=12, refine_rows=100, covariance=False)
        m.fit_chunks(lambda skip=0: iter([(x[skip:], y[skip:])]), outcome=300,
                     calibration=x[:100], calibration_outcome=y[:100], embeddings=basis)
        held = rng.normal(size=(1024, 5))
        idx = np.linspace(0, len(held) - 1, 512, dtype=np.int64)
        targets = np.full(len(held), 7)
        targets[idx] = 100
        live = m._outcome_live_nll(m.encoder.transform(held), targets)
        pred = m.predict_proba(held[idx], 'external')[0]
        np.testing.assert_allclose(pred.sum(1), 1., atol=1e-6)
        self.assertAlmostEqual(live, -np.log(pred[:, 100]).mean(), places=5)
        targets[np.setdiff1d(np.arange(len(held)), idx)] = 101
        self.assertAlmostEqual(live, m._outcome_live_nll(m.encoder.transform(held), targets), places=6)

    def test_live_pruning_is_row_local(self):
        t = np.eye(100)
        t[0] = 0.01
        together = ConceptModel._live_weights(t)
        np.testing.assert_allclose(together, t)
        np.testing.assert_array_equal(together[0], ConceptModel._live_weights(t[:1])[0])

    def test_confidence_calibration_changes_reading_only_when_supported(self):
        model = ConceptModel()
        model.projection = dict()
        t = np.tile([.9999, .0001], (1000, 1))
        p = np.eye(2)
        certain = np.zeros(len(t), dtype=int)
        self.assertEqual(model._routing_power([(t, p, certain)]), 1.)
        uncertain = certain.copy()
        uncertain[::10] = 1
        power = model._routing_power([(t, p, uncertain)])
        self.assertEqual(power, .25)
        weights = model._reading_weights(t, power)
        np.testing.assert_allclose(weights.sum(1), 1.)
        self.assertGreater(weights[0, 1], t[0, 1])
        np.testing.assert_array_equal(t[0], [.9999, .0001])

    def test_one_informative_parent_can_use_the_last_free_slot(self):
        rng = np.random.default_rng(42)
        k = 12
        group = np.repeat(np.arange(k), 600)
        x = (20 * group + rng.normal(size=len(group)))[:, None]
        y = (group + 2).astype(int)
        y[:600] = x[:600, 0] > 0
        model = ConceptModel(max_concepts=k + 1, covariance=False)
        model.encoder = Encoder().fit_chunks([x])
        model.labels = []
        data = model.encoder.transform(x)
        model._roots(data)
        model.statistics = model._hard_statistics(group, k, data)
        model.levels = [dict(table=model.statistics, mass=np.full(k, 1/k))]
        counts = sparse.csr_matrix((np.ones(len(y), np.float32), (group, y)), (k, 300))
        model.outcome = dict(counts=[counts], categories=300)
        proposal = model._propose_online_split(data, y, model._weights(0.), is_view=True)
        self.assertEqual(proposal[0]['k'], k + 1)
        self.assertEqual(proposal[0]['parent'][-1], 0)
        np.testing.assert_array_equal(proposal[0]['counts'][1:k].toarray(), counts[1:].toarray())
        self.assertEqual(model.concepts, k)  # proposal, not automatic promotion

    def test_positive_deviance_support_and_evidence_scaling(self):
        from acan.lm.tabular_text import _positive_deviance
        observed = np.array([1., 2., 4.])
        expected = np.full(3, 2.)
        score = _positive_deviance(observed, expected)
        np.testing.assert_array_equal(score[:2], 0.)
        self.assertGreater(score[-1], 0.)
        np.testing.assert_allclose(_positive_deviance(9 * observed, 9 * expected), 3 * score)

    def test_many_active_leaves_are_mixed_in_bounded_blocks(self):
        rng = np.random.default_rng(42)
        m = ConceptModel()
        p = rng.dirichlet(np.ones(9), size=617).astype(np.float32)
        weights = m._live_weights(rng.dirichlet(np.ones(len(p)), size=16))
        head = dict(prior=np.full(9, 1/9))
        with patch.object(m, '_live_head_rows', side_effect=lambda ids, _: p[ids]) as read:
            result = m._live_mixture(weights, head)
        self.assertEqual(read.call_count, 3)
        self.assertLessEqual(max(len(call.args[0]) for call in read.call_args_list), 256)
        np.testing.assert_allclose(result, weights @ p, rtol=2e-6)
