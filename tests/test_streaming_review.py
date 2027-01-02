"""Regression checks for the shared, streaming concept review."""
from tempfile import TemporaryDirectory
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

    def test_graph_calibration_uses_more_rows_without_touching_judgment_targets(self):
        rng = np.random.default_rng(42)
        m = ConceptModel(max_concepts=8, covariance=False, refine_rows=100)
        x = rng.normal(size=(800, 3))
        y = rng.integers(0, 300, size=len(x))
        m.fit_chunks(lambda skip=0: iter([(x[skip:], y[skip:])]), outcome=300,
                     calibration=x[:100], calibration_outcome=y[:100])
        held = m.encoder.transform(rng.normal(size=(4110, 3)))
        values = rng.integers(0, 300, size=4110)
        values[::300] = -1
        fit, judge = m._review_indices(np.flatnonzero(values >= 0), large=True)
        self.assertEqual((len(fit), len(judge)), (2048, 2048))
        self.assertFalse(np.intersect1d(fit, judge).size)
        batches = list(m._graph_batches(held, values, fit))
        self.assertEqual([len(t) for t, _ in batches], [512] * 4)
        np.testing.assert_array_equal(np.concatenate([v for _, v in batches]), values[fit])
        with patch.object(m, '_live_mixture', wraps=m._live_mixture) as mixture:
            live = m._outcome_live_nll(held, values)
        self.assertEqual(len(mixture.call_args.args[0]), 512)
        values[judge] = 0
        self.assertAlmostEqual(live, m._outcome_live_nll(held, values), places=6)
        restricted = m._rows_at(held, fit)
        self.assertAlmostEqual(live, m._outcome_live_nll(restricted, values[fit], review_sample=True), places=6)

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
        layers = [(p, *model._count_mass_distinct(p))]
        prior = np.full(2, .5)
        self.assertEqual(model._calibrate_graph(layers, prior, [(t, certain)], (0.,)), (0., 1.))
        uncertain = certain.copy()
        uncertain[::10] = 1
        _, power = model._calibrate_graph(layers, prior, [(t, uncertain)], (0.,))
        self.assertEqual(power, .25)
        weights = model._reading_weights(t, power)
        np.testing.assert_allclose(weights.sum(1), 1.)
        self.assertGreater(weights[0, 1], t[0, 1])
        np.testing.assert_array_equal(t[0], [.9999, .0001])

    def test_parent_smoothing_and_confidence_minimize_one_loss(self):
        m = ConceptModel()
        m.projection = {}
        m.levels = [dict(), dict(parents=np.ones((1, 2)))]
        counts = sparse.csr_matrix([[80., 20.], [1., 99.]])
        layers = [(c, *m._count_mass_distinct(c)) for c in (np.array([[81., 119.]]), counts)]
        grid = (1., 8., 32., 64.)
        t = np.tile([[.9999, .0001], [.15, .85]], (2000, 1))
        prior = np.array([.4, .6])
        target_probabilities = np.array([[80. + 8. * .4, 20. + 8. * .6],
                                         [1. + 8. * .4, 99. + 8. * .6]]) / 108.
        truth = m._reading_weights(t, .25) @ target_probabilities
        y = (np.random.default_rng(42).random(len(t)) > truth[:, 0]).astype(int)
        kappa, power = m._calibrate_graph(layers, prior, [(t, y)], grid)
        self.assertEqual(power, .25)
        self.assertLess(kappa, 32.)

    def test_split_signal_discounts_accidental_grouping_and_unique_outcomes(self):
        x = np.tile([[-1.], [1.]], (40, 1))
        y = np.tile([0, 1], 40)
        # Same entropy, different information in the predictors.
        self.assertAlmostEqual(ConceptModel._split_signal(x, y, 80), 1. - 1. / 79)
        self.assertEqual(ConceptModel._split_signal(x, np.repeat([0, 1], 40), 80), 0.)
        self.assertEqual(ConceptModel._split_signal(x, np.arange(80), 80), 0.)
        self.assertEqual(ConceptModel._split_signal(x, y - 1, 80), 0.)

    def test_operator_prior_follows_fractional_paths(self):
        m = ConceptModel()
        m.outcome = dict(categories=300)
        upper = np.array([[.25, 1., 0.], [.75, 0., 1.]])
        lower = np.array([[.4, .2], [.4, .8], [.2, 0.]])
        m.levels = [dict(), dict(parents=upper)]
        candidate = dict(cond={}, parents=lower)
        prior = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
        with patch.object(m, '_solve_conditional', return_value=dict(W=prior)):
            m._inherit_operators(candidate, dict(level=0))
        op = candidate['cond']
        np.testing.assert_allclose(op['prior_W'][op['prior_map']],
                                   np.einsum('ij,ikl->jkl', upper @ lower, prior), rtol=1e-6)

    def test_review_scores_the_normalized_conditional_law_on_disjoint_rows(self):
        rng = np.random.default_rng(16)
        x = rng.normal(size=(2400, 4))
        y = (x[:, 0] > 0).astype(int)
        m = ConceptModel(max_concepts=4, covariance=False, refine_rows=100)
        m.fit_chunks(lambda skip=0: iter([(x[skip:], y[skip:])]), outcome=2,
                     calibration=x[:100], calibration_outcome=y[:100], embeddings=m._unit_simplex_basis(2))
        held = rng.normal(size=(400, 4))
        targets = (held[:, 0] > 0).astype(int)
        m._outcome_live_nll(m.encoder.transform(held[:200]), targets[:200])
        head = m._live_head
        self.assertIsNotNone(head['conditional'])
        data = m.encoder.transform(held[200:])
        scored = m._reading_logp(head, m._live_reading(head), targets[200:], lambda sl: m._rows_at(data, sl))
        p = m.predict_proba(held[200:], 'external')[0]
        np.testing.assert_allclose(scored, np.log(p[np.arange(200), targets[200:]]), atol=1e-6)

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

    def test_saturated_level_can_exchange_redundant_siblings_for_a_predictive_split(self):
        rng = np.random.default_rng(42)
        k = 12

        def sample(n):
            group = np.repeat(np.arange(k), n)
            x = (20 * group + rng.normal(size=len(group)))[:, None]
            y = np.minimum(group + 2, k)  # only the final two predict the same outcome
            y[:n] = x[:n, 0] > 0
            return group, x, y

        group, x, y = sample(600)
        m = ConceptModel(max_concepts=k, covariance=False)
        m.encoder = Encoder().fit_chunks([x])
        m.labels, m.above = [], None
        data = m.encoder.transform(x)
        m._roots(data)
        m.statistics = m._hard_statistics(group, k, data)
        m.levels = [dict(table=m.statistics.copy(), statistics=m.statistics, mass=np.full(k, 1/k))]
        counts = sparse.csr_matrix((np.ones(len(y), np.float32), (group, y)), (k, 300))
        m.outcome = dict(counts=[counts], categories=300)
        m.candidates = m._propose_online_split(data, y, m._weights(0.), is_view=True)
        cand, = m.candidates
        self.assertTrue(cand['replace'])
        self.assertEqual(cand['k'], k)
        self.assertIn(np.flatnonzero(cand['parent'][1:] == 0).item() + 1, (k - 2, k - 1))
        np.testing.assert_allclose(cand['statistics']['C'].sum(), len(y))
        np.testing.assert_array_equal(cand['counts'].sum(axis=0), counts[1:].sum(axis=0))
        _, xn, yn = sample(1600)
        old_stat = cand['statistics']
        batch = m.encoder.transform(xn)
        post = m._route(old_stat, batch, m._weights(0.))[0]
        expected = m._statistics(post, batch)
        m._add_outcome(batch, yn, identity=False)
        for key in ('C', 'U', 'Q'):
            np.testing.assert_allclose(cand['statistics'][key], old_stat[key] + expected[key])
        _, xc, yc = sample(300)
        # Reversed held-out evidence must not install even the donor merge.
        wrong = yc.copy()
        wrong[:300] = 1 - wrong[:300]
        # Keep all calibration targets identical. Only independent rows
        # can distinguish these two decisions.
        fit, _ = m._review_indices(np.arange(len(yc)), large=True)
        wrong[fit] = yc[fit]
        self.assertFalse(m._outcome_review(m.encoder.transform(xc), wrong))
        self.assertEqual(len(m.levels), 1)
        self.assertIsNot(m.statistics, cand['statistics'])
        self.assertTrue(m._outcome_review(m.encoder.transform(xc), yc))
        self.assertIs(m.statistics, cand['statistics'])
        self.assertEqual(len(m.levels), 1)
        self.assertEqual(m.concepts, k)
        self.assertIsNone(m.levels[0]['parents'])
        self.assertEqual(m.outcome['counts'][0].sum(), len(y) - 600 + len(yn))

    def test_dense_exchange_preserves_ancestors_and_conditional_moments(self):
        rng = np.random.default_rng(42)
        k = 6
        group = np.repeat(np.arange(k), 300)
        x = (20 * group + rng.normal(size=len(group)))[:, None]
        y = np.minimum(group + 2, k)
        y[:300] = x[:300, 0] > 0
        m = ConceptModel(max_concepts=k, covariance=False)
        m.encoder = Encoder().fit_chunks([x])
        m.labels, m.above = [], None
        data = m.encoder.transform(x)
        m._roots(data)
        m.statistics = m._hard_statistics(group, k, data)
        edges = np.eye(2)[:, np.arange(k) // 3]
        m.levels = [dict(mass=np.full(2, .5)),
                    dict(table=m.statistics.copy(), statistics=m.statistics,
                         mass=np.full(k, 1/k), parents=edges)]
        counts = np.zeros((k, k + 1))
        np.add.at(counts, (group, y), 1.)
        cond = m._init_cond_stats(m._unit_simplex_basis(k + 1), level=1, k=k)
        m._add_cond_stats(cond, None, data, y, np.ones(len(y), bool), t_override=group)
        m.outcome = dict(counts=[edges @ counts, counts], categories=k + 1, cond=cond)
        cand, = m._propose_online_split(data, y, m._weights(0.), is_view=True)
        (i, j), = cand['unions']
        self.assertEqual({i, j}, {4, 5})
        np.testing.assert_array_equal(cand['parents'], edges[:, cand['parent']])
        for key in ('C', 'Ux', 'Uy', 'Mxx', 'Mxy'):
            np.testing.assert_allclose(cand['cond'][key][i], cond[key][i] + cond[key][j])
            np.testing.assert_array_equal(cand['cond'][key][[0, j]], 0.)
        np.testing.assert_array_equal(cand['counts'][i], counts[i] + counts[j])
        np.testing.assert_array_equal(cand['counts'][[0, j]], 0.)

    def test_parent_shares_follow_training_overlap_across_batches_only(self):
        cand = dict(parents=np.array([[1., 1., 0.], [0., 0., 1.]]))
        m = ConceptModel()
        m._observe_parents(cand, np.array([0, 0, 1]), np.array([0, 1, 0]))
        m._observe_parents(cand, np.array([1, 0, 1]), np.array([0, 1, 0]))
        links = m._measured_parents(cand)
        np.testing.assert_array_equal(links, [[.25, 1., 0.], [.75, 0., 1.]])
        np.testing.assert_array_equal(links, m._measured_parents(cand))
        m._observe_parents(cand, np.array([0, 0]), np.array([0, 0]))
        np.testing.assert_array_equal(m._measured_parents(cand), [[.5, 1., 0.], [.5, 0., 1.]])
        self.assertIsNone(m._hard_parent_index(links))
        # A sparse fractional link must produce the same mixture as the full matrix.
        matrix = np.eye(128)
        matrix[:2, :3] = links
        matrix[2, 2] = 0.
        values = np.arange(128 * 7).reshape(128, 7).astype(float)
        operator = m._parent_operator(matrix)
        self.assertTrue(sparse.issparse(operator))
        np.testing.assert_allclose(m._apply_parents(operator, values, np.float32), matrix.T @ values)
        single = m._parent_operator(np.eye(3)[:, [1, 0, 0, 2]])
        np.testing.assert_array_equal(single, [1, 0, 0, 2])

    def test_incremental_parent_estimates_use_actual_routes_not_the_split_seed(self):
        m = ConceptModel(covariance=False)
        x = np.arange(12, dtype=float)[:, None]
        m.encoder = Encoder().fit_chunks([x])
        m.labels, m.above, m.cross = [], None, None
        data = m.encoder.transform(x)
        m._roots(data)
        parent = np.repeat([0, 1], 6)
        child = np.repeat([0, 1, 2], 4)
        m.statistics = m._hard_statistics(parent, 2, data)
        m.levels = [dict(statistics=m.statistics, mass=np.full(2, .5))]
        m.outcome = dict(counts=[np.zeros((2, 2))], categories=2)
        stats = m._hard_statistics(child, 3, data)
        cand = dict(online=True, k=3, statistics=stats, total=0, counts=np.zeros((3, 2)),
                    table={k: np.zeros_like(v) for k, v in stats.items()},
                    parents=np.eye(2)[:, [0, 0, 1]])
        m.candidates = [cand]
        m._add_outcome(data, np.zeros(len(x), int), identity=False)
        np.testing.assert_allclose(m._measured_parents(cand), [[1., .5, 0.], [0., .5, 1.]])
        self.assertEqual(cand['overlap'].sum(), len(x))

    def test_fractional_ancestry_preserves_the_calibrated_posterior(self):
        m = ConceptModel()
        a = np.array([[.25, 0., 1.], [.75, 1., 0.]])
        b = np.eye(3)[:, [0, 1, 2, 1, 2]]
        m.levels = [dict(), dict(parents=a), dict(parents=b)]
        weights = m._reading_weights(np.array([[.64, .16, .04, .16, 0.]]), .5)
        cache = {}
        for _ in range(2):
            ancestor = m._ancestor_weights(weights, 0, cache)
            np.testing.assert_allclose(ancestor, weights @ b.T @ a.T)
            np.testing.assert_allclose(ancestor.sum(1), 1.)
        self.assertIs(m._ancestor_weights(weights, 2), weights)
        m.levels[1]['parents'] = None
        self.assertIsNone(m._ancestor_weights(weights, 0))

    def test_all_held_events_decide_the_final_tilt_in_bounded_tiles(self):
        # The old 1024-row subsample favours the wrong sign on this stream.
        n = 4096
        targets = np.ones(n, dtype=int)
        targets[np.linspace(0, n - 1, 1024, dtype=int)] = 0
        directions = {1.: np.ones((n, 1)), 2.: -np.ones((n, 1))}
        basis = np.array([[-1.], [1.]])
        m = ConceptModel()
        with patch.object(m, '_conditional_grid_ll', wraps=m._conditional_grid_ll) as scores:
            winner = m._calibrate_conditional(np.ones((n, 1)), np.array([[.5, .5]]),
                                              directions, targets, basis, (.5, 2.), 1.)
        self.assertEqual(winner, (1., .5))
        self.assertEqual(sum(len(call.args[0]) for call in scores.call_args_list), 2 * n)
        self.assertLessEqual(max(len(call.args[0]) for call in scores.call_args_list), 256)

    def test_calibration_keeps_rare_events_on_the_inference_log_scale(self):
        m = ConceptModel()
        p = np.array([0., 1e-42, .5], dtype=np.float32)
        expected = np.log(np.maximum(p.astype(np.float64), 1e-300))
        m._log_base_inplace(p)
        np.testing.assert_allclose(p, expected, rtol=1e-6)
        weights = np.array([[1., 1e-80], [.5, .5]])
        with patch.object(m, '_conditional_grid_ll', wraps=m._conditional_grid_ll) as scores:
            m._calibrate_conditional(weights, np.eye(2), {1.: np.ones((2, 1))},
                                     np.ones(2, dtype=int), np.ones((2, 1)), (1.,), 1.)
            np.testing.assert_allclose(scores.call_args.args[0][:, 1], np.log([1e-80, .5]), rtol=1e-6)

    def test_positive_deviance_support_and_evidence_scaling(self):
        from acan.lm.tabular_text import _positive_deviance
        observed = np.array([1., 2., 4.])
        expected = np.full(3, 2.)
        score = _positive_deviance(observed, expected)
        np.testing.assert_array_equal(score[:2], 0.)
        self.assertGreater(score[-1], 0.)
        np.testing.assert_allclose(_positive_deviance(9 * observed, 9 * expected), 3 * score)

    def test_live_multiple_parents_have_one_denominator_across_vocabulary_tiles(self):
        rng = np.random.default_rng(42)
        m = ConceptModel()
        v, k = 59, 11
        parents = rng.dirichlet(np.ones(6), size=k).T
        m.levels = [dict(), dict(parents=parents)]
        counts = [sparse.csr_matrix(rng.poisson(.5, (n, v)).astype('f')) for n in (6, k)]
        stats = [(c, *m._count_mass_distinct(c)) for c in counts]
        head = dict(prior=rng.dirichlet(np.ones(v)).astype('f'), kappa=2., parents=[None, parents],
                    lv_stats=stats, sem_basis=rng.normal(size=(v, 3)).astype('f'), cache={})
        weights = m._live_weights(np.eye(k))
        expected = m._live_mixture(weights, head)
        with patch.object(m, '_tile_width', return_value=7), \
                patch.object(m, '_parent_operator', wraps=m._parent_operator) as compile_links:
            tiled = m._live_mixture(weights, head)
        self.assertEqual(compile_links.call_count, 1)
        np.testing.assert_allclose(tiled, expected, rtol=2e-5, atol=1e-7)
        np.testing.assert_allclose(tiled.sum(1), 1., atol=1e-6)

    def test_probe_snapshot_reuses_exact_tiles_only_until_training_resumes(self):
        rng = np.random.default_rng(42)
        m = ConceptModel()
        v, k = 59, 11
        x = rng.normal(size=(k, 2))
        m.encoder = Encoder().fit(pd.DataFrame(x))
        m.labels = []
        m.above = None
        m.levels = [{}]
        m._roots(m.encoder.transform(x))
        m.statistics = m._statistics(np.eye(k), m.encoder.transform(x))
        c = sparse.csr_matrix(rng.poisson(.5, (k, v)).astype('f'))
        live = dict(prior=rng.dirichlet(np.ones(v)).astype('f'), kappa=2., parents=[None],
                    lv_stats=[(c, *m._count_mass_distinct(c))], sem_basis=rng.normal(size=(v, 3)).astype('f'),
                    categories=list(range(v)), lazy=True)
        with TemporaryDirectory() as directory, patch.object(m, '_tile_width', return_value=7):
            final = dict(categories=live['categories'], probability=m._live_reading(live))
            for head in (live, final):
                m._live_head = live if head is live else None
                m.observed_targets = {} if head is live else {'y': final}
                expected = m.predict_proba(x, 'y')[0]
                with patch.object(m, '_reading_columns', wraps=m._reading_columns) as read:
                    with self.assertRaisesRegex(RuntimeError, 'cancelled'):
                        with m.repeated_predictions('y', directory):
                            tiles = read.call_count
                            self.assertEqual(tiles, 9)
                            # Non-contiguous rows include the final leaf and a short last tile.
                            weights = np.eye(k, dtype='f')[[0, k - 1]]
                            reference = m._mix_reading(weights, final['probability'])
                            np.testing.assert_allclose(head['_fixed_mix'](weights), reference, atol=1e-7)
                            tiles = read.call_count
                            for _ in range(3):
                                np.testing.assert_allclose(m.predict_proba(x, 'y')[0], expected, atol=1e-7)
                            self.assertEqual(read.call_count, tiles)
                            raise RuntimeError('cancelled')
                self.assertNotIn('_fixed_mix', head)
                with patch('acan.core.concepts.TemporaryFile', side_effect=OSError('disk full')):
                    with m.repeated_predictions('y', directory):
                        self.assertNotIn('_fixed_mix', head)
                        np.testing.assert_allclose(m.predict_proba(x, 'y')[0], expected)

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
