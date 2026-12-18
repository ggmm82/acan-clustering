"""La nuova categoria viene letta e aggiornata con le appartenenze del modello tabulare."""

import unittest
import numpy as np
import pandas as pd

from acan.concept_algebra import categorical_reading
from acan.core.concepts import ConceptModel


class ObservedTargetTests(unittest.TestCase):
    def test_streamed_counts_use_observed_memberships_and_the_public_prediction(self):
        x = pd.DataFrame({"misura": np.tile([0.0, 0.1, 0.8, 1.0], 15)})
        y = np.tile([0, 0, 1, 1], 15)
        graph = ConceptModel(max_concepts=12, covariance=False).fit(x)
        original = graph.assignments(x)
        graph.fit_observed_target(
            "esito",
            ["a", "b", "raro"],
            [(x.iloc[:13], y[:13]), (x.iloc[13:], y[13:])],
            [(x.iloc[::5], y[::5])],
        )
        expected = original.T @ np.eye(3)[y]
        prior = (expected.sum(0) + 1) / (len(y) + 3)
        k = graph.observed_targets["esito"]["kappa"]
        read = categorical_reading(
            expected, expected.sum(1)[:, None], (expected > 1e-9).sum(1)[:, None], prior, k, np
        )
        p, labels = graph.predict_proba(x.assign(esito="raro"), "esito")
        np.testing.assert_allclose(p, original @ read)
        np.testing.assert_array_equal(graph.predict(x, "esito"), np.array(labels)[p.argmax(1)])
        self.assertTrue(np.all(p[:, 2] > 0))
        np.testing.assert_allclose(p.sum(1), 1.0)
        with self.assertRaises(ValueError):
            graph.fit_observed_target("esito", labels, [(x, y + 3)], [(x, y)])
        np.testing.assert_array_equal(graph.predict_proba(x, "esito")[0], p)
        graph.fit(x)
        self.assertFalse(graph.observed_targets)

    def test_exact_category_refines_the_streamed_head_and_refitting_discards_old_counts(self):
        from acan.core.category_table import Table

        frame = pd.DataFrame({"x": np.tile([0.0, 0.2, 1.0], 16)})
        keys = np.tile([1, 2], 24)
        y = keys - 1
        graph = ConceptModel(max_concepts=8, covariance=False).fit(frame)
        graph.fit_observed_target("target", ["a", "b"], [(frame, y)], [(frame, y)])
        prior, _ = graph.predict_proba(frame, "target")
        table = Table.count(keys, y, 2)
        reading = graph.refine_category("target")
        _, (counts, smoothing, expected) = reading.propose(table, keys, y, prior[np.arange(len(y)), y])
        reading.levels.append(("key", counts, smoothing))
        posterior, categories = graph.predict_proba(frame.assign(key=keys), "target")
        self.assertEqual(categories, ["a", "b"])
        np.testing.assert_allclose(posterior[np.arange(len(y)), y], expected)
        np.testing.assert_allclose(posterior.sum(1), 1)
        np.testing.assert_allclose(graph.predict_proba(frame.assign(key=99), "target")[0], prior)
        graph.fit_observed_target("target", categories, [(frame, y)], [(frame, y)])
        np.testing.assert_allclose(graph.predict_proba(frame.assign(key=keys), "target")[0], prior)


class OnlineGrowthTests(unittest.TestCase):
    """Online growth: the working level may add, divide and unite concepts after ``fit``."""

    def test_a_split_conserves_the_sums_and_the_head_follows_the_concepts(self):
        rng = np.random.default_rng(0)
        x = pd.DataFrame(rng.normal(size=(160, 3)), columns=list("abc"))
        y = (x["a"].to_numpy() > 0).astype(int)
        graph = ConceptModel(max_concepts=24, covariance=False, seed=0).fit(x)
        graph.fit_observed_target("target", ["no", "si"], [(x, y)], [(x, y)])
        head = graph.observed_targets["target"]
        s = graph.statistics
        split = ConceptModel._split_statistics(s, 0, .4, np.zeros(3))
        for key in ("C", "Cm", "U", "Q", "PV", "PP", "PG"):
            np.testing.assert_allclose(split[key][0] + split[key][-1], s[key][0])
        self.assertEqual(len(split["C"]), len(s["C"]) + 1)
        merged = ConceptModel._merge_statistics(s, 0, 1)
        np.testing.assert_allclose(merged["C"][0], s["C"][0] + s["C"][1])
        self.assertEqual(len(merged["C"]), len(s["C"]) - 1)
        total = float(head["counts"].sum())
        rows = len(s["C"])
        graph._head_split(0, .4)
        graph._head_append(1)
        self.assertEqual(head["counts"].shape[0], rows + 2)
        self.assertAlmostEqual(float(head["counts"].sum()), total)
        np.testing.assert_allclose(head["probability"].sum(1), 1.0)
        graph._head_merge(1, 0)
        self.assertEqual(head["counts"].shape[0], rows + 1)
        self.assertAlmostEqual(float(head["counts"].sum()), total)
        np.testing.assert_allclose(head["probability"].sum(1), 1.0)
        self.assertTrue(np.all(head["counts"] >= 0))

    def test_additive_step_keeps_every_row_read(self):
        rng = np.random.default_rng(2)
        x = pd.DataFrame(rng.normal(size=(120, 2)), columns=["a", "b"])
        block = pd.DataFrame(rng.normal(loc=3., size=(40, 2)), columns=["a", "b"])
        graph = ConceptModel(max_concepts=8, covariance=False, seed=0).fit(x)
        before = graph.statistics
        seen = graph._seen(graph.encoder.transform(block))[0]
        graph.partial_fit(block, step=None)
        after = graph.statistics
        self.assertEqual(len(after["C"]), len(before["C"]))
        np.testing.assert_allclose(after["C"].sum(), before["C"].sum() + len(block), rtol=1e-9)
        np.testing.assert_allclose(after["U"].sum(0) - before["U"].sum(0), seen[0].sum(0), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(after["Q"].sum(0) - before["Q"].sum(0), (seen[0] ** 2).sum(0), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(after["Cm"].sum(0) - before["Cm"].sum(0), seen[1].sum(0), rtol=1e-9, atol=1e-9)
        graph.partial_fit(block, step=.5)
        self.assertAlmostEqual(float(graph.statistics["C"].sum()),
                               .5 * float(after["C"].sum()) + .5 * len(block), places=6)

    def test_growth_is_judged_on_the_target_values_when_given(self):
        rng = np.random.default_rng(3)
        centres = np.array([[0., 0.], [4., 0.], [0., -4.]])

        def rows(n, c):
            return rng.normal(scale=.4, size=(n, 2)) + centres[c]

        frame = pd.DataFrame(np.vstack([rows(150, 0), rows(150, 1)]), columns=["a", "b"])
        labels = np.concatenate([np.zeros(150, int), np.ones(150, int)])
        calibration = pd.DataFrame(np.vstack([rows(60, 0), rows(60, 1), rows(120, 2)]), columns=["a", "b"])
        expected = np.concatenate([np.zeros(60, int), np.ones(60, int), np.full(120, 2)])
        block = pd.DataFrame(rows(100, 2), columns=["a", "b"])
        graph = ConceptModel(max_concepts=32, covariance=False, seed=0).fit(frame)
        graph.fit_observed_target("t", ["a", "b", "c"], [(frame, labels)], [(frame, labels)])
        before = len(graph.statistics["C"])
        graph.partial_fit(block, step=None, calibration=calibration, judged=("t", expected))
        head = graph.observed_targets["t"]
        self.assertEqual(len(head["counts"]), len(graph.statistics["C"]))
        self.assertEqual(head["probability"].shape[0], len(graph.statistics["C"]))
        self.assertTrue(np.isfinite(head["probability"]).all())
        self.assertGreaterEqual(len(graph.statistics["C"]), before)

    def test_a_candidate_head_carries_the_counts_of_the_block(self):
        rng = np.random.default_rng(4)
        frame = pd.DataFrame(rng.normal(size=(80, 2)), columns=["a", "b"])
        graph = ConceptModel(max_concepts=8, covariance=False, seed=0).fit(frame)
        labels = np.tile([0, 1], 40)
        graph.fit_observed_target("t", ["no", "si"], [(frame, labels)], [(frame, labels)])
        head = graph.observed_targets["t"]
        spiked = np.zeros(head["counts"].shape[1])
        spiked[1] = 30.
        split = ConceptModel._head_candidate(head, "split", 0, fraction=.5, extra=(spiked, spiked * 0.))
        self.assertAlmostEqual(float(split["counts"][0, 1] - head["counts"][0, 1] * .5), 30.)
        self.assertAlmostEqual(float(split["counts"][-1, 1] - head["counts"][0, 1] * .5), 0.)
        born = ConceptModel._head_candidate(head, "append", extra=spiked)
        self.assertEqual(born["counts"].shape[0], head["counts"].shape[0] + 1)
        self.assertAlmostEqual(float(born["counts"][-1, 1]), 30.)
        self.assertAlmostEqual(float(born["mass"][-1, 0]), 30.)
        if head["counts"].shape[0] >= 2:
            merged = ConceptModel._head_candidate(head, "merge", 0, 1)
            self.assertEqual(merged["counts"].shape[0], head["counts"].shape[0] - 1)

    def test_partial_fit_with_calibration_births_a_concept_for_a_new_group(self):
        rng = np.random.default_rng(1)
        centres = np.array([[0., 0.], [4., 0.], [0., -4.]])

        def rows(n, c):
            return rng.normal(scale=.4, size=(n, 2)) + centres[c]

        frame = pd.DataFrame(np.vstack([rows(150, 0), rows(150, 1)]), columns=["a", "b"])
        calibration = pd.DataFrame(np.vstack([rows(60, 0), rows(60, 1), rows(120, 2)]), columns=["a", "b"])
        block = pd.DataFrame(rows(100, 2), columns=["a", "b"])
        graph = ConceptModel(max_concepts=32, covariance=False, seed=0).fit(frame)
        before = len(graph.statistics["C"])
        graph.partial_fit(block, step=.05, calibration=calibration)
        self.assertGreater(len(graph.statistics["C"]), before)
        plain = ConceptModel(max_concepts=32, covariance=False, seed=0).fit(frame)
        plain.partial_fit(block, step=.05)
        self.assertEqual(len(plain.statistics["C"]), before)

