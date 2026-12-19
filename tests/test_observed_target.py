"""La nuova categoria viene letta e aggiornata con le appartenenze del modello tabulare."""

import unittest
import numpy as np
import pandas as pd

from acan.concept_algebra import categorical_reading
from acan.core.concepts import ConceptModel, Encoder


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


class ChunkedFitTest(unittest.TestCase):
    """The fit reads the table in chunks as it comes: same model as the fit, sums of every row."""

    def setUp(self):
        rng = np.random.default_rng(0)
        centres = np.array([[0., 0.], [4., 0.], [0., -4.]])
        self.frame = pd.DataFrame(np.vstack([rng.normal(scale=.5, size=(120, 2)) + c for c in centres]),
                                  columns=["a", "b"])
        self.calibration = pd.DataFrame(np.vstack([rng.normal(scale=.5, size=(30, 2)) + c for c in centres]),
                                        columns=["a", "b"])

    def read(self, size):
        return lambda skip=0: iter([self.frame.iloc[s:s+size]
                                    for s in range(max(int(skip or 0), 0), len(self.frame), size)])

    def test_the_chunked_fit_is_the_fit_on_the_same_rows(self):
        whole = ConceptModel(max_concepts=16, seed=0, covariance=False).fit(self.frame)
        chunked = ConceptModel(max_concepts=16, seed=0, covariance=False, refine_rows=len(self.frame))
        chunked.fit_chunks(self.read(90))                      # 90, 180, 360 righe: l'ultimo raddoppio e' tutto
        self.assertEqual(chunked.rows, whole.rows)
        self.assertEqual(chunked.concepts, whole.concepts)
        np.testing.assert_allclose(chunked.statistics["C"], whole.statistics["C"])
        np.testing.assert_allclose(chunked.statistics["U"], whole.statistics["U"])
        np.testing.assert_allclose(chunked.levels[-1]["mass"], whole.levels[-1]["mass"])

    def test_reading_on_adds_the_sums_of_every_row_and_resumes(self):
        states = {}
        model = ConceptModel(max_concepts=16, seed=0, covariance=False, refine_rows=160)
        model.fit_chunks(self.read(40), calibration=self.calibration, review_rows=40,
                         checkpoint=lambda phase, state: states.__setitem__(phase, state))
        self.assertEqual({"scale", "learn"}, set(states))
        self.assertEqual(model.rows, len(self.frame))
        self.assertAlmostEqual(float(model.statistics["C"].sum()), len(self.frame), places=6)
        self.assertEqual(len(model.statistics["C"]), model.levels[-1]["concepts"])
        self.assertAlmostEqual(float(model.levels[-1]["mass"].sum()), 1.0, places=9)
        self.assertAlmostEqual(float(model.levels[-1]["table"]["C"].sum()), len(self.frame), places=6)
        again = ConceptModel(max_concepts=16, seed=0, covariance=False, refine_rows=160)
        again.fit_chunks(self.read(40), calibration=self.calibration, review_rows=40, resume=states["learn"])
        self.assertEqual(again.rows, model.rows)
        self.assertEqual(again.concepts, model.concepts)
        np.testing.assert_allclose(again.statistics["C"], model.statistics["C"])

    def test_the_graph_learns_again_at_every_doubling_of_the_rows(self):
        frame = self.frame.iloc[:160].reset_index(drop=True)
        def read(limit):
            return lambda skip=0: iter([frame.iloc[s:min(s+40, limit)]
                                        for s in range(max(int(skip or 0), 0), limit, 40)])
        states = {}
        encoder = Encoder().fit(frame)                          # the scale of the whole table, as the fit does
        model = ConceptModel(max_concepts=16, seed=0, covariance=False, refine_rows=160)
        model.fit_chunks(read(80), encoder=encoder,
                         checkpoint=lambda phase, state: states.__setitem__(phase, state))
        self.assertEqual(model.rows_learned, 80)
        half = ConceptModel(max_concepts=16, seed=0, covariance=False).fit(frame.iloc[:80], (), encoder=encoder)
        self.assertEqual(model.concepts, half.concepts)
        np.testing.assert_allclose(model.statistics["C"], half.statistics["C"])
        model.fit_chunks(read(160), resume=states["learn"])
        self.assertEqual(model.rows, 160)
        self.assertEqual(model.rows_learned, 160)
        same = ConceptModel(max_concepts=16, seed=0, covariance=False)
        same.encoder = encoder
        same.labels = []
        same._learn(encoder.transform(frame), None)
        self.assertEqual(model.concepts, same.concepts)
        np.testing.assert_allclose(model.statistics["U"], same.statistics["U"])
        np.testing.assert_allclose(model.levels[-1]["mass"], same.levels[-1]["mass"])

    def test_features_recognized_together_are_added_over_every_row(self):
        model = ConceptModel(max_concepts=16, seed=0, covariance=True, refine_rows=160)
        model.fit_chunks(self.read(40), calibration=self.calibration, review_rows=40)
        self.assertIsNotNone(model.cross)
        self.assertEqual(model.cross.shape[0], len(model.statistics["C"]))
        np.testing.assert_allclose(model.cross[:, 0, 0], model.statistics["Q"][:, 0], rtol=1e-8)
        data = model.encoder.transform(self.frame)
        self.assertTrue(np.isfinite(model._route(model.statistics, data, model.train_weights)[0]).all())
