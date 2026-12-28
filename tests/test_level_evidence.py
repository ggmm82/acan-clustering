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
