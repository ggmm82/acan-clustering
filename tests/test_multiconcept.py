"""Contracts across the causal table, graph, queue and inspection UI."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from acan.core import composition
from acan.core.concepts import ConceptModel
from acan.lm.tabular_lm import PURE_CONCEPT_FORMAT, TabularNextTokenModel
from acan.lm.tabular_text import CausalTabularTextEncoder
from acan.lm.tabular_trainer import _bounded_documents, _training_rows


class CausalColumnsTest(unittest.TestCase):
    def test_every_column_is_causal_and_independent_of_chunk_boundaries(self):
        bank = composition.ConceptBank(
            slot_of=[-1, 0, 0, 1, 1, 2, 2, -1], offsets=[0, 1, 2, 3],
            codes=np.array([[0], [1], [-1], [1], [-1], [1], [-1], [0]]))
        enc = CausalTabularTextEncoder(
            8, np.eye(8), max_local_order=5, bank=bank,
            relation_keys=composition.bank_binding_keys(bank, 3),
            salient_horizons=(4, 16), salience_thr=.5, include_slot_products=True)
        ids = np.array([1, 3, 5, 7, 7, 1, 2, 4, 6, 0, 0, 2, 5, 1, 7, 3, 6])
        expected = enc.features_document(ids)
        state = enc.initial_state()
        for i, token in enumerate(ids):
            row, state = enc.step(state, token)
            np.testing.assert_allclose(row, expected[i], atol=1e-6)
        for size in (1, 2, 7):
            chunks = [enc.compact_features_from_views(v) for _, v in enc.blocks(ids, size)]
            np.testing.assert_allclose(np.vstack(chunks), expected, atol=1e-6)
        np.testing.assert_allclose(expected[11:], enc.features_document(ids[11:]), atol=1e-6)
        changed = ids.copy()
        changed[6:] = 7
        np.testing.assert_allclose(enc.features_document(changed)[:6], expected[:6], atol=1e-6)
        self.assertIn('slot_products', enc._slices)
        self.assertIn('relation', enc._slices)

    def test_fractional_pass_and_partial_last_document_count_targets(self):
        piece = np.array([1, 2, 0, 3, 4, 5, 6, 0])
        self.assertEqual(_training_rows(8, .5, {}), 4)
        limit = _training_rows(8, 1.5, {'tabular_max_rows': 10})
        docs = list(_bounded_documents(iter([piece, piece]), 0, 4, limit))
        np.testing.assert_array_equal(np.concatenate([d[1:] for d in docs]), np.r_[piece, 1, 2])


def context_documents():
    rng = np.random.default_rng(42)
    def documents(n):
        # The last six tokens of the query are identical for all four outcomes.
        rows = []
        for _ in range(n):
            a, b = rng.choice(4, 2, replace=False) + 1
            rows.append([a, 9, 10, 11, 12, 13, 14, a+4, 0, b, 9, 10, 11, 12, 13, 14, b+4, 0])
        return np.array(rows)
    return documents(120), documents(24), documents(1)[0]


class ConceptReadingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train, calibration, cls.ids = context_documents()
        cls.events = []
        cls.lm = TabularNextTokenModel(16, seed=7, max_concepts=16)
        with patch('acan.core.discriminative.ConceptExponentialFamily', side_effect=AssertionError):
            cls.lm.fit(train, calibration_sequences=calibration, progress=cls.events.append)

    def test_same_graph_reads_context_and_next_token(self):
        lm = self.lm
        self.assertIsInstance(lm.model, ConceptModel)
        self.assertIsNone(lm._active_disc_head())
        self.assertTrue(any(e.get('pure_concepts') for e in self.events))
        self.assertTrue(lm.describe()['network']['pure_concepts'])
        rows = np.array([[i, 9, 10, 11, 12, 13, 14] for i in range(1, 5)])
        p, _ = lm.model.predict_proba(np.stack([lm.encoder.encode(r) for r in rows]), 'y')
        for r, prob in zip(rows, p):
            np.testing.assert_allclose(lm.cursor(r).distribution(), prob, atol=1e-6)
        np.testing.assert_array_equal(p.argmax(axis=1), [5, 6, 7, 8])

    def test_checkpoint_retains_inactive_views_counts_and_conditional_route(self):
        lm = self.lm
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.safetensors'
            lm.save(path)
            tensors = lm._load_safetensors_native(path)
            meta = json.loads(tensors['tabular_concept_model.meta'].tobytes())
            self.assertEqual(meta['format'], PURE_CONCEPT_FORMAT)
            self.assertFalse(any(k.startswith('disc.') for k in tensors))
            loaded = lm.load(path)
            np.testing.assert_allclose(loaded.logp(self.ids), lm.logp(self.ids), atol=1e-5)
            self.assertEqual(loaded.describe()['perspectives'], lm.describe()['perspectives'])
            self.assertTrue(loaded.model.perspectives)
            state = loaded.to_continuation_state()['model']
            self.assertIsNone(state['outcome']['disc'])
            self.assertEqual(state['_prior_rows'], lm.model.rows)
            for view in state['outcome']['perspectives']:
                for counts in view['counts']:
                    self.assertAlmostEqual(float(counts.sum()), lm.model.rows)
            if 'enc.bank.slot_of' in tensors:
                tensors['enc.bank.slot_of'] = np.full_like(tensors['enc.bank.slot_of'], 1000)
                lm._save_safetensors_native(tensors, path)
                with self.assertRaises(ValueError):
                    lm.load(path)

    def test_graph_and_token_walk_show_only_measured_memberships(self):
        lm = self.lm
        graph = lm.graph()
        self.assertEqual(graph['total'], sum(lm.concepts()))
        self.assertFalse(any(e['kind'] == 'slot' for e in graph['edges']))
        self.assertEqual(len(graph['bank']), graph['bank_slots'])
        prompt = self.ids[:7]
        evidence = []
        produced = lm.generate(prompt, 2, evidence=evidence)
        path = lm.explain(prompt, produced, str, evidence=evidence)
        first = path['steps'][0]
        self.assertNotIn('memory', first)
        actual = lm.model.assignments(lm.encoder.encode(prompt)[None])[0]
        for item in first['levels'][0]['lit']:
            self.assertAlmostEqual(item['membership'], actual[int(item['id'].split('_C')[1])])
            self.assertNotIn('looked', item)
        self.assertAlmostEqual(first['logp'], np.log(evidence[0][0]))
