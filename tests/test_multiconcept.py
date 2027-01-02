"""Contracts across the causal table, graph, queue and inspection UI."""
import json
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from acan.core import composition
from acan.core.concepts import ConceptModel
from acan.lm.tabular_lm import BANK_FORMAT, PURE_CONCEPT_FORMAT, TabularNextTokenModel
from acan.lm.tabular_text import CausalTabularTextEncoder
from acan.lm.tabular_trainer import _bounded_documents, _training_rows


class CausalColumnsTest(unittest.TestCase):
    def test_graph_import_does_not_initialize_the_optional_network(self):
        subprocess.run([sys.executable, '-c', """
import sys
import acan.vis.training
assert 'acan.core.network' not in sys.modules
from acan import ConceptModel
from acan.lm.tabular_lm import TabularNextTokenModel
from acan.core.concepts import ConceptModel as Native
assert ConceptModel is Native
assert 'acan.core.network' not in sys.modules
"""], check=True)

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

    def test_symbol_indicators_keep_all_active_types_without_lexical_groups(self):
        for size in (1, 16, 32, 127):
            mask = np.arange(size + 2) >= 2
            keys = composition.symbol_keys(mask, width=32, seed=2)
            self.assertEqual(keys.shape, (len(mask), min(32, size)))
            np.testing.assert_array_equal(keys[~mask], 0.)
            np.testing.assert_array_equal(keys, composition.symbol_keys(mask, width=32, seed=2))
            self.assertEqual(len(np.unique(keys[mask], axis=0)), size)
            np.testing.assert_allclose(np.linalg.norm(keys[mask], axis=1), 1., atol=1e-6)
            if size <= 32:
                np.testing.assert_array_equal(keys[mask], np.eye(size))
        self.assertIsNone(composition.symbol_keys(np.zeros(4, bool), width=32, seed=2))

    def test_display_decoder_cannot_filter_numeric_or_non_latin_categories(self):
        docs = [np.array([1, i, 2, 3, 0]) for i in range(4, 12)] * 4
        plain = TabularNextTokenModel(12, seed=3)._ensure_causal_encoder(docs)
        words = ['!', 'A', '.', 'B', '0', '猫', '17', 'α', 'ß', '5', 'Roma', 'Paris']
        decoded = TabularNextTokenModel(12, seed=3, decode=lambda ids: words[ids[0]])
        enc = decoded._ensure_causal_encoder(docs)
        np.testing.assert_array_equal(enc.relation_keys, plain.relation_keys)
        np.testing.assert_array_equal(enc.content_weights, plain.content_weights)
        np.testing.assert_array_equal(np.flatnonzero(enc.content_weights), np.arange(4, 12))

    def test_sparse_ordered_moments_match_each_step_across_empty_blocks(self):
        rng = np.random.default_rng(42)
        keys = rng.normal(size=(1060, 32))
        attributes = rng.normal(size=(1060, 32))
        keys[1::2] = 0
        attributes[::3] = 0
        attributes[512:1024] = 0
        expected, state = composition.relation_rows(keys, attributes)
        cursor = None
        actual = []
        for i in range(len(keys)):
            row, cursor = composition.relation_rows(keys[i:i+1], attributes[i:i+1], cursor)
            actual.append(row[0])
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        for a, b in zip(cursor, state):
            np.testing.assert_allclose(a, b, atol=1e-10)

    def test_weighted_content_is_causal_at_any_chunk_size_and_resets_at_eos(self):
        # The second type is four times as frequent, and gets a quarter of the weight.
        w = np.array([0, 1, .25, 0, 0])
        keys = composition.symbol_keys(w > 0, width=32, seed=1)
        enc = CausalTabularTextEncoder(5, np.eye(5), relation_keys=keys, contextual=True, content_weights=w)
        ids = np.array([1, 2, 3, 3, 4, 0, 2, 3, 1])
        table = enc.features_document(ids)
        a, b = enc._slices['content']
        np.testing.assert_allclose(table[1, a:b], [2/3, 1/3], atol=1e-6)
        np.testing.assert_array_equal(table[1, a:b], table[4, a:b])
        np.testing.assert_array_equal(table[6, a:b], [0, 1])
        np.testing.assert_array_equal(table[:4], enc.features_document(ids[:4]))
        for size in (1, 2, 5):
            blocks = [enc.compact_features_from_views(v) for _, v in enc.blocks(ids, size)]
            np.testing.assert_allclose(np.vstack(blocks), table, atol=1e-6)
        state = enc.initial_state()
        for token, expected in zip(ids, table):
            row, state = enc.step(state, token)
            np.testing.assert_allclose(row, expected, atol=1e-6)

    def test_profile_uncertainty_keeps_interchangeable_symbols_and_excludes_fixed_markers(self):
        # A fixed frame contains one variable word. No target class is supplied.
        sequence = np.array([[0, 1, i, 2, 3] for i in range(4, 12)] * 4).ravel()
        windows = np.column_stack((sequence[1:], sequence[:-1]))
        mass = np.bincount(sequence[1:])
        mask = composition.informative_symbols(windows, mass, 0, None)
        np.testing.assert_array_equal(np.flatnonzero(mask), np.arange(4, 12))
        keys = composition.symbol_keys(mask, width=8, seed=7)
        np.testing.assert_array_equal(keys[:4], 0.)
        np.testing.assert_array_equal(keys[4:] @ keys[4:].T, np.eye(8))
        doubled = np.vstack((windows, windows[windows[:, 0] == 4]))
        np.testing.assert_array_equal(composition.informative_symbols(doubled, mass, 0, None), mask)
        mask[6] = False
        filtered = composition.informative_symbols(windows, mass, 0, mask)
        np.testing.assert_array_equal(filtered, mask)

    def test_equal_profiles_keep_distinct_contrasts_under_compression(self):
        v = 70
        profiles = np.ones((v, 12))
        bank = composition.fit_concept_bank(np.zeros(v), profiles, profiles, np.ones(v),
                                            np.ones(v), max_width=8)
        self.assertEqual(bank.width, 8)
        self.assertEqual(len(np.unique(bank.codes[1:], axis=0)), v - 1)
        np.testing.assert_allclose(np.linalg.norm(bank.codes[1:], axis=1), 1., atol=1e-6)

    def test_distinct_profile_views_only_use_the_existing_columns(self):
        enc = CausalTabularTextEncoder(64, np.eye(64), max_local_order=3)
        views = {name: cols for name, cols, _ in enc.perspective_view_groups()}
        self.assertEqual(views['continuation'] + views['role'], views['lag0'])
        previous = [i for i, name in enumerate(enc.feature_names) if name.startswith('local_lag1_')]
        self.assertEqual(views['order'], views['continuation'] + previous)
        wide = CausalTabularTextEncoder(64, np.eye(64), max_local_order=3, contextual=True)
        a, b = wide.view_slices['far']
        ids = np.array([3, 5, 6, 0, 3])
        table = wide.features_document(ids)
        np.testing.assert_array_equal(table[:, a:b], wide.far_embeddings[ids])
        self.assertIn(('far', list(range(a, b)), .5), wide.perspective_view_groups())
        state = wide.initial_state()
        for token, expected in zip(ids, table):
            row, state = wide.step(state, token)
            np.testing.assert_allclose(row, expected, atol=1e-6)
        compact = CausalTabularTextEncoder(8, np.eye(8))
        self.assertNotIn('order', [name for name, _, _ in compact.perspective_view_groups()])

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
        with (patch('acan.core.discriminative.ConceptExponentialFamily', side_effect=AssertionError),
              patch.object(ConceptModel, 'fit', side_effect=AssertionError('second lexical model')),
              patch.object(composition, 'fit_concept_bank', side_effect=AssertionError('fixed groups'))):
            cls.lm.fit(train, calibration_sequences=calibration, progress=cls.events.append)

    def test_same_graph_reads_context_and_next_token(self):
        lm = self.lm
        self.assertIsInstance(lm.model, ConceptModel)
        self.assertIsNone(lm._active_disc_head())
        self.assertIsNone(lm.encoder.bank)
        self.assertIn('content', lm.encoder._slices)
        self.assertNotIn('bank', lm.encoder._slices)
        self.assertTrue(any(e.get('pure_concepts') for e in self.events))
        self.assertTrue(lm.describe()['network']['pure_concepts'])
        rows = np.array([[i, 9, 10, 11, 12, 13, 14] for i in range(1, 5)])
        table = np.stack([lm.encoder.encode(r) for r in rows])
        # Each query ends with the same six tokens. Membership is computed
        # on the full row, so changing only the earlier cue can change it.
        a, b = lm.encoder.view_slices['lag0']
        np.testing.assert_array_equal(table[:, a:b], np.repeat(table[:1, a:b], len(rows), axis=0))
        a, b = lm.encoder.view_slices['content']
        self.assertEqual(len(np.unique(table[:, a:b], axis=0)), 4)
        membership = lm.model.assignments(table)
        self.assertGreater(np.ptp(membership, axis=0).max(), 1e-6)
        p, _ = lm.model.predict_proba(table, 'y')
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
            self.assertFalse(any(k.startswith('enc.bank.') for k in tensors))
            self.assertNotIn('enc.coordinates', tensors)
            np.testing.assert_array_equal(loaded.encoder.content_weights, lm.encoder.content_weights)
            for name in ('enc.bank.slot_of', 'enc.coordinates', 'disc.W', 'enc.content_weights'):
                broken = dict(tensors)
                broken[name] = np.full(lm.vocabulary, -1, np.float32)
                lm._save_safetensors_native(broken, path)
                with self.assertRaises(ValueError):
                    lm.load(path)
            del tensors['enc.content_weights']
            lm._save_safetensors_native(tensors, path)
            with self.assertRaises(ValueError):
                lm.load(path)

    def test_legacy_bank_preserves_its_schema_on_reload_and_resume(self):
        train, calibration, ids = context_documents()
        lm = TabularNextTokenModel(16, seed=7, max_concepts=16)
        enc = lm._ensure_causal_encoder(train, codec='concepts')
        self.assertIsNotNone(enc.bank)
        lm.fit(train, calibration_sequences=calibration)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'legacy.safetensors'
            lm.save(path)
            tensors = lm._load_safetensors_native(path)
            self.assertEqual(json.loads(tensors['tabular_concept_model.meta'].tobytes())['format'], BANK_FORMAT)
            loaded = lm.load(path)
            np.testing.assert_allclose(loaded.logp(ids), lm.logp(ids), atol=1e-5)
            state = loaded.to_continuation_state()
            self.assertFalse(state['text_encoder'].contextual)
            np.testing.assert_array_equal(state['text_encoder'].bank.slot_of, enc.bank.slot_of)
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
