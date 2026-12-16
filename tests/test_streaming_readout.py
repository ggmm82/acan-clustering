"""Correctives of the streaming readout of ACAN 12.

Covers the five points of the architectural audit: the graph keeps a documented share of the
distribution after the conditional chain, the calibration grid cannot silence a stage, the readout
plans are cached (no per-symbol rescan of the lexical tables), a generated symbol never copies the
episodic memory, the sparse tables store compact counts and forget the singletons of rich contexts, the
ceiling of concepts per level admits growth past the old 96/128 bound and the decoder has an anti-loop guard.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from acan.core.category_table import Table
from acan.core.concepts import ConceptModel
from acan.lm.tabular_lm import TabularNextTokenModel


def make_corpus(seed=3, docs=24, length=48):
    rng = np.random.default_rng(seed)
    vocabulary = 32

    def document():
        topic = int(rng.choice([1, 2]))
        pool = np.arange(10, 18) if topic == 1 else np.arange(18, 26)
        ids = rng.choice(pool, size=length).astype(np.int64)
        ids[0] = topic
        ids[5:8] = [7, 8, int(rng.integers(26, 32))]
        ids[-1] = 0
        return ids

    return vocabulary, [document() for _ in range(docs)]


class StreamingReadoutTest(unittest.TestCase):
    vocab, docs = make_corpus()

    @classmethod
    def setUpClass(cls):
        cls.model = TabularNextTokenModel(
            cls.vocab, embed_dim=12, max_concepts=64, eos=0, seed=5, multiview=True, auto_dim=False,
        ).fit(cls.docs[:18], calibration_sequences=cls.docs[18:22])

    def replica(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pkl'
            self.model.save(path)
            return TabularNextTokenModel.load(path)

    def test_readout_plans_keep_the_exact_probabilities_of_a_fresh_computation(self):
        model = self.replica()
        cm = model.model
        ids = self.docs[0]
        before = model.logp(ids)
        self.assertTrue(all('_plan' in lv for lv in cm._stream_levels))
        for lv in cm._stream_levels:
            cm._stream_level_plan_drop(lv)
        after = model.logp(ids)
        np.testing.assert_allclose(before, after, rtol=0, atol=1e-12)
        plan = cm._stream_level_plan(cm._stream_levels[0])
        self.assertEqual(plan['Ng_norm'].shape, cm._stream_levels[0]['Ng'].shape)
        self.assertLessEqual(float(plan['Ng_norm'].max()), 1.0)

    def test_cursor_distribution_matches_the_bulk_probability_of_the_same_symbol(self):
        ids = self.docs[1]
        at = 20
        bulk = float(self.model.logp(ids, positions=np.array([at]))[0])
        dist = self.model.cursor(ids[:at]).distribution()
        self.assertAlmostEqual(float(np.log(dist[ids[at]])), bulk, places=5)

    def test_the_conditional_chain_keeps_the_documented_share_of_the_graph(self):
        model = self.replica()
        cm = model.model
        floor = float(cm._STREAM_GRAPH_FLOOR)
        self.assertGreater(floor, 0.0)
        ids = self.docs[1][:18]
        saved = list(cm._stream_cw), float(cm._stream_ep_kappa)
        try:
            cm._stream_cw = [np.inf] * len(saved[0])
            graph = model.cursor(ids).distribution()
            cm._stream_cw = [1e-6] * len(saved[0])
            cm._stream_ep_kappa = 1e-6
            blended = model.cursor(ids).distribution()
        finally:
            cm._stream_cw, cm._stream_ep_kappa = saved[0], saved[1]
        self.assertAlmostEqual(float(blended.sum()), 1.0, places=9)
        self.assertTrue(np.all(blended >= floor * graph - 1e-12))
        self.assertGreater(float(np.max(np.abs(blended - graph))), 0.0)

    def test_a_generated_symbol_neither_copies_nor_extends_the_episodic_memory(self):
        cur = self.model.cursor(self.docs[0][:22])
        state = cur.state
        mem2, mem1 = state['mem2'], state['mem1']
        sizes = (len(mem2), len(mem1))
        _, frozen = cur.encoder.step_views(state, int(self.docs[0][22]), record=False)
        self.assertIs(frozen['mem2'], mem2)
        self.assertIs(frozen['mem1'], mem1)
        self.assertEqual((len(frozen['mem2']), len(frozen['mem1'])), sizes)
        _, recorded = cur.encoder.step_views(state, int(self.docs[0][22]))
        self.assertIsNot(recorded['mem2'], mem2)
        self.assertIsNot(recorded['mem1'], mem1)

    def test_sparse_tables_store_compact_counts_and_forget_the_singletons_of_rich_contexts(self):
        keys = np.array([1] * 6 + [2] * 3, np.uint64)
        targets = np.array([0, 1, 2, 3, 4, 5, 0, 0, 1])
        table = Table.count(keys, targets, 8)
        self.assertLess(table.counts.dtype.itemsize, 8)
        self.assertLess(table.C.dtype.itemsize, 8)
        self.assertIs(table.trimmed(0, 0), table)
        self.assertIs(table.trimmed(0, 16), table)          # no context is richer than 16 continuations
        trimmed = table.trimmed(0, 4)
        self.assertEqual(trimmed.keys.tolist(), [2])        # context 1 had six singletons and a rich tail
        self.assertEqual(int(trimmed.C[0]), 3)
        self.assertEqual(int(trimmed.D[0]), 2)
        self.assertEqual(int(trimmed.counts.sum()), int(trimmed.C.sum()))
        capped = table.trimmed(1, 0)
        self.assertEqual(capped.keys.tolist(), [1])
        self.assertEqual(int(capped.C[0]), int(capped.counts.sum()))

    def test_update_drops_the_cached_plan_and_keeps_cursor_parity(self):
        model = self.replica()
        model.partial_fit(self.docs[:6], calibration_sequences=self.docs[18:22])
        ids = self.docs[2]
        at = 24
        bulk = float(model.logp(ids, positions=np.array([at]))[0])
        dist = model.cursor(ids[:at]).distribution()
        self.assertAlmostEqual(float(np.log(dist[ids[at]])), bulk, places=5)

    def test_generation_bars_a_repeated_ngram_and_never_bars_a_stop_symbol(self):
        ids = self.docs[0][:20]
        plain = self.model.generate(ids, 8, temperature=0.0, repetition_penalty=1.0, no_repeat_ngram=0)
        self.assertEqual(len(plain), 8)
        guarded = self.model.generate(ids, 8, temperature=0.0)
        self.assertEqual(len(guarded), 8)
        sequence = list(ids) + list(guarded)
        grams = [tuple(sequence[i:i + 3]) for i in range(len(sequence) - 2)]
        earlier = set(grams[:len(ids) - 2])
        for gram in grams[len(ids) - 2:]:
            self.assertNotIn(gram, earlier)
            earlier.add(gram)
        penalised = self.model.generate(ids, 4, temperature=0.0, repetition_penalty=1.5, no_repeat_ngram=0)
        self.assertEqual(len(penalised), 4)
        stopped = self.model.generate(ids, 6, temperature=0.0, stop={self.model.eos})
        self.assertNotIn(self.model.eos, stopped)

    def test_ceilings_and_grid_leave_room_to_growth_and_cannot_silence_a_stage(self):
        self.assertGreaterEqual(ConceptModel._STREAM_CONCEPT_CEILING, 256)
        self.assertGreaterEqual(ConceptModel._STREAM_MAX_DEPTH, 8)
        self.assertLessEqual(max(ConceptModel._WIDE_KAPPAS), 512.)
        self.assertLessEqual(self.model.model._stream_max_k, ConceptModel._STREAM_CONCEPT_CEILING)
        self.assertGreaterEqual(self.model.model._stream_max_k, 16)


if __name__ == '__main__':
    unittest.main()
