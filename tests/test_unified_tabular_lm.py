"""The unified text model: one engine, the tabular ``ConceptModel`` on the causal table.

Text is only a particular table: geometry from ``fit_chunks``, lexical head from
``fit_observed_target``, reading from ``predict_proba``. No second engine, no n-gram table.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from acan.concept_algebra import categorical_reading
from acan.core.concepts import ConceptModel
from acan.lm.unified_tabular_lm import UnifiedTabularLM


def make_growth_corpus(seed=17, length=40):
    rng = np.random.default_rng(seed)
    vocabulary = 48
    pools = {1: np.arange(10, 17), 2: np.arange(17, 24), 3: np.arange(24, 31)}

    def document(topic):
        ids = rng.choice(pools[topic], size=length).astype(np.int64)
        ids[0] = topic
        ids[3:6] = [7, 8, int(rng.integers(31, 40))]
        ids[-1] = 0
        return ids

    first = [document(int(rng.choice([1, 2]))) for _ in range(16)]
    later = [document(3) for _ in range(10)]
    calibration = [document(int(rng.choice([1, 2]))) for _ in range(2)] + [document(3) for _ in range(4)]
    return vocabulary, first, later, calibration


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


class UnifiedTabularLMTest(unittest.TestCase):
    vocab, docs = make_corpus()

    @classmethod
    def setUpClass(cls):
        cls.train = cls.docs[:18]
        cls.validation = cls.docs[18:22]
        cls.model = UnifiedTabularLM(
            cls.vocab, embed_dim=12, max_concepts=24, seed=5,
        ).fit(cls.train, calibration_sequences=cls.validation)

    def test_it_is_the_tabular_concept_model_with_no_second_engine(self):
        model = self.model
        self.assertIsInstance(model.model, ConceptModel)
        self.assertEqual(model.model.labels, [])
        self.assertIn('y', model.model.observed_targets)
        self.assertFalse(hasattr(model.model, '_stream_levels'))
        self.assertEqual(len(model._names), model.encoder.compact_width)

    def test_next_symbol_is_read_better_than_the_unigram_of_the_training_text(self):
        frequency = np.bincount(np.concatenate([doc[1:] for doc in self.train]), minlength=self.vocab) + 1.0
        prior = frequency / frequency.sum()
        model_nll, unigram_nll = [], []
        for doc in self.validation:
            model_nll.append(-self.model.logp(doc).mean())
            unigram_nll.append(-np.log(prior[doc[1:]]).mean())
        self.assertLess(float(np.mean(model_nll)), float(np.mean(unigram_nll)))

    def test_a_distribution_is_a_probability_vector_and_the_cursor_agrees_with_logp(self):
        ids = self.validation[0][:20]
        distribution = self.model.distribution(ids)
        self.assertEqual(distribution.shape, (self.vocab,))
        self.assertAlmostEqual(float(distribution.sum()), 1.0, places=9)
        self.assertTrue(np.all(distribution >= 0.0))
        cursor = self.model.cursor(ids)
        np.testing.assert_allclose(cursor.distribution(), distribution, rtol=1e-6, atol=1e-9)
        row = self.model.logp(self.validation[0], positions=np.array([20]))[0]
        self.assertAlmostEqual(float(np.log(distribution[self.validation[0][20]])), float(row), places=5)

    def test_save_and_load_return_the_same_reading(self):
        ids = self.validation[1]
        expected = self.model.logp(ids)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pkl'
            self.model.save(path)
            head = path.read_bytes()[:1]
            loaded = UnifiedTabularLM.load(path)
        self.assertNotEqual(head, b'\x80')
        np.testing.assert_allclose(loaded.logp(ids), expected, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(loaded.distribution(ids[:12]), self.model.distribution(ids[:12]), atol=1e-6)

    def test_generation_respects_the_count_the_stop_and_the_prompt_contract(self):
        prompt = list(self.validation[0][:12])
        produced = self.model.generate(prompt, 6, temperature=0.0)
        self.assertEqual(len(produced), 6)
        self.assertNotIn(0, self.model.generate(prompt, 6, temperature=0.0, stop={0}))
        with_prompt = self.model.generate(prompt, steps=3)
        self.assertEqual(with_prompt[:len(prompt)], prompt)
        self.assertEqual(len(with_prompt), len(prompt) + 3)

    def test_the_token_is_read_along_the_graph_level_by_level(self):
        cm = self.model.model
        head = cm.observed_targets['y']
        levels = cm.levels
        self.assertEqual(len(head['shallow']), len(levels) - 1)
        self.assertEqual([part['counts'].shape[0] for part in head['shallow']],
                         [len(level['mass']) for level in levels[:-1]])
        prior = np.asarray(head['prior'], np.float64)
        for i, part in enumerate(head['shallow']):
            weight = head['kappa'] * np.maximum(part['distinct'], 1.)
            prior = np.asarray(levels[i + 1]['parents'], np.float64).T @ (
                (part['counts'] + weight*prior) / (part['mass'] + weight))
        weight = head['kappa'] * np.maximum(head['distinct'], 1.)
        expected = (head['counts'] + weight*prior) / (head['mass'] + weight)
        np.testing.assert_allclose(head['probability'], expected, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(head['probability'].sum(1), 1.0)
        self.assertGreater(float(np.abs(expected - head['prior'][None, :]).mean()), 1e-4)


class OnlineGrowthTest(unittest.TestCase):
    """The structure is not decided at the start: a block may add, split and unite concepts."""

    def test_a_block_with_a_new_topic_grows_the_structure_and_is_read_better(self):
        vocabulary, first, later, calibration = make_growth_corpus()
        model = UnifiedTabularLM(
            vocabulary, embed_dim=12, max_concepts=256, seed=5, growth_every=0, covariance=False,
        ).fit(first, calibration_sequences=calibration)
        before = len(model.model.statistics['C'])
        nll_before = float(np.mean([-model.logp(doc).mean() for doc in calibration[2:]]))
        after = before
        for _ in range(2):
            model.partial_fit(later, calibration_sequences=calibration)
            after = len(model.model.statistics['C'])
            if after > before:
                break
        self.assertGreater(after, before)
        head = model.model.observed_targets['y']
        self.assertEqual(head['counts'].shape[0], after)
        self.assertEqual(head['probability'].shape[0], after)
        self.assertEqual(len(model.model.levels[-1]['mass']), after)
        parents = np.asarray(model.model.levels[-1]['parents'])
        self.assertEqual(parents.shape, (len(model.model.levels[-2]['mass']), after))
        np.testing.assert_allclose(parents.sum(0), 1.0)
        np.testing.assert_allclose(model.model.levels[-1]['mass'].sum(), 1.0)
        nll_after = float(np.mean([-model.logp(doc).mean() for doc in calibration[2:]]))
        self.assertLess(nll_after, nll_before)
        distribution = model.distribution(calibration[2][:12])
        self.assertAlmostEqual(float(distribution.sum()), 1.0, places=9)

    def test_the_grown_model_saves_and_loads_the_same_reading(self):
        vocabulary, first, later, calibration = make_growth_corpus()
        model = UnifiedTabularLM(
            vocabulary, embed_dim=12, max_concepts=256, seed=5, growth_every=0, covariance=False,
        ).fit(first, calibration_sequences=calibration)
        model.partial_fit(later, calibration_sequences=calibration)
        documents = calibration[2]
        expected = model.logp(documents)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pkl'
            model.save(path)
            loaded = UnifiedTabularLM.load(path)
        self.assertEqual(len(loaded.model.statistics['C']), len(model.model.statistics['C']))
        np.testing.assert_allclose(loaded.logp(documents), expected, rtol=1e-5, atol=1e-5)
        info = loaded.graph(top=16, decode=lambda ids: [str(int(i)) for i in ids])
        self.assertGreater(info['shown'], 0)
        loaded.partial_fit(later[:4], calibration_sequences=calibration)
        self.assertTrue(np.all(np.isfinite(loaded.logp(documents))))

    def test_adding_rows_updates_every_level_of_the_head(self):
        vocabulary, first, later, calibration = make_growth_corpus()
        model = UnifiedTabularLM(
            vocabulary, embed_dim=12, max_concepts=256, seed=5, growth_every=0, covariance=False,
        ).fit(first, calibration_sequences=calibration)
        head = model.model.observed_targets['y']
        masses = [float(part['mass'].sum()) for part in head['shallow']] + [float(head['mass'].sum())]
        model.partial_fit(later, calibration_sequences=[])
        rows = float(sum(len(doc) - 1 for doc in later))
        after = [float(part['mass'].sum()) for part in head['shallow']] + [float(head['mass'].sum())]
        for before_mass, after_mass in zip(masses, after):
            self.assertAlmostEqual(after_mass - before_mass, rows, places=3)
        np.testing.assert_allclose(head['probability'].sum(1), 1.0)

    def test_without_calibration_the_structure_does_not_grow(self):
        vocabulary, first, later, _ = make_growth_corpus()
        model = UnifiedTabularLM(
            vocabulary, embed_dim=12, max_concepts=256, seed=5, growth_every=0, covariance=False,
        ).fit(first)
        before = len(model.model.statistics['C'])
        total = float(model.model.statistics['C'].sum())
        seen = int(model.model.rows)
        model.partial_fit(later, calibration_sequences=[])
        self.assertEqual(len(model.model.statistics['C']), before)
        rows = float(sum(len(doc) - 1 for doc in later))
        self.assertAlmostEqual(float(model.model.statistics['C'].sum()) - total, rows, places=3)
        self.assertEqual(int(model.model.rows), seen + int(rows))


    def test_the_smoothing_of_the_head_is_chosen_again_as_the_counts_grow(self):
        vocabulary, first, later, calibration = make_growth_corpus()
        model = UnifiedTabularLM(
            vocabulary, embed_dim=12, max_concepts=256, seed=5, growth_every=0, covariance=False,
        ).fit(first, calibration_sequences=calibration)
        cm = model.model
        head = cm.observed_targets['y']
        pairs = model._calibration_pairs(calibration)
        self.assertIsNotNone(pairs)
        self.assertEqual(len(pairs[0]), len(pairs[1]))
        t = cm.assignments(pairs[0])
        y = pairs[1]
        head['kappa'], head['graph'] = 1024.0, True          # out of the grid and the wrong prior mode
        bad = float(np.mean(np.log(np.maximum(np.einsum('ij,ji->i', t, cm._head_read(head, y)), 1e-300))))
        cm.select_target_kappa('y', [pairs])
        fixed = float(np.mean(np.log(np.maximum(np.einsum('ij,ji->i', t, cm._head_read(head, y)), 1e-300))))
        self.assertGreater(fixed, bad)
        self.assertNotEqual(head['kappa'], 1024.0)
        np.testing.assert_allclose(head['probability'], cm._head_read(head))

    def test_the_reading_mode_and_the_smoothing_survive_a_save(self):
        vocabulary, first, later, calibration = make_growth_corpus()
        model = UnifiedTabularLM(
            vocabulary, embed_dim=12, max_concepts=256, seed=5, growth_every=0, covariance=False,
        ).fit(first, calibration_sequences=calibration)
        cm = model.model
        head = cm.observed_targets['y']
        head['graph'] = False
        head['target_sum'] = None                            # the plain prior mode: the frequency of the table
        head['probability'] = cm._head_read(head)
        np.testing.assert_allclose(
            head['probability'],
            categorical_reading(head['counts'], head['mass'], head['distinct'], head['prior'], head['kappa'], np))
        expected = model.logp(calibration[2])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pkl'
            model.save(path)
            loaded = UnifiedTabularLM.load(path)
        restored = loaded.model.observed_targets['y']
        self.assertIs(restored['graph'], False)
        self.assertEqual(restored['kappa'], head['kappa'])
        np.testing.assert_allclose(loaded.logp(calibration[2]), expected, rtol=1e-5, atol=1e-5)

class SymbolKeysTest(unittest.TestCase):
    """The identity of the last symbol enters the table as bucket columns of the graph."""

    vocab, docs = make_corpus()

    @classmethod
    def setUpClass(cls):
        cls.model = UnifiedTabularLM(
            cls.vocab, embed_dim=12, max_concepts=24, seed=5, symbol_keys=3,
        ).fit(cls.docs[:18], calibration_sequences=cls.docs[18:22])
        cls.ids = cls.docs[22]

    def test_the_last_symbols_are_columns_of_the_causal_table(self):
        model = self.model
        keys = ['key0', 'key1', 'key2', 'back0', 'back1', 'back2']
        self.assertEqual(model.model.encoder.categorical, keys)
        frame = model._table(self.ids)
        self.assertEqual(list(frame.columns), list(model._names) + keys)
        np.testing.assert_array_equal(frame['key0'].to_numpy().astype(int), self.ids[:-1] & 31)
        np.testing.assert_array_equal(frame['key1'].to_numpy().astype(int), (self.ids[:-1] >> 5) & 31)
        # the symbol before it: the first row has none, the others carry the digits of ids[t-1]
        self.assertNotEqual(frame['back0'].iloc[0], frame['back0'].iloc[0])          # missing: NaN
        np.testing.assert_array_equal(frame['back0'].to_numpy()[1:].astype(int), self.ids[:-2] & 31)
        np.testing.assert_array_equal(frame['back2'].to_numpy()[1:].astype(int), (self.ids[:-2] >> 10) & 31)
        self.assertEqual(model.model.statistics['N'].shape[1], model.model.encoder.width)

    def test_the_keys_of_a_group_name_the_symbol_exactly(self):
        model = self.model.model
        frame = self.model._table(self.ids)
        groups = model._group_ids(model.encoder.transform(frame)[2])
        self.assertEqual(model.key_groups, [['key0', 'key1', 'key2'],
                                            ['key0', 'key1', 'key2', 'back0', 'back1', 'back2']])
        last = self.ids[:-1]
        for i in range(len(last)):
            for j in (0, 3, len(last) - 1):
                self.assertEqual(groups[0][i] == groups[0][j], last[i] == last[j])
        pairs = [(int(self.ids[t - 1]), int(self.ids[t])) if t else None for t in range(len(last))]
        for i in range(1, len(last)):
            for j in (1, 5, len(last) - 1):
                self.assertEqual(groups[1][i] == groups[1][j], pairs[i] == pairs[j])

    def test_the_reading_and_the_cursor_use_the_same_table(self):
        distribution = self.model.distribution(self.ids[:16])
        np.testing.assert_allclose(self.model.cursor(self.ids[:16]).distribution(), distribution, rtol=1e-6, atol=1e-9)
        self.assertAlmostEqual(float(distribution.sum()), 1.0, places=9)

    def test_a_model_with_the_keys_saves_and_loads_the_same_reading(self):
        expected = self.model.logp(self.ids)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pkl'
            self.model.save(path)
            loaded = UnifiedTabularLM.load(path)
        self.assertEqual(loaded.symbol_keys, 3)
        self.assertEqual(loaded.model.encoder.categorical, ['key0', 'key1', 'key2', 'back0', 'back1', 'back2'])
        np.testing.assert_allclose(loaded.logp(self.ids), expected, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(loaded.distribution(self.ids[:12]), self.model.distribution(self.ids[:12]), atol=1e-6)


def make_symbol_corpus(seed=11, docs=60, length=48):
    """A corpus where a symbol decides what follows: after 30 comes 31, after 31 comes 32."""
    rng = np.random.default_rng(seed)
    vocabulary = 48

    def document():
        ids = rng.choice(np.arange(4, 28), size=length).astype(np.int64)
        for start in range(2, length - 3, 5):
            ids[start:start + 3] = [30, 31, 32]
        ids[0] = 1
        ids[-1] = 0
        return ids

    return vocabulary, [document() for _ in range(docs)]


class SymbolCutsTest(unittest.TestCase):
    """The growth cuts a concept along a symbol name, judged on the held-out rows of that name."""

    vocab, docs = make_symbol_corpus()

    @classmethod
    def setUpClass(cls):
        cls.model = UnifiedTabularLM(cls.vocab, embed_dim=12, max_concepts=160, seed=5, symbol_keys=3)
        cls.model.fit(cls.docs[:30], calibration_sequences=cls.docs[50:60])
        cls.model.model.split_rows = 8                     # the blocks of the test are small
        cls.model.model.growth_trials = 48
        cls.ids = cls.docs[55]

    def test_a_frequent_symbol_of_a_block_gets_a_concept_of_its_own(self):
        before = self.model.concepts()[-1]
        self.model.partial_fit(self.docs[30:55], calibration_sequences=self.docs[50:60])
        self.assertGreater(self.model.concepts()[-1], before)
        head = self.model.model.observed_targets['y']
        self.assertEqual(head['counts'].shape[0], self.model.concepts()[-1])
        self.assertAlmostEqual(float(head['probability'].sum(1).min()), 1.0, places=9)
        self.assertLessEqual(self.model.concepts()[-1], 160)

    def test_a_name_spread_over_the_block_is_born_as_a_concept(self):
        # the symbols 30, 31, 32 are frequent in the block and each decides what follows: the growth
        # gives them a concept of their own, judged on the held-out rows that carry the name
        model = UnifiedTabularLM(self.vocab, embed_dim=12, max_concepts=160, seed=5, symbol_keys=3)
        model.fit(self.docs[:30], calibration_sequences=self.docs[50:60])
        before = model.concepts()[-1]
        model.partial_fit(self.docs[30:55], calibration_sequences=self.docs[50:60])
        self.assertGreaterEqual(model.concepts()[-1], before + 3)
        head = model.model.observed_targets['y']
        self.assertEqual(head['counts'].shape[0], model.concepts()[-1])

    def test_a_model_with_the_keys_saves_and_loads_its_groups(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pkl'
            self.model.save(path)
            loaded = UnifiedTabularLM.load(path)
        self.assertEqual(loaded.model.key_groups, self.model.model.key_groups)
        self.assertEqual(loaded.model.encoder.categorical, self.model.model.encoder.categorical)
        np.testing.assert_allclose(loaded.logp(self.ids), self.model.logp(self.ids), rtol=1e-5, atol=1e-5)


class EpisodicEncodingTest(unittest.TestCase):
    """The document's own cue memory is a column group of the causal table, read like the others."""

    vocab, docs = make_corpus()

    def test_the_episodic_cols_are_added_read_and_saved(self):
        plain = UnifiedTabularLM(self.vocab, embed_dim=12, max_concepts=24, seed=5)
        plain.fit(self.docs[:18], calibration_sequences=self.docs[18:22])
        model = UnifiedTabularLM(self.vocab, embed_dim=12, max_concepts=24, seed=5, episodic=True)
        model.fit(self.docs[:18], calibration_sequences=self.docs[18:22])
        width = model.causal_encoder.target_dim
        self.assertEqual(len(model._names), len(plain._names) + width + 1)
        self.assertEqual([n for n in model._names if n.startswith('episodic_')],
                         [f'episodic_sem_{j}' for j in range(width)] + ['episodic_support'])
        ids = self.docs[22]
        distribution = model.distribution(ids[:20])
        self.assertAlmostEqual(float(distribution.sum()), 1.0, places=9)
        np.testing.assert_allclose(model.cursor(ids[:20]).distribution(), distribution, rtol=1e-6, atol=1e-9)
        self.assertTrue(np.isfinite(model.logp(ids)).all())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pkl'
            model.save(path)
            loaded = UnifiedTabularLM.load(path)
        self.assertEqual(loaded._names, model._names)
        self.assertTrue(loaded.causal_encoder.episodic)
        np.testing.assert_allclose(loaded.logp(ids), model.logp(ids), rtol=1e-5, atol=1e-5)


class SemanticHeadTest(unittest.TestCase):
    """The head reads the target basis of the encoder as the base measure of its counts."""

    vocab, docs = make_corpus()

    @classmethod
    def setUpClass(cls):
        cls.model = UnifiedTabularLM(cls.vocab, embed_dim=12, max_concepts=24, seed=5)
        cls.model.fit(cls.docs[:18], calibration_sequences=cls.docs[18:22])

    def test_the_profile_of_the_last_token_lives_in_the_basis_of_the_target(self):
        enc = self.model.causal_encoder
        self.assertTrue(enc.profile)
        frame = self.model._table(self.docs[22])
        columns = [name for name in frame.columns if name.startswith('profile_')]
        self.assertEqual(len(columns), enc.target_dim)
        row = 3
        np.testing.assert_allclose(frame[columns].to_numpy()[row],
                                   enc.profile_embeddings[self.docs[22][row]], rtol=1e-5, atol=1e-6)
        # the context columns stay in the context basis: the two groups are both in the table
        self.assertEqual(enc.context_embeddings.shape[1], enc.context_dim)
        self.assertGreater(enc.context_dim, 0)

    def test_the_position_in_its_segment_is_a_column(self):
        names = self.model._names
        self.assertIn('position_sin', names)
        self.assertIn('position_cos', names)
        frame = self.model._table(self.docs[22])
        self.assertIn('position_sin', frame.columns)
        self.assertTrue(np.isfinite(frame['position_cos'].to_numpy()).all())

    def test_the_head_reads_the_semantic_profile_as_base_measure(self):
        cm = self.model.model
        head = cm.observed_targets['y']
        self.assertIsNotNone(head.get('target_sum'))
        self.assertEqual(head['target_sum'].shape, (cm.concepts, self.model.causal_encoder.target_dim))
        self.assertIn(head.get('semantic_weight'), (0., .25, .5, .75, 1.))   # chosen on validation
        with_profile = cm._head_read(dict(head, semantic_weight=1.))
        np.testing.assert_allclose(with_profile.sum(1), 1.0, rtol=1e-6)
        without = cm._head_read(dict(head, target_sum=None, embeddings=None))
        self.assertFalse(np.allclose(with_profile, without))
        zero = cm._head_read(dict(head, semantic_weight=1., target_sum=np.zeros_like(head['target_sum'])))
        np.testing.assert_allclose(zero, without, rtol=1e-6)     # a null profile is no profile


class ResumableFitTest(unittest.TestCase):
    """The chunked fit of the text table can stop after a pass and go on from its state."""

    vocab, docs = make_corpus()

    def test_a_fit_resumed_from_a_pass_ends_as_the_fit_itself(self):
        states = {}
        model = UnifiedTabularLM(self.vocab, embed_dim=12, max_concepts=24, seed=5)
        model.fit(self.docs[:18], calibration_sequences=self.docs[18:22],
                  checkpoint=lambda phase, state: states.__setitem__(phase, state))
        fresh = float(np.mean([-model.logp(d).mean() for d in self.docs[22:]]))
        self.assertIn('sample', states)
        self.assertIn('scan', states)
        for phase in ('sample', 'scan'):
            again = UnifiedTabularLM(self.vocab, embed_dim=12, max_concepts=24, seed=5)
            again.fit(self.docs[:18], calibration_sequences=self.docs[18:22], resume=states[phase])
            nll = float(np.mean([-again.logp(d).mean() for d in self.docs[22:]]))
            self.assertEqual(again.concepts(), model.concepts())
            self.assertAlmostEqual(nll, fresh, places=6)


if __name__ == '__main__':
    unittest.main()

