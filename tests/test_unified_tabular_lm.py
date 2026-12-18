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
        head['kappa'] = 1024.0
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

    def test_the_last_symbol_is_a_column_of_the_causal_table(self):
        model = self.model
        self.assertEqual(model.model.encoder.categorical, ['key0', 'key1', 'key2'])
        frame = model._table(self.ids)
        self.assertEqual(list(frame.columns), list(model._names) + ['key0', 'key1', 'key2'])
        np.testing.assert_array_equal(frame['key0'].to_numpy().astype(int), self.ids[:-1] & 31)
        np.testing.assert_array_equal(frame['key1'].to_numpy().astype(int), (self.ids[:-1] >> 5) & 31)
        self.assertEqual(model.model.statistics['N'].shape[1], model.model.encoder.width)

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
        self.assertEqual(loaded.model.encoder.categorical, ['key0', 'key1', 'key2'])
        np.testing.assert_allclose(loaded.logp(self.ids), expected, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(loaded.distribution(self.ids[:12]), self.model.distribution(self.ids[:12]), atol=1e-6)


class SeedKeysTest(unittest.TestCase):
    """The most frequent symbols get a concept of their own at fit: the keys become memory."""

    vocab, docs = make_corpus()

    @classmethod
    def setUpClass(cls):
        kwargs = dict(embed_dim=12, max_concepts=64, seed=5, symbol_keys=3)
        cls.plain = UnifiedTabularLM(cls.vocab, **kwargs).fit(cls.docs[:18], calibration_sequences=cls.docs[18:22])
        cls.seeded = UnifiedTabularLM(cls.vocab, seed_keys=6, **kwargs).fit(cls.docs[:18],
                                                                          calibration_sequences=cls.docs[18:22])
        cls.ids = cls.docs[22]

    def test_every_seeded_symbol_is_a_concept_of_the_working_level(self):
        before, after = self.plain.concepts()[-1], self.seeded.concepts()[-1]
        self.assertEqual(after - before, 6)
        model = self.seeded.model
        head = model.observed_targets['y']
        self.assertEqual(head['counts'].shape[0], after)
        self.assertEqual(head['shallow'][-1]['counts'].shape[0], model.levels[-2]['concepts'])
        self.assertEqual(np.asarray(model.levels[-1]['parents']).shape, (model.levels[-2]['concepts'], after))
        self.assertEqual(len(head['prior']), self.vocab)
        self.assertAlmostEqual(float(head['probability'].sum(1).min()), 1.0, places=6)

    def test_the_symbols_born_as_concepts_read_the_next_symbol_better(self):
        plain = float(np.mean([-self.plain.logp(self.ids).mean()]))
        seeded = float(np.mean([-self.seeded.logp(self.ids).mean()]))
        self.assertTrue(np.isfinite(seeded))
        self.assertLess(seeded, plain)

    def test_a_seeded_model_saves_and_loads_the_same_reading(self):
        expected = self.seeded.logp(self.ids)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pkl'
            self.seeded.save(path)
            loaded = UnifiedTabularLM.load(path)
        self.assertEqual(loaded.seed_keys, 6)
        self.assertEqual(loaded.model.key_symbols['y'], set(self.seeded.model.key_symbols['y']))
        np.testing.assert_allclose(loaded.logp(self.ids), expected, rtol=1e-5, atol=1e-5)

    def test_the_symbols_of_a_new_block_get_a_concept_as_the_stream_runs(self):
        model = UnifiedTabularLM(self.vocab, embed_dim=12, max_concepts=96, seed=5, symbol_keys=3,
                                 seed_keys=4, seed_step=8, seed_least=8)
        model.fit(self.docs[:18], calibration_sequences=self.docs[18:22])
        before = model.concepts()[-1]
        known = set(model.model.key_symbols['y'])
        self.assertEqual(len(known), 4)
        block = self.docs[14:18]
        model.partial_fit(block, calibration_sequences=self.docs[18:22])
        self.assertGreater(model.concepts()[-1], before)
        self.assertTrue(known < set(model.model.key_symbols['y']))
        for symbol in model.model.key_symbols['y']:
            self.assertIsInstance(symbol, int)
        self.assertLessEqual(model.concepts()[-1], 96)
        # the same block sown twice: the second time no symbol gets a second concept
        frames = [model._table(ids) for ids in block]
        frame = model._pack(frames, [], False)
        targets = np.concatenate([np.asarray(ids, np.int64)[1:] for ids in block])
        model.model.seed_keys('y', [(frame, targets)], top=64, least=8, names=['key0', 'key1', 'key2'])
        sown = len(model.model.key_symbols['y'])
        rows = model.model.observed_targets['y']['counts'].shape[0]
        model.model.seed_keys('y', [(frame, targets)], top=64, least=8, names=['key0', 'key1', 'key2'])
        self.assertEqual(len(model.model.key_symbols['y']), sown)
        self.assertEqual(model.model.observed_targets['y']['counts'].shape[0], rows)


if __name__ == '__main__':
    unittest.main()

