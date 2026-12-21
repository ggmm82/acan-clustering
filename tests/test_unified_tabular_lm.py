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
        chained = np.asarray(head['prior'], np.float64)
        for i, part in enumerate(head['shallow']):
            weight = head['kappa'] * np.maximum(part['distinct'], 1.)
            chained = np.asarray(levels[i + 1]['parents'], np.float64).T @ (
                (part['counts'] + weight*chained) / (part['mass'] + weight))
        weight = head['kappa'] * np.maximum(head['distinct'], 1.)
        along = (head['counts'] + weight*chained) / (head['mass'] + weight)
        flat = (head['counts'] + weight*prior) / (head['mass'] + weight)
        expected = along if head.get('graph', True) else flat   # the recalibration may prefer the plain prior
        np.testing.assert_allclose(head['probability'], expected, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(head['probability'].sum(1), 1.0)
        self.assertGreater(float(np.abs(along - flat).mean()), 1e-5)


class CodecTest(unittest.TestCase):
    """The generative layer is only the codec: text into the causal table, the next token back."""

    vocab, docs = make_corpus()

    @classmethod
    def setUpClass(cls):
        cls.model = UnifiedTabularLM(cls.vocab, embed_dim=12, max_concepts=24, seed=5)
        cls.model.fit(cls.docs[:18], calibration_sequences=cls.docs[18:22])
        cls.ids = cls.docs[22]

    def test_the_table_is_the_context_columns_and_the_next_symbol(self):
        model = self.model
        frame = model._table(self.ids)
        self.assertEqual(len(frame.columns), len(model._names))
        prefixes = ('local_lag', 'local_mask', 'ema_', 'global_prefix', 'global_anchor',
                    'log_prefix_length', 'position_', 'profile_', 'episodic_', 'id_')
        self.assertEqual([n for n in model._names if not n.startswith(prefixes)], [])
        self.assertEqual(list(model.model.encoder.categorical),
                         list(model.causal_encoder.IDENTITY_NAMES))      # the identity of the standing token
        head = model.model.observed_targets['y']
        self.assertEqual(list(head['categories']), [f't{v}' for v in range(self.vocab)])
        self.assertFalse(hasattr(model.model, 'key_groups'))

    def test_the_reading_and_the_cursor_use_the_same_table(self):
        distribution = self.model.distribution(self.ids[:16])
        np.testing.assert_allclose(self.model.cursor(self.ids[:16]).distribution(), distribution,
                                   rtol=1e-6, atol=1e-9)
        self.assertAlmostEqual(float(distribution.sum()), 1.0, places=9)

    def test_the_model_saves_and_loads_the_same_reading(self):
        expected = self.model.logp(self.ids)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pkl'
            self.model.save(path)
            loaded = UnifiedTabularLM.load(path)
        self.assertEqual(loaded._names, self.model._names)
        np.testing.assert_allclose(loaded.logp(self.ids), expected, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(loaded.distribution(self.ids[:12]), self.model.distribution(self.ids[:12]), atol=1e-6)

    def test_the_weight_of_the_identity_reading_survives_the_save(self):
        model = UnifiedTabularLM(self.vocab, embed_dim=12, max_concepts=24, seed=5)
        model.fit(self.docs[:18], calibration_sequences=self.docs[18:22])
        head = model.model.observed_targets['y']
        self.assertIn('identity', head)                        # the standing token is read along its levels
        head['identity']['weight'] = 0.5                       # a weight between the two readings
        head['identity']['kappa'] = 4.0
        expected = model.distribution(self.ids[:12])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pkl'
            model.save(path)
            loaded = UnifiedTabularLM.load(path)
        identity = loaded.model.observed_targets['y']['identity']
        self.assertAlmostEqual(float(identity['weight']), 0.5)
        self.assertAlmostEqual(float(identity['kappa']), 4.0)
        np.testing.assert_allclose(loaded.distribution(self.ids[:12]), expected, atol=1e-6)

    def test_the_episodic_slice_is_part_of_every_row_and_reads_only_the_past(self):
        model = self.model
        episodic_cols = [n for n in model._names if n.startswith('episodic_')]
        width = model.causal_encoder.target_dim
        self.assertEqual(episodic_cols, [f'episodic_sem_{j}' for j in range(width)] + ['episodic_support'])
        plain = UnifiedTabularLM(self.vocab, embed_dim=12, max_concepts=24, seed=5, episodic=False)
        self.assertNotIn('episodic_support', plain._ensure_causal_encoder(self.docs[:18]).compact_feature_names)
        # a pair of salient symbols seen again in the same document leaves a cue in the row
        salience = model.causal_encoder.salience
        x, b, w = [int(v) for v in np.argsort(-salience)[:3]]
        f = int(self.ids[3])
        doc = np.array([1, x, b, w, f, x, b, w, f, 0], np.int64)
        self.assertGreater(float(model._table(doc)['episodic_support'].to_numpy().max()), 0.0)
        # the row of a position never looks at what follows: the table of a prefix has the same rows
        for cut in (5, 6, len(doc) - 1):
            full = model._table(doc).iloc[:cut - 1]
            prefix = model._table(doc[:cut])
            np.testing.assert_allclose(prefix.to_numpy(np.float64), full.to_numpy(np.float64), rtol=1e-6, atol=1e-6)

    def test_the_decode_draws_from_the_distribution_without_guards(self):
        produced = self.model.generate(list(self.ids[:4]), 4, temperature=0.0, seed=0)
        self.assertEqual(len(produced), 4)
        cursor = self.model.cursor(list(self.ids[:4]))
        token = int(np.argmax(cursor.distribution()))
        self.assertEqual(produced[0], token)
        self.assertTrue(all(0 <= int(t) < self.vocab for t in produced))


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
        self.assertIn('scale', states)
        self.assertIn('learn', states)
        for phase in ('scale', 'learn'):
            again = UnifiedTabularLM(self.vocab, embed_dim=12, max_concepts=24, seed=5)
            again.fit(self.docs[:18], calibration_sequences=self.docs[18:22], resume=states[phase])
            nll = float(np.mean([-again.logp(d).mean() for d in self.docs[22:]]))
            self.assertEqual(again.concepts(), model.concepts())
            self.assertAlmostEqual(nll, fresh, places=6)


if __name__ == '__main__':
    unittest.main()


class LiveHeadTest(unittest.TestCase):
    """The head of the target counts the rows and measures the validation error as it goes.

    Normally the outcome is already counted while the corpus is read and the reading is built from
    those counts (``finish_outcome``); the head that counts its own rows is what serves a stream that
    was not counted (a checkpoint of an older version).
    """

    vocab, docs = make_corpus()

    def test_the_head_reports_a_live_error_as_the_rows_are_counted(self):
        events = []
        model = UnifiedTabularLM(self.vocab, embed_dim=12, max_concepts=24, seed=5)
        model.fit(self.docs[:18], calibration_sequences=self.docs[18:22])
        model.chunk_rows = 200                         # frames of 200 rows: the count reports as it goes
        graph = model.model
        graph.observed_targets = {}
        validation = next(model._frames(model._documents(self.docs[18:22]), with_targets=True))
        graph.fit_observed_target('y', [f't{v}' for v in range(self.vocab)],
                                  model._frames(model._documents(self.docs[:18]), with_targets=True),
                                  [validation], hierarchical=True, progress=events.append, every_rows=200,
                                  embeddings=model.causal_encoder.target_embeddings)
        heads = [event for event in events if event.get("phase") == "head"]
        self.assertGreater(len(heads), 1)
        self.assertTrue(all(np.isfinite(event["live_nll"]) for event in heads))
        rows = [event["rows"] for event in heads]
        self.assertEqual(rows, sorted(rows))
        self.assertGreater(rows[-1], 200)
        self.assertLessEqual(rows[-1], int(model.model.rows))        # rows counted so far, never more
        self.assertTrue(all(event["concepts"] > 0 for event in heads))

    def test_the_codec_the_graph_and_the_answers_are_reported_while_it_learns(self):
        events, answers = [], []
        model = UnifiedTabularLM(self.vocab, embed_dim=12, max_concepts=24, seed=5,
                                 decode=lambda ids: [str(int(i)) for i in ids],
                                 answers=lambda m, rows, live: answers.append((rows, live)),
                                 refine_rows=300, chunk_rows=200)
        model.concept_options["live_rows"] = 200
        model.ANSWERS_ROWS = 1
        model.fit(self.docs[:18], calibration_sequences=self.docs[18:22], progress=events.append)
        codec = [event for event in events if event.get("columns")]
        self.assertTrue(codec)
        self.assertGreater(codec[0]["columns"], 0)
        self.assertGreater(codec[0]["dim"], 0)
        learns = [event for event in events if event.get("phase") == "learn"]
        self.assertTrue(learns)
        described = [event for event in learns if event.get("levels")]
        self.assertTrue(described)                            # the graph after the bootstrap
        self.assertTrue(all(event["concepts"] > 0 for event in described))
        self.assertTrue([event for event in learns if (event.get("graph") or {}).get("nodes")])
        self.assertTrue([event for event in learns if event.get("live_nll") is not None])   # the curve while reading
        self.assertTrue(answers)
        self.assertTrue(all(live is not None for _, live in answers))


class CountingDuringReadTest(unittest.TestCase):
    """The outcome is counted while the rows are read: the head needs no second pass."""

    vocab, docs = make_corpus()

    def test_the_head_is_built_from_the_counts_of_the_read(self):
        model = UnifiedTabularLM(self.vocab, embed_dim=12, max_concepts=24, seed=5, refine_rows=150, chunk_rows=200)
        seen = []
        model.concept_options['live_rows'] = 200             # a point of the curve every 200 rows while reading
        model.fit(self.docs[:18], calibration_sequences=self.docs[18:22], progress=seen.append)
        cm = model.model
        live = [event for event in seen if event.get('phase') == 'learn' and event.get('live_nll') is not None]
        self.assertGreaterEqual(len(live), 2)                # the curve is written while the rows are read
        self.assertTrue(all(np.isfinite(event['live_nll']) for event in live))
        self.assertIsNotNone(cm.outcome)                        # counted while reading, no second pass
        self.assertEqual(cm.outcome["categories"], self.vocab)
        head = cm.observed_targets["y"]
        self.assertIn("identity", head)
        self.assertAlmostEqual(float(head["counts"].sum()), float(cm.outcome["counts"][-1].sum()), places=6)
        self.assertGreater(float(head["counts"].sum()), 0.)
        probability = model.distribution(self.docs[22])
        self.assertAlmostEqual(float(probability.sum()), 1.0, places=6)
        self.assertTrue(np.isfinite(probability).all())
