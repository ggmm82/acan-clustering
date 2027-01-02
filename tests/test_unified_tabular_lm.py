"""The unified text model: one engine, the tabular ``ConceptModel`` on the causal table.

Text is only a particular table: geometry from ``fit_chunks``, lexical head from
``fit_observed_target``, reading from ``predict_proba``. No second engine, no n-gram table.
"""

import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from acan.concept_algebra import categorical_reading
from acan.core.concepts import ConceptModel
from acan.lm.tabular_lm import TabularNextTokenModel as UnifiedTabularLM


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
        def with_sem(base):
            sw = float(head.get('semantic_weight', 0.))
            if sw > 0 and head.get('target_sum') is not None and head.get('embeddings') is not None:
                score = np.clip(sw * (head['target_sum'] / np.maximum(head['mass'], 1e-12)) @ np.asarray(head['embeddings'], np.float64).T, -30., 30.)
                tilted = base * np.exp(score)
                return tilted / np.maximum(tilted.sum(-1, keepdims=True), 1e-300)
            return base
        along = (head['counts'] + weight*with_sem(chained)) / (head['mass'] + weight)
        flat = (head['counts'] + weight*with_sem(prior)) / (head['mass'] + weight)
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
        self.assertEqual(model.encoder.concept_dim, 0)
        self.assertIsNone(model.encoder.bank)
        self.assertTrue(model.encoder.contextual)
        frame = model._table(self.ids)
        self.assertEqual(len(frame.columns), len(model._names))
        prefixes = ('local_lag', 'local_far0_', 'local_role0_', 'local_mask', 'ema_', 'global_prefix',
                    'log_prefix_length', 'salience_0', 'salient_', 'relation_', 'content_')
        self.assertEqual([n for n in model._names if not n.startswith(prefixes)], [])
        self.assertEqual(list(model.model.encoder.categorical), [])        # no hidden bigram identity table
        self.assertIsNotNone(model.model.projection)                       # target-aware routing subspace
        head = model.model.observed_targets['y']
        self.assertEqual(list(head['categories']), [f't{v}' for v in range(self.vocab)])
        self.assertFalse(hasattr(model.model, 'key_groups'))

    def test_the_reading_and_the_cursor_use_the_same_table(self):
        distribution = self.model.distribution(self.ids[:16])
        np.testing.assert_allclose(self.model.cursor(self.ids[:16]).distribution(), distribution,
                                   rtol=1e-6, atol=1e-9)
        self.assertAlmostEqual(float(distribution.sum()), 1.0, places=9)

    def test_probe_explanation_reuses_the_actual_autoregressive_predictions(self):
        prompt = self.ids[:16]
        evidence = []
        expected = self.model.generate(prompt, 8, temperature=.7, seed=3)
        produced = self.model.generate(prompt, 8, temperature=.7, seed=3, evidence=evidence)
        self.assertEqual(expected, produced)
        self.assertEqual(len(evidence), len(produced))
        with patch.object(self.model.model, 'predict_proba', side_effect=AssertionError('second pass')):
            path = self.model.explain(prompt, produced, str, evidence=evidence)
        for step, (p, leaders) in zip(path['steps'], evidence, strict=True):
            self.assertAlmostEqual(step['logp'], np.log(p))
            self.assertEqual(step['levels'][0]['says'], [(str([i]), prob) for i, prob in leaders])

    def test_the_model_saves_and_loads_the_same_reading(self):
        expected = self.model.logp(self.ids)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pkl'
            self.model.save(path)
            loaded = UnifiedTabularLM.load(path)
        self.assertEqual(loaded._names, self.model._names)
        self.assertIsNotNone(loaded.model.projection)
        np.testing.assert_allclose(loaded.logp(self.ids), expected, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(loaded.distribution(ids=self.ids[:12]), self.model.distribution(self.ids[:12]), atol=1e-6)

    def test_bounded_scale_warmup_avoids_full_corpus_scale_pass(self):
        events = []
        opt = UnifiedTabularLM(self.vocab, embed_dim=12, max_concepts=24, seed=5,
                               scale_rows=200, chunk_rows=100, refine_rows=200)
        opt.fit(self.docs[:18], calibration_sequences=self.docs[18:22], progress=events.append)
        scale_rows = [int(ev['rows']) for ev in events if ev.get('phase') == 'scale']
        self.assertTrue(scale_rows)
        self.assertLess(max(scale_rows), int(opt.model.rows))

    def test_sparse_csr_counts_for_large_vocab_preserve_exact_save_load_parity(self):
        rng = np.random.default_rng(17)
        big_v = 300
        big_docs = [np.concatenate([rng.integers(1, big_v, size=36), [0]]).astype(np.int64) for _ in range(16)]
        big = UnifiedTabularLM(big_v, embed_dim=16, max_concepts=24, seed=3, refine_rows=120, chunk_rows=120)
        big.fit(big_docs[:12], calibration_sequences=big_docs[12:15])
        head = big.model.observed_targets['y']
        self.assertTrue(ConceptModel._is_sparse_counts(head['counts']))
        expected = big.distribution(big_docs[15][:12])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'sparse_v5.safetensors'
            big.save(path)
            loaded = UnifiedTabularLM.load(path)
            with patch.object(ConceptModel, '_tile_width', return_value=67):
                tiled = UnifiedTabularLM.load(path)
                self.assertTrue(tiled.graph()['nodes'])
                np.testing.assert_allclose(tiled.distribution(big_docs[15][:12]), expected,
                                           rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(tiled.logp(big_docs[15]), big.logp(big_docs[15]), atol=1e-5)
        self.assertTrue(ConceptModel._is_sparse_counts(loaded.model.observed_targets['y']['counts']))
        np.testing.assert_allclose(loaded.distribution(big_docs[15][:12]), expected, rtol=1e-5, atol=1e-6)

    def test_the_decode_draws_from_the_distribution_without_guards(self):
        produced = self.model.generate(list(self.ids[:4]), 4, temperature=0.0, seed=0)
        self.assertEqual(len(produced), 4)
        cursor = self.model.cursor(list(self.ids[:4]))
        token = int(np.argmax(cursor.distribution()))
        self.assertEqual(produced[0], token)
        self.assertTrue(all(0 <= int(t) < self.vocab for t in produced))


class SemanticHeadTest(unittest.TestCase):
    """The dual-role target space drives both projection and conditional readout."""

    vocab, docs = make_corpus()

    @classmethod
    def setUpClass(cls):
        cls.model = UnifiedTabularLM(cls.vocab, embed_dim=12, max_concepts=24, seed=5)
        cls.model.fit(cls.docs[:18], calibration_sequences=cls.docs[18:22])

    def test_the_target_basis_is_bounded_and_matched_with_context_basis(self):
        enc = self.model.causal_encoder
        norms = np.linalg.norm(enc.target_embeddings, axis=1)
        self.assertLessEqual(float(norms.max()), 2.0 + 1e-5)
        self.assertEqual(enc.context_embeddings.shape, (self.vocab, enc.context_dim))
        self.assertEqual(enc.far_embeddings.shape, (self.vocab, enc.context_dim))
        self.assertGreater(enc.context_dim, 0)
        cm = self.model.model
        self.assertIsNotNone(cm.projection)
        self.assertEqual(cm.projection['W'].shape[0], len(self.model._names))
        self.assertIsNotNone(cm.outcome.get('cond'))

    def test_dual_role_and_salience_columns_are_strictly_causal(self):
        names = self.model._names
        self.assertIn('local_role0_0', names)
        self.assertIn('salience_0', names)
        doc = self.docs[22]
        full = self.model._table(doc)
        for cut in (6, 12, len(doc) - 1):
            prefix = self.model._table(doc[:cut])
            np.testing.assert_allclose(prefix.to_numpy(np.float64), full.iloc[:cut - 1].to_numpy(np.float64),
                                       rtol=1e-6, atol=1e-6)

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

    def test_conditional_operator_survives_save_and_load_with_exact_parity(self):
        cm = self.model.model
        cond_stats = cm.outcome.get('cond')
        self.assertIsNotNone(cond_stats)
        solved = cm._solve_conditional(cond_stats, 10.0)
        self.assertIsNotNone(solved)
        solved['beta'] = 2.0
        solved['transport'] = True
        head = cm.observed_targets['y']
        saved_cond = head.get('conditional')
        head['conditional'] = solved
        try:
            ids = self.docs[22]
            expected_lp = self.model.logp(ids)
            expected_dist = self.model.distribution(ids[:12])
            expected_cur = self.model.cursor(ids[:12]).distribution()
            np.testing.assert_allclose(expected_cur, expected_dist, rtol=1e-5, atol=1e-6)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'model.pkl'
                self.model.save(path)
                loaded = UnifiedTabularLM.load(path)
            self.assertIsNotNone(loaded.model.observed_targets['y'].get('conditional'))
            self.assertAlmostEqual(float(loaded.model.observed_targets['y']['conditional']['beta']), 2.0)
            self.assertTrue(loaded.model.observed_targets['y']['conditional']['transport'])
            np.testing.assert_allclose(loaded.logp(ids), expected_lp, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(loaded.distribution(ids[:12]), expected_dist, atol=1e-6)
        finally:
            if saved_cond is None:
                head.pop('conditional', None)
            else:
                head['conditional'] = saved_cond


class ResumableFitTest(unittest.TestCase):
    """The chunked fit of the text table can stop after a pass or mid-pass and go on from its state."""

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
            self.assertIn('text_encoder', states[phase])
            with patch('acan.lm.tabular_lm.profile_events', side_effect=AssertionError('profiles already frozen')):
                again.fit(self.docs[:18], calibration_sequences=self.docs[18:22], resume=states[phase])
            nll = float(np.mean([-again.logp(d).mean() for d in self.docs[22:]]))
            self.assertEqual(again.concepts(), model.concepts())
            self.assertAlmostEqual(nll, fresh, places=6)

    def test_legacy_partial_fit_keeps_its_coordinates_on_repeated_resume(self):
        opts = dict(embed_dim=12, max_concepts=24, seed=5, refine_rows=200, chunk_rows=150)
        old = UnifiedTabularLM(self.vocab, **opts)
        old._ensure_causal_encoder(self.docs[:18], codec='sppmi')
        phases = []
        old.fit(self.docs[:18], calibration_sequences=self.docs[18:22],
                checkpoint=lambda phase, state: phases.append(state))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'legacy.safetensors'
            old.save(path)
            loaded = UnifiedTabularLM.load(path)
            self.assertEqual(loaded.encoder.concept_dim, 0)
            np.testing.assert_allclose(loaded.logp(self.docs[22]), old.logp(self.docs[22]), atol=1e-5)
        scale = next(st for st in phases if st['phase'] == 'scale')
        scale.pop('codec')  # state format before the change
        fresh = UnifiedTabularLM(self.vocab, **opts)
        saved = []
        fresh.fit(self.docs[:18], calibration_sequences=self.docs[18:22], resume=scale,
                  checkpoint=lambda phase, state: saved.append(state))
        self.assertTrue(saved)
        self.assertTrue(all(st['codec'] == 'sppmi' for st in saved))
        np.testing.assert_array_equal(old.encoder.target_embeddings, fresh.encoder.target_embeddings)
        np.testing.assert_allclose(old.logp(self.docs[22]), fresh.logp(self.docs[22]), rtol=1e-5, atol=1e-5)

    def test_pause_between_periodic_saves_keeps_the_reported_chunk(self):
        from acan.lm.tabular_lm import TrainingPaused
        checkpoints, paused = {}, []

        def progress(event):
            if event.get('phase') == 'learn' and event.get('levels'):
                paused.append(event['rows'])
                raise TrainingPaused()

        options = dict(embed_dim=12, max_concepts=24, seed=5, refine_rows=200, chunk_rows=150)
        lm = UnifiedTabularLM(self.vocab, **options)
        with self.assertRaises(TrainingPaused):
            lm.fit(self.docs[:18], calibration_sequences=self.docs[18:22], progress=progress,
                   checkpoint=lambda phase, state: checkpoints.update({phase: state}),
                   checkpoint_rows=10_000_000)
        snapshot = checkpoints['learn']
        self.assertEqual(snapshot['rows'], paused[0])
        self.assertTrue(snapshot['model']['perspectives'])
        self.assertIn('text_encoder', snapshot)
        resumed = UnifiedTabularLM(self.vocab, **options)
        resumed.fit(self.docs[:18], calibration_sequences=self.docs[18:22], resume=snapshot)
        self.assertEqual(resumed.model.rows, sum(len(d)-1 for d in self.docs[:18]))

    def test_mid_pass_checkpoint_rows_resumes_to_identical_model(self):
        import copy
        snapshots = []
        model = UnifiedTabularLM(self.vocab, embed_dim=12, max_concepts=24, seed=5,
                                 refine_rows=200, chunk_rows=150)
        model.fit(self.docs[:18], calibration_sequences=self.docs[18:22],
                  checkpoint=lambda phase, state: snapshots.append((phase, copy.deepcopy(state))),
                  checkpoint_rows=250)
        mid = [st for ph, st in snapshots if ph == 'learn' and 200 < int(st.get('rows') or 0) < int(model.model.rows)]
        self.assertTrue(mid, 'Expected at least one mid-pass learn checkpoint')
        resumed = UnifiedTabularLM(self.vocab, embed_dim=12, max_concepts=24, seed=5,
                                   refine_rows=200, chunk_rows=150)
        resumed.fit(self.docs[:18], calibration_sequences=self.docs[18:22], resume=mid[0])
        self.assertEqual(int(resumed.model.rows), int(model.model.rows))
        np.testing.assert_allclose(resumed.logp(self.docs[22]), model.logp(self.docs[22]), rtol=1e-5, atol=1e-5)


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
        validation = next(model._numeric_batches(model._documents(self.docs[18:22]), with_targets=True))
        graph.fit_observed_target('y', [f't{v}' for v in range(self.vocab)],
                                  model._numeric_batches(model._documents(self.docs[:18]), with_targets=True),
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
        self.assertIsNotNone(cm.outcome.get("cond"))            # additive conditional cross-moments accumulated
        head = cm.observed_targets["y"]
        self.assertNotIn("identity", head)                      # zero fake bigram identity table by default
        self.assertAlmostEqual(float(head["counts"].sum()), float(cm.outcome["counts"][-1].sum()), places=6)
        self.assertGreater(float(head["counts"].sum()), 0.)
        probability = model.distribution(self.docs[22])
        self.assertAlmostEqual(float(probability.sum()), 1.0, places=6)
        self.assertTrue(np.isfinite(probability).all())


class OnlineGrowthTest(unittest.TestCase):
    """Unified online morphogenetic splitting grows the graph past bootstrap and preserves exact parity."""

    def test_online_morphogenetic_growth_preserves_parents_and_fine_centered_cond(self):
        rng = np.random.default_rng(7)
        # 8 distinct predictive regimes in 4D with deterministic outcome per regime -> should split past initial K.
        centres = np.array([
            [-4., -4., -2., -2.], [-4., -4.,  2.,  2.],
            [-4.,  4., -2.,  2.], [-4.,  4.,  2., -2.],
            [ 4., -4., -2.,  2.], [ 4., -4.,  2., -2.],
            [ 4.,  4., -2., -2.], [ 4.,  4.,  2.,  2.],
        ], dtype=np.float64)
        n_rows = 3200
        reg = rng.integers(0, 8, n_rows)
        x = centres[reg] + rng.normal(0., 0.35, (n_rows, 4))
        y = np.where(rng.random(n_rows) < 0.96, reg, rng.integers(0, 8, n_rows))
        cal_reg = rng.integers(0, 8, 400)
        cal_x = centres[cal_reg] + rng.normal(0., 0.35, (400, 4))
        cal_y = np.where(rng.random(400) < 0.96, cal_reg, rng.integers(0, 8, 400))

        model = ConceptModel(max_concepts=32, seed=0, covariance=False, refine_rows=120, chunk_rows=400)
        basis = model._unit_simplex_basis(8)

        def stream(skip=0):
            start = max(int(skip or 0), 0)
            for pos in range(start, n_rows, 400):
                yield x[pos:pos + 400], y[pos:pos + 400]

        seen_levels = []
        model.fit_chunks(
            stream, labels=(), calibration=cal_x, review_rows=400,
            outcome=8, calibration_outcome=cal_y, embeddings=basis,
            progress=lambda ev: seen_levels.append(tuple(ev['levels'])) if ev.get('levels') else None,
        )
        # Explicitly trigger an online split proposal & verify non-destructive parent preservation.
        k_before = len(model.statistics['C'])
        proposed = model._propose_online_split(model.encoder.transform(x[:800]), y[:800], model.train_weights)
        self.assertTrue(proposed)
        self.assertGreater(proposed[0]['k'], k_before)
        np.testing.assert_allclose(proposed[0]['parents'].sum(0), 1.0, atol=1e-9)
        self.assertTrue(proposed[0].get('online'))
        # Every level in the hierarchy keeps normalized parent distributions.
        for lv in model.levels[1:]:
            if lv.get('parents') is not None:
                np.testing.assert_allclose(np.asarray(lv['parents']).sum(0), 1.0, atol=1e-9)
        head = model.finish_outcome('y', [f'c{i}' for i in range(8)], [(cal_x, cal_y)], embeddings=basis)
        self.assertIsNotNone(head)
        prob, _ = model.predict_proba(cal_x, 'y')
        np.testing.assert_allclose(prob.sum(1), 1.0, atol=1e-6)
        self.assertGreater(float((prob.argmax(1) == cal_y).mean()), 0.85)

    def test_retiring_failed_candidate_clears_dependent_chain_cleanly(self):
        rng = np.random.default_rng(11)
        x = rng.normal(0., 1., (400, 3))
        y = rng.integers(0, 4, 400)
        cal_x = rng.normal(0., 1., (120, 3))
        cal_y = rng.integers(0, 4, 120)
        model = ConceptModel(max_concepts=16, seed=0, covariance=False, refine_rows=120, chunk_rows=100)
        model.fit_chunks(lambda skip=0: iter([(x[i:i + 100], y[i:i + 100]) for i in range(int(skip or 0), 400, 100)]),
                         labels=(), calibration=cal_x, review_rows=100, outcome=4, calibration_outcome=cal_y)
        # Inject a 2-level synthetic candidate chain where cand0 fails twice -> whole chain must clear cleanly.
        k0 = len(model.statistics['C'])
        s1 = {k: np.concatenate([v, v[:1]], axis=0) for k, v in model.statistics.items()}
        s2 = {k: np.concatenate([v, v[:1]], axis=0) for k, v in s1.items()}
        p1 = np.zeros((k0, k0 + 1)); p1[np.arange(k0), np.arange(k0)] = 1.; p1[0, k0] = 1.
        p2 = np.zeros((k0 + 1, k0 + 2)); p2[np.arange(k0 + 1), np.arange(k0 + 1)] = 1.; p2[0, k0 + 1] = 1.
        t_zero = lambda kk: {k: np.zeros((kk,) + np.asarray(v).shape[1:]) for k, v in model.levels[-1]['table'].items()}
        model.candidates = [
            dict(k=k0 + 1, statistics=s1, parents=p1, parent=p1.argmax(0), table=t_zero(k0 + 1),
                 counts=np.zeros((k0 + 1, 4), np.float32), total=100, checks=0),
            dict(k=k0 + 2, statistics=s2, parents=p2, parent=p2.argmax(0), table=t_zero(k0 + 2),
                 counts=np.zeros((k0 + 2, 4), np.float32), total=100, checks=0),
        ]
        held = model.encoder.transform(cal_x)
        self.assertFalse(model._outcome_review(held, cal_y))
        self.assertFalse(model._outcome_review(held, cal_y))
        self.assertEqual(model.candidates, [])
        # A subsequent review must not raise any shape mismatch.
        self.assertFalse(model._outcome_review(held, cal_y))

    def test_hardware_adaptive_capacity_scales_with_memory_budget(self):
        small = ConceptModel(max_concepts=0, memory_budget=512 << 20)
        large = ConceptModel(max_concepts=0, memory_budget=16 << 30)
        small.outcome = dict(categories=32000)
        large.outcome = dict(categories=32000)
        self.assertGreater(large._online_max_concepts(), 4 * small._online_max_concepts())
        self.assertGreater(large._cond_max_concepts(128, 128), 4 * small._cond_max_concepts(128, 128))
        self.assertGreater(large._effective_max_levels(), small._effective_max_levels())
        # Explicit positive cap is still respected.
        capped = ConceptModel(max_concepts=128, memory_budget=16 << 30)
        capped.outcome = dict(categories=32000)
        self.assertEqual(capped._online_max_concepts(), 128)

    def test_live_graph_follows_and_live_qa_during_streaming_learn(self):
        rng = np.random.default_rng(19)
        vocab = 64
        docs = [np.concatenate([[0], rng.integers(1, vocab, size=80)]) for _ in range(28)]
        qa_calls, graphs = [], []

        def fake_decode(ids):
            return ' '.join(f'tok{int(i)}' for i in ids)

        def on_answers(m, rows, live_nll):
            gen = m.generate(docs[0][:6], 4, temperature=0.0, seed=0)
            walk = m.explain(docs[0][:6], gen, fake_decode)
            qa_calls.append((rows, live_nll, gen, walk))

        qa_labels = []
        live_rows_seen = []

        def on_progress(ev):
            if ev.get('graph'):
                graphs.append(ev['graph'])
            if ev.get('live_nll') is not None:
                live_rows_seen.append(ev.get('rows'))
            if ev.get('label') == 'risposte di prova':
                qa_labels.append(ev)

        model = UnifiedTabularLM(
            vocab, embed_dim=16, max_concepts=0, seed=5,
            refine_rows=150, chunk_rows=200, live_rows=300,
            decode=fake_decode, answers=on_answers,
        )
        model.ANSWERS_ROWS = 300
        model.fit(docs[:22], calibration_sequences=docs[22:], progress=on_progress)
        self.assertIsNone(getattr(model.model, '_live_head', None))  # transient snapshot released
        self.assertTrue(qa_calls, 'Live Q&A must fire during learn via _live_head')
        self.assertEqual(len(qa_labels), len(qa_calls))
        self.assertTrue(all('live_nll' not in ev and 'graph' not in ev for ev in qa_labels))
        self.assertEqual(len(live_rows_seen), len(set(live_rows_seen)), 'Live NLL points must not duplicate on Q&A')
        self.assertTrue(all(len(gen) > 0 and walk and walk.get('steps') for _, _, gen, walk in qa_calls))
        self.assertTrue(graphs, 'Live graph must be emitted during learn')
        last_g = graphs[-1]
        self.assertTrue(any(node.get('follows') for node in last_g['nodes']))

    def test_online_split_bounds_logdet_shift_and_prevents_high_dim_hijack(self):
        rng = np.random.default_rng(29)
        dim = 32
        centres = rng.normal(0.0, 2.5, (8, dim))
        n_rows = 2400
        reg = rng.integers(0, 8, n_rows)
        x = centres[reg] + rng.normal(0.0, 0.7, (n_rows, dim))
        y = np.where(rng.random(n_rows) < 0.92, reg, rng.integers(0, 8, n_rows))
        cal_reg = rng.integers(0, 8, 300)
        cal_x = centres[cal_reg] + rng.normal(0.0, 0.7, (300, dim))
        cal_y = np.where(rng.random(300) < 0.92, cal_reg, rng.integers(0, 8, 300))

        model = ConceptModel(max_concepts=64, seed=0, covariance=False, refine_rows=120, chunk_rows=400)
        basis = model._unit_simplex_basis(8)
        model.fit_chunks(
            lambda skip=0: iter([(x[i:i + 400], y[i:i + 400]) for i in range(int(skip or 0), n_rows, 400)]),
            labels=(), calibration=cal_x, review_rows=400, outcome=8, calibration_outcome=cal_y, embeddings=basis,
        )
        proposed = model._propose_online_split(model.encoder.transform(x[:1200]), y[:1200], model.train_weights)
        self.assertTrue(proposed)
        cand = proposed[0]
        ps, cs = model.statistics, cand['statistics']
        par_map = cand['parent']
        p_cm = np.maximum(ps['Cm'], 1e-12)
        p_mu = ps['U'] / p_cm
        p_var = np.maximum(ps['Q'] / p_cm - p_mu * p_mu, model.resolution)
        c_cm = np.maximum(cs['Cm'], 1e-12)
        c_mu = cs['U'] / c_cm
        c_var = np.maximum(cs['Q'] / c_cm - c_mu * c_mu, model.resolution)
        # Law of Total Variance conservation + dimension-independent peak-density bound.
        self.assertTrue(np.all(c_var >= 0.85 * p_var[par_map] - 1e-9))
        ld_shift = -0.5 * np.sum(np.log(c_var / p_var[par_map]), axis=1)
        self.assertLessEqual(float(ld_shift.max()), float(np.log(2.0)) + 1e-6)
        # Cooldown after repeated online rejections must stay capped at <= 400_000 rows.
        model._growth_stalled = 10
        model.rows = 1_000_000
        model.chunk_rows = 200_000
        k0 = len(ps['C'])
        p_id = np.eye(k0)
        t_zero = {k: np.zeros_like(v) for k, v in model.levels[-1]['table'].items()}
        model.candidates = [dict(
            k=k0, statistics={k: v.copy() for k, v in ps.items()}, parents=p_id, parent=np.arange(k0),
            table=t_zero, counts=np.zeros((k0, 8), np.float32), total=100, checks=4, online=True,
        )]
        self.assertFalse(model._outcome_review(model.encoder.transform(cal_x), cal_y))
        self.assertEqual(model.candidates, [])
        self.assertLessEqual(model._growth_next_row - model.rows, 400_000)

    def test_encoder_float32_fast_path_preserves_values_and_uses_zero_byte_mask(self):
        from acan.core.concepts import Encoder
        rng = np.random.default_rng(7)
        arr32 = rng.standard_normal((256, 16)).astype(np.float32)
        enc = Encoder().fit_chunks([arr32])
        x32, m32, oh32 = enc.transform(arr32)
        x64, m64, oh64 = enc.transform(arr32.astype(np.float64))
        self.assertEqual(x32.dtype, np.float32)
        self.assertEqual(m32.strides, (0, 0))
        self.assertEqual(oh32.shape, (256, 0))
        np.testing.assert_allclose(x32, x64, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(m32, m64, rtol=0, atol=0)

    def test_worker_configure_blas_threads_respects_override_and_bounds(self):
        import os
        from unittest import mock
        from acan.lm.worker import _configure_blas_threads
        with mock.patch.dict(os.environ, {'ACAN_LM_THREADS': '4'}, clear=False):
            n = _configure_blas_threads()
            self.assertEqual(n, 4)
            self.assertEqual(os.environ.get('OPENBLAS_NUM_THREADS'), '4')
            self.assertEqual(os.environ.get('OMP_NUM_THREADS'), '4')

    def test_tiled_route_and_lazy_live_head_parity_and_atomic_fit_state(self):
        import tempfile
        from pathlib import Path
        from acan.core.concepts import _softmax
        from acan.lm.tabular_lm import load_fit_state, save_fit_state

        rng = np.random.default_rng(41)
        x = rng.standard_normal((2400, 8)).astype(np.float32)
        y = rng.integers(0, 12, 2400)
        cal_x = rng.standard_normal((200, 8)).astype(np.float32)
        cal_y = rng.integers(0, 12, 200)
        model = ConceptModel(max_concepts=24, seed=0, covariance=False, refine_rows=120, chunk_rows=400)
        model.fit_chunks(
            lambda skip=0: iter([(x[i:i + 400], y[i:i + 400]) for i in range(int(skip or 0), 2400, 400)]),
            labels=(), calibration=cal_x, review_rows=400, outcome=12, calibration_outcome=cal_y,
        )
        # Verify tiled _route matches exact untiled softmax.
        big_x = np.repeat(x[:300], 10, axis=0)  # 3000 rows > 2048 tile size
        data_big = model._seen(model.encoder.transform(big_x))[0]
        w0 = model._weights(0.)
        t_tiled, lse_tiled = model._route(model.statistics, data_big, w0)
        prior = np.log(np.maximum(model.statistics['C'], 1e-300) / model.statistics['C'].sum())
        t_ref, lse_ref = _softmax(model._log_density(model.statistics, data_big, w0) + prior)
        np.testing.assert_allclose(t_tiled, t_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(lse_tiled, lse_ref, rtol=1e-12, atol=1e-12)
        # Verify lazy _live_head produces normalized probabilities without dense (K, V) matrix.
        nll = model._outcome_live_nll(model.encoder.transform(cal_x), cal_y, build_head=True)
        self.assertIsNotNone(nll)
        self.assertTrue(model._live_head.get('lazy'))
        self.assertNotIn('probability', model._live_head)
        prob, cats = model.predict_proba(cal_x[:5], 'y')
        self.assertEqual(prob.shape, (5, 12))
        self.assertEqual(len(cats), 12)
        np.testing.assert_allclose(prob.sum(1), 1.0, atol=1e-5)
        model._live_head = None
        # Verify atomic save_fit_state leaves no .tmp artifact.
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / 'fit_state.pkl'
            save_fit_state(fp, {'rows': 12345})
            self.assertEqual(load_fit_state(fp)['rows'], 12345)
            self.assertFalse(fp.with_name('fit_state.pkl.tmp').exists())




