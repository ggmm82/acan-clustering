"""Tests for the unified tabular next-token model: text is a causal table for ``ConceptModel``."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from acan.core.concepts import ConceptModel
from acan.lm.tabular_lm import TabularNextTokenModel, train_tabular_next_token


class TabularNextTokenTest(unittest.TestCase):
    V = 40

    @staticmethod
    def corpus(rng, docs=32, length=60):
        out = []
        for _ in range(docs):
            topic = int(rng.choice([1, 2]))
            pool = np.arange(10, 18) if topic == 1 else np.arange(18, 26)
            ids = rng.choice(pool, size=length).astype(np.int64)
            ids[0] = topic
            ids[5:8] = [7, 8, int(rng.integers(26, 36))]
            ids[-1] = 0
            out.append(ids)
        return out

    def fitted(self, docs=20, seed=7, max_concepts=32):
        rng = np.random.default_rng(41)
        pool = self.corpus(rng, docs=docs + 6)
        return TabularNextTokenModel(
            self.V, embed_dim=16, max_concepts=max_concepts, eos=0, seed=seed,
        ).fit(pool[:docs], calibration_sequences=pool[docs:])

    def test_the_model_is_the_tabular_concept_model_with_no_second_engine(self):
        model = self.fitted()
        self.assertIsInstance(model.model, ConceptModel)
        self.assertEqual(model.model.labels, [])
        self.assertIn('y', model.model.observed_targets)
        self.assertFalse(hasattr(model.model, '_stream_levels'))
        self.assertEqual(len(model._names), model.encoder.compact_width)
        self.assertTrue(model.concepts())

    def test_learning_beats_the_uniform_reading(self):
        rng = np.random.default_rng(41)
        docs = self.corpus(rng, docs=40)
        step1, step2, evaluation = docs[:20], docs[20:32], docs[32:]
        model = TabularNextTokenModel(self.V, embed_dim=16, max_concepts=32, eos=0, seed=7)
        uniform = float(-np.concatenate([model.logp(d) for d in evaluation]).mean())
        self.assertAlmostEqual(uniform, float(np.log(self.V)), places=6)
        model.fit(step1, calibration_sequences=step2)
        first = float(-np.concatenate([model.logp(d) for d in evaluation]).mean())
        self.assertLess(first, uniform - 0.5)

    def test_cursor_matches_the_bulk_probability_and_generation_respects_the_contract(self):
        model = self.fitted()
        rng = np.random.default_rng(3)
        doc = self.corpus(rng, docs=1)[0]
        distribution = model.distribution(doc[:20])
        self.assertEqual(distribution.shape, (self.V,))
        self.assertAlmostEqual(float(distribution.sum()), 1.0, places=9)
        cursor = model.cursor(list(doc[:20]))
        np.testing.assert_allclose(cursor.distribution(), distribution, rtol=1e-6, atol=1e-9)
        bulk = float(model.logp(doc, positions=np.array([20]))[0])
        self.assertAlmostEqual(float(np.log(distribution[doc[20]])), bulk, places=5)
        produced = model.generate(list(doc[:12]), 6, temperature=0.0)
        self.assertEqual(len(produced), 6)
        self.assertNotIn(0, model.generate(list(doc[:12]), 6, temperature=0.0, stop={0}))
        with_prompt = model.generate(list(doc[:12]), steps=3)
        self.assertEqual(with_prompt[:12], list(doc[:12]))
        self.assertEqual(len(with_prompt), 15)

    def test_calibrated_weights_survive_export_and_invalid_weights_are_rejected(self):
        # Random outcomes can legitimately reject the conditional during calibration.
        from test_multiconcept import context_documents
        train, calibration, probe = context_documents()
        model = TabularNextTokenModel(16, seed=7, max_concepts=16).fit(
            train, calibration_sequences=calibration)
        conditional = model.model.observed_targets['y']['conditional']
        conditional['powers'] = (.85, 1.15)
        conditional.pop('innovation', None)
        doc = np.tile(probe, 3)
        expected = model.logp(doc)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.safetensors'
            model.save(path)
            loaded = TabularNextTokenModel.load(path)
            self.assertEqual(list(loaded.model.observed_targets['y']['conditional']['powers']), [.85, 1.15])
            np.testing.assert_allclose(loaded.logp(doc), expected, atol=1e-5)
            from acan.core import innovation
            moments = model.model.outcome['innovation']
            self.assertEqual(moments['count'].sum(), model.model.rows)
            residual = innovation.factor(moments, conditional['B'])
            conditional['innovation'] = dict(residual, strength=3.)
            actual = model.logp(doc)
            self.assertGreater(np.max(np.abs(actual - expected)), 1e-4)
            model.save(path)
            loaded = TabularNextTokenModel.load(path)
            np.testing.assert_allclose(loaded.logp(doc), actual, atol=1e-5)
            prompt = doc[:20]
            next_p = loaded.cursor(list(prompt)).distribution()
            self.assertAlmostEqual(float(np.log(next_p[doc[20]])), actual[19], places=5)
            conditional['innovation']['strength'] = -1.
            model.save(path)
            with self.assertRaisesRegex(ValueError, 'residua'):
                TabularNextTokenModel.load(path)
            conditional.pop('innovation')
            conditional['powers'] = (0., 1.)
            model.save(path)
            with self.assertRaisesRegex(ValueError, 'Pesi di calibrazione'):
                TabularNextTokenModel.load(path)

    def test_graph_sample_keeps_primary_parents_and_distinguishes_continuations(self):
        # The heaviest concept is unchanged. The smaller sibling pair is a real split.
        links = np.array([[1., 0., 0., 0.], [0., 0., .25, 0.], [0., 1., .75, 1.]])
        levels = [dict(mass=np.array([.7, .2, .1])), dict(mass=np.array([.7, .1, .15, .05]), parents=links)]
        selected, carried = TabularNextTokenModel._graph_sample(levels, 2)
        self.assertEqual(selected[1], [2, 1])
        self.assertEqual(set(selected[0]), {1, 2})
        np.testing.assert_array_equal(carried[1], [True, False, False, False])

    def test_graph_and_explain_show_the_concept_level(self):
        model = self.fitted()
        rng = np.random.default_rng(5)
        doc = self.corpus(rng, docs=1)[0]
        produced = model.generate(list(doc[:10]), 4, temperature=0.0)
        walk = model.explain(list(doc[:10]), produced, lambda ids: f'w{ids[0]}')
        self.assertEqual(len(walk['steps']), 4)
        for step in walk['steps']:
            self.assertEqual(len(step['levels']), 1)
            self.assertTrue(step['levels'][0]['says'])
        graph = model.graph(top=16, decode=lambda ids: f'w{ids[0]}')
        self.assertTrue(graph.get('nodes'))
        self.assertTrue(all(n['role'] for n in graph['nodes']))

    def test_progress_callback_is_not_saved_and_save_load_round_trips(self):
        rng = np.random.default_rng(13)
        docs = self.corpus(rng, docs=14)
        events = []
        model = TabularNextTokenModel(self.V, embed_dim=12, max_concepts=24, eos=0, seed=0)
        model.fit(docs, progress=events.append)
        self.assertTrue(events)
        self.assertIsNone(model.model.report)
        expected = model.logp(docs[0])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pkl'
            model.save(path)
            head = path.read_bytes()[:1]
            loaded = TabularNextTokenModel.load(path)
        self.assertNotEqual(head, b'\x80')
        self.assertIsNone(loaded.model.report)
        np.testing.assert_allclose(loaded.logp(docs[0]), expected, rtol=1e-5, atol=1e-5)
        self.assertTrue(loaded.graph(top=4).get('nodes'))

    def test_train_function_returns_a_working_model(self):
        rng = np.random.default_rng(17)
        docs = self.corpus(rng, docs=16)
        model = train_tabular_next_token(docs, self.V, 16, max_concepts=24, eos=0, seed=0)
        self.assertIsInstance(model.model, ConceptModel)
        self.assertEqual(model.logp(docs[0]).shape, (len(docs[0]) - 1,))

    def test_tabular_trainer_archive_round_trip_and_standalone_export(self):
        import importlib.util
        if not (importlib.util.find_spec('transformers') and importlib.util.find_spec('safetensors')):
            self.skipTest('Requires transformers and safetensors')
        from acan.lm.concept_trainer import run_training
        from acan.lm.exporting import export_huggingface
        from acan.lm.project_archive import append_import, begin_import, export_project, finish_import
        from acan.lm.queue_options import validate_options
        from acan.lm.store import Store, digest_file
        from acan.lm.tabular_trainer import generate_tabular

        with tempfile.TemporaryDirectory() as root_src, tempfile.TemporaryDirectory() as root_dst:
            store = Store(root_src)
            owner = 'a' * 64
            corpus_id = 'c' * 32
            cdir = store.directory('corpora', corpus_id)
            cdir.mkdir(parents=True, exist_ok=True)
            import json as _json
            lines = [
                _json.dumps({'text': f"Documento {i}: il fiume scorre lento nella valle verde. La capitale della Francia è Parigi e il mare brilla."})
                for i in range(120)
            ]
            raw = ('\n'.join(lines) + '\n').encode('utf-8')
            (cdir / 'corpus').write_bytes(raw)
            chash = digest_file(cdir / 'corpus')
            with store.db() as db:
                db.execute('INSERT INTO corpora VALUES(?,?,?,?,?,?,?)',
                           (corpus_id, owner, 'prosa.jsonl', len(raw), len(raw), 'ready', chash))

            cfg = validate_options(dict(
                corpus_id=corpus_id,
                architecture='tabular-next',
                routing_profile='concept-pairs-v1',
                vocabulary=4096,
                sequence_length=16,
                validation_batches=1,
                save_steps=1,
                chat_probes=True,
                probe_prompts=['Qual è la capitale della Francia?'],
                tabular_start_dim=16,
                tabular_max_concepts=128,
                tabular_step_rows=4000,
                concept_piece=10000,
            ))
            cfg['series'] = dict(id='s1', order=0, variant='queue', label='prosa.txt')
            job = store.create_job(owner, cfg)
            run_training(root_src, job['id'])

            done = store.job(job['id'], owner)
            self.assertEqual(done['status'], 'completed')
            self.assertIsNotNone(done['progress']['baseline_nll'])
            self.assertLess(done['progress']['validation_nll'], done['progress']['baseline_nll'])
            self.assertTrue(done['progress']['concepts_per_level'])
            self.assertEqual(done['progress']['trace_kind'], 'calibration')
            self.assertEqual(done['progress']['best_validation_nll'], done['progress']['validation_nll'])

            jdir = store.directory('jobs', job['id'])
            self.assertEqual(done['progress']['tokens_trained'], (jdir / 'train.bin').stat().st_size // 4)
            self.assertTrue((jdir / 'answers.jsonl').is_file())
            self.assertTrue((jdir / 'answer_paths.json').is_file())

            cp_dir = jdir / 'checkpoints' / done['checkpoint']
            gen = generate_tabular(
                store, done,
                dict(prompt='Qual è la capitale?', chat=True, max_new_tokens=8, checkpoint=done['checkpoint'], temperature=0.0),
                cp_dir,
            )
            self.assertNotIn('<|im_start|>user', gen['text'])
            self.assertLessEqual(gen['generated_tokens'], 8)

            hf_zip = export_huggingface(store, done, done['checkpoint'])
            self.assertTrue(hf_zip.is_file())

            with export_project(store, owner, job['id']) as arc_stream:
                arc_bytes = arc_stream.read()
            dst_store = Store(root_dst)
            imp = begin_import(dst_store, owner, len(arc_bytes))
            for off in range(0, len(arc_bytes), 1024 * 1024):
                append_import(dst_store, owner, imp['id'], off, arc_bytes[off:off + 1024 * 1024])
            imported = finish_import(dst_store, owner, imp['id'])
            self.assertEqual(imported['config']['architecture'], 'tabular-next')
            self.assertEqual(imported['status'], 'completed')

    @unittest.skipUnless(__import__('importlib.util').util.find_spec('dash') is not None, 'Requires the ui extra')
    def test_tabular_summary_reports_the_fraction_of_each_named_phase(self):
        from acan.vis.long_training import _tabular_summary
        cfg = dict(total_steps=225, tabular_step_rows=200_000, tabular_start_dim=32)
        prog_scale = dict(
            step=0, tokens_trained=0, baseline_nll=10.373, validation_nll=10.373,
            reading=dict(vocabulary=32000),
            structure=dict(phase='scale', done=22_500_000, piece=45_000_000, speed=20_000.0,
                           live_nll=10.373, label='scala'),
        )
        profiles = dict(prog_scale, structure=dict(prog_scale['structure'], phase='profiles'))
        out_profiles = _tabular_summary(profiles, cfg, status='running')
        self.assertEqual(float(out_profiles.children[0].value), 50.)
        self.assertIn('Profili dei simboli', str(out_profiles))
        out_scale = _tabular_summary(prog_scale, cfg, status='running')
        self.assertAlmostEqual(float(out_scale.children[0].value), 50.0, places=1)
        prog_learn = dict(
            step=0, tokens_trained=22_500_000, baseline_nll=10.373, validation_nll=6.25,
            reading=dict(vocabulary=32000),
            structure=dict(phase='learn', done=22_500_000, piece=45_000_000, speed=18_000.0,
                           live_nll=6.25, label='lettura e statistiche'),
        )
        out_learn = _tabular_summary(prog_learn, cfg, status='running')
        self.assertAlmostEqual(float(out_learn.children[0].value), 50.0, places=1)


if __name__ == '__main__':
    unittest.main()
