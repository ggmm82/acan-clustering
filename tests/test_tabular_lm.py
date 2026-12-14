"""Tests for the pure tabular next-token model."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from acan.lm.tabular_lm import TabularNextTokenModel, train_tabular_next_token
from acan.lm.unified_concept_lm import build_token_space


class TabularNextTokenTest(unittest.TestCase):
    V = 16
    A, B, C, D = 1, 2, 3, 4
    FILL = np.arange(5, V)

    def sequence(self, rng, cue, target=None, length=40):
        ids = rng.choice(self.FILL, size=length).astype(np.int64)
        ids[-2] = cue
        if target is not None:
            ids[-1] = target
        return ids

    def test_pure_tabular_model_predicts_from_the_whole_window(self):
        rng = np.random.default_rng(7)
        train = [self.sequence(rng, self.A, self.C) for _ in range(160)]
        train += [self.sequence(rng, self.B, self.D) for _ in range(160)]
        model = TabularNextTokenModel(
            self.V, token_vocab=[self.A, self.B, self.C, self.D],
            ngram_vocab=[(self.A,), (self.B,)], segments=4, window=64,
            eos=0, max_concepts=64, seed=3,
        ).fit(train)
        test = [self.sequence(rng, self.A) for _ in range(60)]
        test += [self.sequence(rng, self.B) for _ in range(60)]
        expected = [self.C] * 60 + [self.D] * 60
        predicted = [model.next_token(seq) for seq in test]
        self.assertGreaterEqual(float(np.mean(np.asarray(predicted) == expected)), .9)

    def test_semantic_target_with_ppmi_embeddings_at_32k(self):
        vocabulary = 32000
        fill = np.arange(5, vocabulary)
        rng = np.random.default_rng(5)

        def sequence(cue, target=None, length=32):
            ids = rng.choice(fill, size=length).astype(np.int64)
            ids[-2] = cue
            if target is not None:
                ids[-1] = target
            return ids

        train = [sequence(self.A, self.C) for _ in range(10)]
        train += [sequence(self.B, self.D) for _ in range(10)]
        emb = build_token_space(np.concatenate(train), vocabulary, 16, eos=0)[0]
        model = TabularNextTokenModel(
            vocabulary, token_vocab=[self.A, self.B, self.C, self.D],
            ngram_vocab=[(self.A,), (self.B,)], segments=4, window=64,
            eos=0, semantic=True, embeddings=emb, max_concepts=16, seed=0,
        ).fit(train)
        test = [sequence(self.A) for _ in range(5)] + [sequence(self.B) for _ in range(5)]
        expected = [self.C] * 5 + [self.D] * 5
        predicted = [model.next_token(seq) for seq in test]
        self.assertGreaterEqual(float(np.mean(np.asarray(predicted) == expected)), .9)

    def test_rows_are_sampled_and_generation_is_incremental(self):
        rng = np.random.default_rng(11)
        seq = rng.integers(0, self.V, size=1200).astype(np.int64)
        model = TabularNextTokenModel(
            self.V, token_vocab=list(range(self.V)), segments=8, window=1200,
            eos=0, max_concepts=32, seed=0,
        ).fit([seq], max_rows=128)
        rows, labels = model._rows([seq], max_rows=128)
        self.assertLessEqual(len(rows), 128)
        self.assertEqual(len(rows), len(labels))
        cursor = model.cursor(seq[:50])
        distribution = cursor.distribution()
        self.assertEqual(distribution.shape, (self.V,))
        self.assertAlmostEqual(float(distribution.sum()), 1.0, places=6)
        cursor.observe(int(np.argmax(distribution)))
        self.assertEqual(len(cursor.ids), 51)
        self.assertEqual(model.logp(seq, np.array([1, 10, 50])).shape, (3,))

    def test_train_save_load_and_generate(self):
        vocabulary = 32000
        fill = np.arange(5, vocabulary)
        rng = np.random.default_rng(5)

        def sequence(cue, target=None, length=32):
            ids = rng.choice(fill, size=length).astype(np.int64)
            ids[-2] = cue
            if target is not None:
                ids[-1] = target
            return ids

        train = [sequence(self.A, self.C) for _ in range(8)]
        train += [sequence(self.B, self.D) for _ in range(8)]
        model = train_tabular_next_token(
            train, vocabulary, 16, semantic=True, token_vocab=[self.A, self.B, self.C, self.D],
            ngram_vocab=[(self.A,), (self.B,)], segments=4, window=64, eos=0,
            max_concepts=16, seed=0,
        )
        prompt = sequence(self.A)[:-1]
        expected = model.next_token(prompt)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pkl'
            model.save(path)
            loaded = TabularNextTokenModel.load(path)
        self.assertEqual(loaded.next_token(prompt), expected)
        generated = loaded.generate(prompt, steps=3)
        self.assertEqual(len(generated), len(prompt) + 3)
    def test_progress_callback_is_not_saved_in_the_checkpoint(self):
        rng = np.random.default_rng(13)
        seq = rng.integers(0, self.V, size=120).astype(np.int64)
        events = []
        model = TabularNextTokenModel(
            self.V, token_vocab=list(range(self.V)), segments=4, window=128,
            eos=0, max_concepts=32, seed=0,
        ).fit([seq], progress=events.append)
        self.assertTrue(events)
        self.assertIsNone(model.model.report)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pkl'
            model.save(path)
            loaded = TabularNextTokenModel.load(path)
        self.assertIsNone(loaded.model.report)
        self.assertTrue(loaded.graph(top=4).get('nodes'))

    def test_unified_tabular_concept_model_discovers_multilevel_graph_and_episodic_recall(self):
        from acan.core.concepts import ConceptModel

        rng = np.random.default_rng(41)
        vocab = 48
        # Build a multi-horizon generative process:
        # - Global topic header at start of document (token 1 vs token 2) selects topic vocabulary (10..17 vs 18..25)
        # - Local pair (3, 4) -> 5 and (4, 3) -> 6 tests exact local order
        # - Remote episodic entity pair (7, 8) -> ent (26..45) introduced early and queried 100+ tokens later!
        def make_doc(r_gen):
            topic = int(r_gen.choice([1, 2]))
            pool = np.arange(10, 18) if topic == 1 else np.arange(18, 26)
            ent = int(r_gen.integers(26, 46))
            doc = r_gen.choice(pool, size=150).astype(np.int64)
            doc[0], doc[1], doc[2] = topic, topic, topic
            doc[8:11] = [7, 8, ent]
            for pos in (35, 75, 115):
                if r_gen.random() < 0.5:
                    doc[pos:pos + 3] = [3, 4, 5]
                else:
                    doc[pos:pos + 3] = [4, 3, 6]
            doc[135:138] = [7, 8, ent]
            doc[-1] = 0
            return doc

        step1 = [make_doc(rng) for _ in range(40)]
        step2 = [make_doc(rng) for _ in range(40)]
        cal = [make_doc(rng) for _ in range(12)]
        eval_docs = [make_doc(rng) for _ in range(20)]

        model = TabularNextTokenModel(vocab, embed_dim=20, max_concepts=256, eos=0, seed=7, multiview=True, auto_dim=False)
        self.assertIsInstance(model.model, ConceptModel)
        nll0 = float(-np.concatenate([model.logp(d) for d in eval_docs]).mean())

        model.fit(step1, calibration_sequences=cal)
        lps1 = np.concatenate([model.logp(d) for d in eval_docs])
        self.assertTrue((lps1 <= 0.0).all())
        nll1 = float(-lps1.mean())
        self.assertLess(nll1, nll0 - 1.0)

        model.partial_fit(step2, calibration_sequences=cal)
        nll2 = float(-np.concatenate([model.logp(d) for d in eval_docs]).mean())
        self.assertLessEqual(nll2, nll1)

        desc = model.describe(decode=lambda ids: f'w{ids[0]}')
        self.assertGreaterEqual(len(desc['concepts_per_level']), 2)
        self.assertTrue(desc['network']['episodic_active'])

        # Verify exact streaming cursor parity with logp and stop-token / no-echo generation contract
        sample_doc = eval_docs[0]
        cur = model.cursor(sample_doc[:137])
        dist = cur.distribution()
        self.assertAlmostEqual(float(dist.sum()), 1.0, places=6)
        lp_bulk = float(model.logp(sample_doc, positions=np.array([137]))[0])
        self.assertAlmostEqual(float(np.log(dist[sample_doc[137]])), lp_bulk, places=5)
        # Episodic recall at distance > 125 tokens predicts the exact document entity!
        self.assertEqual(int(np.argmax(dist)), int(sample_doc[137]))

        # Service generation signature returns only new tokens and stops on stop token
        out_new = model.generate(sample_doc[:20], 10, stop={0}, temperature=0.5, seed=3)
        self.assertLessEqual(len(out_new), 10)
        self.assertNotIn(0, out_new)

        walk = model.explain(sample_doc[:10], sample_doc[10:14], lambda t: f'w{t[0]}')
        self.assertEqual(len(walk['steps']), 4)
        graph = model.graph(top=24, decode=lambda t: f'w{t[0]}')
        self.assertGreaterEqual(len({n['layer'] for n in graph['nodes']}), 2)
        self.assertTrue(any(e['kind'] == 'porta a' for e in graph['edges']))

        # Safe safetensors round-trip (first byte is NOT pickle 0x80)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'model.pkl'
            model.save(p)
            self.assertNotEqual(p.read_bytes()[:1], b'\x80')
            reloaded = TabularNextTokenModel.load(p)
        self.assertIsInstance(reloaded.model, ConceptModel)
        np.testing.assert_allclose(reloaded.logp(sample_doc), model.logp(sample_doc), atol=1e-5)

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

            jdir = store.directory('jobs', job['id'])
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

            # Export HuggingFace standalone zip
            hf_zip = export_huggingface(store, done, done['checkpoint'])
            self.assertTrue(hf_zip.is_file())

            # Export .acan project archive and re-import into a fresh Store
            with export_project(store, owner, job['id']) as arc_stream:
                arc_bytes = arc_stream.read()
            dst_store = Store(root_dst)
            imp = begin_import(dst_store, owner, len(arc_bytes))
            for off in range(0, len(arc_bytes), 1024 * 1024):
                append_import(dst_store, owner, imp['id'], off, arc_bytes[off:off + 1024 * 1024])
            imported = finish_import(dst_store, owner, imp['id'])
            self.assertEqual(imported['config']['architecture'], 'tabular-next')
            self.assertEqual(imported['status'], 'completed')


if __name__ == '__main__':
    unittest.main()



