"""Generative ACAN 13 worker contract: stop tokens, retired checkpoint errors, piece budget and queue lifecycle."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from acan.lm.concept_lm import OLD_CHECKPOINT, from_checkpoint_arrays


class DocumentMemoryTests(unittest.TestCase):
    def test_an_answer_ends_where_a_new_turn_would_start(self):
        from acan.lm.probes import stop_tokens

        class Tokens:
            eos_token_id, unk_token_id = 0, 3
            convert_tokens_to_ids = staticmethod({'<|im_start|>': 1, '<|im_end|>': 2}.get)

        self.assertEqual(sorted(stop_tokens(Tokens())), [0, 1, 2])

    def test_checkpoints_of_removed_models_say_so(self):
        for arrays in ({'level0.keys': np.zeros(1)}, {'text_graph': np.zeros(1)},
                       {'pair_text': np.zeros(1)}, {'unified_lm.config': np.zeros(1)}):
            with self.assertRaisesRegex(ValueError, 'non fa più parte'):
                from_checkpoint_arrays(arrays)
        self.assertIn('Riaddestra', OLD_CHECKPOINT)


class PieceBudgetTests(unittest.TestCase):
    def test_a_step_is_capped_by_the_memory_of_the_worker(self):
        from acan.lm.queue_options import piece_tokens
        self.assertEqual(piece_tokens(dict(concept_piece=1_000_000)), 1_000_000)
        self.assertEqual(piece_tokens(dict(concept_piece=1_000_000), 1 << 30), 262_144)
        self.assertEqual(piece_tokens(dict(concept_piece=1_000_000), 64 << 20), 16_384)
        self.assertEqual(piece_tokens(dict(concept_piece=10_000), 1 << 30), 10_000)
        self.assertEqual(piece_tokens(dict(concept_piece=1_000_000), 1 << 20), 10_000)


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('transformers', 'tokenizers', 'safetensors')),
                     'Worker dependencies required')
class UnifiedQueueLifecycleTests(unittest.TestCase):
    def test_unified_tabular_queue_training_evaluation_generation_and_export(self):
        from acan.lm.concept_trainer import evaluate, generate, run_training
        from acan.lm.exporting import export_bundle, export_huggingface
        from acan.lm.queue_options import validate_options
        from acan.lm.store import Store, owner_key
        from acan.lm.tabular_lm import TabularNextTokenModel
        from acan.lm.tabular_trainer import load_tabular_checkpoint
        import zipfile

        words = 'il gatto dorme sul tetto e la luna guarda la città mentre il cane abbaia piano'.split()
        rng = np.random.default_rng(0)

        def corpus(store, owner, name, documents):
            lines = []
            for i in range(documents):
                body = ' '.join(rng.choice(words, 36))
                lines.append(json.dumps(dict(text=f'<|im_start|>user\nCiao {i}<|im_end|>\n<|im_start|>assistant\n{body}<|im_end|>')))
            raw = ('\n'.join(lines) + '\n').encode()
            item = store.create_corpus(owner, name, len(raw))
            store.append_corpus(item['id'], owner, 0, raw)
            store.finish_corpus(item['id'], owner)
            return item

        with tempfile.TemporaryDirectory() as root:
            store = Store(root)
            owner = owner_key('a' * 64)
            first = corpus(store, owner, 'uno.jsonl', 160)
            cfg = validate_options(dict(
                protocol='controlled-v1', architecture='tabular-next', routing_profile='concept-pairs-v1',
                vocabulary=4000, sequence_length=64, validation_batches=4, save_steps=2,
                concept_piece=10_000, tabular_max_concepts=24, tabular_start_dim=12,
                tabular_refine_rows=512, chat_probes=True, probe_prompts=['Ciao!'],
                device='cpu', corpus_id=first['id'], name='Coda ACAN 13 · 1',
            ))
            job = store.create_job(owner, cfg)
            store.update(job['id'], status='queued')
            run_training(root, job['id'])
            done = store.job(job['id'])
            self.assertEqual(done['status'], 'completed', done['error'])
            progress = done['progress']
            self.assertLess(progress['validation_nll'], progress['baseline_nll'])
            self.assertTrue(progress['concepts_per_level'])

            saved = store.directory('jobs', job['id']) / 'checkpoints' / done['checkpoint']
            loaded, saved_state = load_tabular_checkpoint(saved)
            self.assertIsInstance(loaded, TabularNextTokenModel)
            self.assertEqual(saved_state['step'], progress['step'])
            self.assertTrue(progress['network']['pure_concepts'])
            self.assertEqual(progress['network']['perspectives'], loaded.describe()['perspectives'])
            self.assertEqual(progress['network']['bank_slots'], loaded.describe()['bank_slots'])
            self.assertIsNone(loaded._active_disc_head())

            answers = [json.loads(line) for line in (store.directory('jobs', job['id']) / 'answers.jsonl').read_text().splitlines()]
            self.assertTrue(answers and answers[-1]['answers'][0]['question'] == 'Ciao!')

            result = generate(store, done, dict(prompt='Ciao!', chat=True, max_new_tokens=16, temperature=0., seed=0,
                                                checkpoint=done['checkpoint']), saved)
            self.assertLessEqual(result['generated_tokens'], 16)

            scores = evaluate(store, done, dict(test_batches=4, context_lengths=[32, 128], new_tokens=6), saved, lambda: None)
            self.assertTrue(np.isfinite(scores['nll']) and scores['tokens'] > 0)
            self.assertTrue(scores['tabular_model'])
            self.assertEqual([row['prompt_tokens'] for row in scores['performance']], [32, 128])

            for exporter in (export_bundle, export_huggingface):
                with zipfile.ZipFile(exporter(store, done, done['checkpoint'])) as archive:
                    names = set(archive.namelist())
                    self.assertIn('model.safetensors', names)
                    self.assertNotIn('model.pkl', names)
                    self.assertIn('generate.py', names)
                    self.assertIn('acan/core/concepts.py', names)
                    self.assertIn('acan/core/discriminative.py', names)
                    self.assertIn('acan/core/composition.py', names)
                    card = archive.read('README.md').decode('utf-8')
                    self.assertIn('pipeline_tag: text-generation', card)
                    self.assertIn('library_name: acan-tabular', card)
                    self.assertIn('model.safetensors', card)
                    cfg_exp = json.loads(archive.read('config.json').decode('utf-8'))
                    self.assertEqual(cfg_exp['model_type'], 'acan-tabular')
                    self.assertEqual(cfg_exp['weights_file'], 'model.safetensors')
                    self.assertEqual(cfg_exp['acan_version'], '15.0.0')
                    self.assertTrue(cfg_exp['checkpoint_format'].endswith('/v11'))
                    self.assertTrue(cfg_exp['pure_concepts'])
                    self.assertNotIn('Concept-FiLM', card)


if __name__ == '__main__':
    unittest.main()
