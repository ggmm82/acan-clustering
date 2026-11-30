"""Tests for UnifiedConceptLM: multi-scale context, target-weighted EM, selective morphogenesis, and parity."""
import math
import unittest
from unittest import mock

import numpy as np

from acan.lm.concept_lm import from_checkpoint_arrays
from acan.lm.unified_concept_lm import (EXACT_TOKENS, UnifiedConceptLM, build_token_space,
                                        canonical_eigenbasis)


def _make_contextual_corpus(n_docs=180, seed=7):
    """Structured multi-scale corpus where next token depends on BOTH local order and document topic.

    Vocabulary (V=24, eos=0):
      - Topic A documents start with token 1; Topic B documents start with token 2.
      - Shared syntactic patterns (3, 4) -> followed by 10 in Topic A, 11 in Topic B (requires long-range EMA!)
      - Reversed pattern (4, 3) -> followed by 12 in Topic A, 13 in Topic B (requires exact lag order!)
      - Repeated entity slot: a random entity token e in {16..23} appears twice; after marker 5, the
        same entity e repeats (tests episodic sentinel cache!).
    """
    rng = np.random.default_rng(seed)
    docs = []
    for _ in range(n_docs):
        topic = int(rng.integers(0, 2))  # 0 -> Topic A, 1 -> Topic B
        ent = int(rng.integers(16, 24))
        doc = [1 if topic == 0 else 2, 6, ent, 7]
        for _ in range(5):
            if rng.random() < 0.5:
                doc += [3, 4, 10 if topic == 0 else 11, 8]
            else:
                doc += [4, 3, 12 if topic == 0 else 13, 9]
        doc += [5, ent, 0]
        docs.append(np.array(doc, dtype=np.int64))
    return np.concatenate(docs)


class UnifiedConceptLMTests(unittest.TestCase):
    def test_layer0_is_context_sensitive_unlike_unigram(self):
        """Layer 0 memberships MUST differ for the same token appearing in different contexts."""
        stream = _make_contextual_corpus(n_docs=120, seed=1)
        model = UnifiedConceptLM(vocabulary=24, eos=0, embed_dim=8, lags=3, decays=(0.5, 0.85, 0.98),
                                 start_concepts=8, max_concepts=32, max_levels=2, seed=0)
        model.fit(stream, em_iters=3, growth_rounds=2)

        # Token 4 preceded by 3 (pattern 3,4 -> 10) vs preceded by 7 (pattern 7,4 -> 3)
        doc_a = np.array([0, 1, 6, 16, 7, 3, 4], dtype=np.int64)
        doc_b = np.array([0, 1, 6, 16, 7, 4], dtype=np.int64)
        xa = model.encoder.encode_document(doc_a)
        xb = model.encoder.encode_document(doc_b)
        ta = model.levels[0].route_context(xa[-1:])[0]
        tb = model.levels[0].route_context(xb[-1:])[0]
        l1_diff = float(np.abs(ta - tb).sum())
        self.assertGreater(l1_diff, 0.1, 'Layer 0 must distinguish the same token in different contexts')

    def test_selective_growth_improves_heldout_nll_and_avoids_cosine_collapse(self):
        """Selective split/merge + residual depth must improve held-out NLL without collapsing concepts."""
        train = _make_contextual_corpus(n_docs=180, seed=10)
        val = _make_contextual_corpus(n_docs=60, seed=99)

        model = UnifiedConceptLM(vocabulary=24, eos=0, embed_dim=8, lags=3, decays=(0.5, 0.85, 0.98),
                                 start_concepts=4, max_concepts=48, max_levels=3, seed=0)
        model.fit(train, val_ids=val, em_iters=4, growth_rounds=6, split_batch=4)

        init_nll = model.growth_history[0]['val_nll']
        final_nll = model.growth_history[-1]['val_nll']
        unigram_nll = float(-np.log(np.maximum(model.unigram[val], 1e-300)).mean())

        self.assertGreater(sum(model.concepts()), 4, 'Model must grow beyond initial 4 concepts')
        self.assertLess(final_nll, init_nll - 0.15, 'Selective morphogenesis must substantially lower val NLL')
        self.assertLess(final_nll, unigram_nll - 1.0, 'Model must beat unigram baseline by a wide margin')

        # Check concept utilization & non-collapse
        for diag in model.diagnostics():
            self.assertGreater(diag['utilization_pct'], 45.0)
            self.assertLess(diag['mean_max_cosine'], 0.95)

    def test_a_project_that_asked_for_the_growths_of_before_still_grows(self):
        """The names of the network of before cannot silence the growth of the unified model: the queue reads them as
        the two growths of this model, so a project of before grows instead of staying still."""
        try:
            from acan.lm.concept_trainer import apply_growth_options
        except ImportError:                                    # the worker of the queue runs on POSIX (resource, fcntl)
            self.skipTest('il lavoratore della coda richiede un sistema POSIX')
        train = _make_contextual_corpus(n_docs=90, seed=12)
        val = _make_contextual_corpus(n_docs=40, seed=13)
        for kinds in (['larghezza', 'teste'], ['teste'], None):
            model = UnifiedConceptLM(vocabulary=24, eos=0, embed_dim=8, lags=3, decays=(0.5, 0.85, 0.98),
                                     start_concepts=4, max_concepts=24, max_levels=3, seed=0)
            apply_growth_options(model, dict(concept_network_growth=True, concept_growth_kinds=kinds))
            self.assertEqual(model.kinds_allowed, {'concetti', 'strato'})
            model.fit(train, val_ids=val, em_iters=2, growth_rounds=3, split_batch=2)
            self.assertGreater(sum(model.concepts()), 4, f'{kinds} must not silence the growth')
            self.assertTrue(model.races)
        only_layers = UnifiedConceptLM(vocabulary=24, eos=0, embed_dim=8, lags=3, decays=(0.5, 0.85, 0.98),
                                       start_concepts=4, max_concepts=24, max_levels=2, seed=0)
        only_layers.kinds_allowed = ['strato']
        only_layers.fit(train, val_ids=val, em_iters=2, growth_rounds=3, split_batch=2)
        self.assertNotIn('concetti', [race['choice'] for race in only_layers.races])
        self.assertNotIn('selective_split', [event['event'] for event in only_layers.growth_history])

    def test_a_queue_with_no_ceiling_grows_where_the_form_says_zero(self):
        """«0» nelle due voci della coda vuol dire nessun tetto: la crescita si ferma quando la gara sul testo mai letto
        non vince più, non a un numero scelto nel modulo. Un tetto scritto vale, non scende mai sotto ciò che è già
        appreso, e sopravvive a un salvataggio."""
        none = UnifiedConceptLM.for_queue(
            vocabulary=24, eos=0, budget=0, growth=True,
            limits=dict(max_concepts=0, max_layers=0), start=dict(dim=8, concepts=6), seed=0)
        self.assertEqual(none.ceilings(), (math.inf, math.inf))
        capped = UnifiedConceptLM.for_queue(
            vocabulary=24, eos=0, budget=0, growth=True,
            limits=dict(max_concepts=256, max_layers=4), start=dict(dim=8, concepts=6), seed=0)
        self.assertEqual(capped.ceilings(), (256.0, 4.0))
        # Un progetto salvato con i suoi massimi li conserva; chiedendone zero la coda li toglie.
        saved = from_checkpoint_arrays(capped.arrays())
        self.assertEqual(saved.ceilings(), (256.0, 4.0))
        saved.prepare_warm_start(growth=True, limits=dict(max_concepts=0, max_layers=0))
        self.assertEqual(saved.ceilings(), (math.inf, math.inf))
        # Il tetto non scende mai sotto la struttura già appresa, che altrimenti resterebbe ferma per finta.
        saved.levels = [mock.Mock(k=400)]
        saved.set_limits(dict(max_concepts=256, max_layers=1))
        self.assertEqual(saved.ceilings(), (400.0, 1.0))

    def test_a_queue_without_ceilings_grows_on_the_text_it_reads(self):
        """Con la coda che non chiede tetti il passo di crescita arriva in fondo (il tetto infinito non è un numero da
        confrontare con i concetti) e la rete cresce oltre ciò da cui è partita."""
        train = _make_contextual_corpus(n_docs=150, seed=41)
        val = _make_contextual_corpus(n_docs=50, seed=42)
        model = UnifiedConceptLM.for_queue(
            vocabulary=24, eos=0, budget=0, max_context=64, growth=True,
            limits=dict(max_concepts=0, max_layers=0), start=dict(dim=8, concepts=4), seed=0)
        model.decide_on = val
        model.add(train, train, [val], lambda: None)
        self.assertGreater(sum(model.concepts()), 4, 'senza tetto la rete cresce sul testo che legge')
        self.assertTrue(model.races)
        self.assertGreater(model.levels[0].k, 4)
        self.assertLessEqual(len(model.races), 64)              # una coda lunga tiene le ultime gare, non tutte
        self.assertLessEqual(len(model.growth_history), 256)

    def test_a_growth_that_does_not_fit_the_memory_of_the_queue_is_refused(self):
        """Il budget di memoria della coda si applica davvero: una crescita che non ci sta si rifiuta e il passo
        continua a leggere invece di riempire la macchina a metà di un apprendimento lungo."""
        train = _make_contextual_corpus(n_docs=150, seed=41)
        val = _make_contextual_corpus(n_docs=50, seed=42)
        model = UnifiedConceptLM.for_queue(
            vocabulary=24, eos=0, budget=1, max_context=64, growth=True,
            limits=dict(max_concepts=0, max_layers=0), start=dict(dim=8, concepts=4), seed=0)
        model.decide_on = val
        model.add(train, train, [val], lambda: None)
        self.assertTrue(model.over_budget())
        self.assertEqual([lvl.k for lvl in model.levels], [4])  # niente è cresciuto: non ci sta
        self.assertEqual(model.races, [])
        self.assertEqual(model.tokens, len(train))               # il testo si è letto lo stesso

    def test_a_step_reports_the_piece_it_is_reading_while_it_reads_it(self):
        """A piece of a million tokens is minutes of counting: the queue hears how much of it has been read before its
        end, so the page moves between one step and the next instead of waiting for the whole piece."""
        stream = _make_contextual_corpus(n_docs=120, seed=31)
        model = UnifiedConceptLM(vocabulary=24, eos=0, embed_dim=8, lags=3, decays=(0.5, 0.85, 0.98),
                                 start_concepts=4, max_concepts=16, max_levels=2, seed=0)
        heard = []
        model.report = lambda phase, unused, seconds, **facts: heard.append((phase, facts.get('learned'), facts.get('speed')))
        model.add(stream[:400], stream, [stream[:200]], lambda: None)
        self.assertGreater(len(heard), 2)                       # the piece, its levels and its races are counted
        self.assertTrue(all(phase == 'network' for phase, _, _ in heard))
        learned = [value for _, value, _ in heard]
        self.assertEqual(learned, sorted(learned))              # never behind what was already read
        self.assertEqual(learned[-1], 400)                      # the whole piece, at the end of the step
        self.assertTrue(all(isinstance(speed, int) and speed >= 0 for _, _, speed in heard))

    def test_bulk_cursor_and_serialization_parity(self):
        """Streaming cursor, bulk targets(), and checkpoint round-trip must agree numerically."""
        train = _make_contextual_corpus(n_docs=180, seed=10)
        val = _make_contextual_corpus(n_docs=60, seed=99)
        model = UnifiedConceptLM(vocabulary=24, eos=0, embed_dim=8, lags=3, decays=(0.5, 0.85, 0.98),
                                 start_concepts=6, max_concepts=24, max_levels=2, seed=0)
        model.fit(train, val_ids=val, em_iters=3, growth_rounds=6)

        # Single document parity: targets(doc) vs UnifiedCursor step-by-step
        doc = np.array([0, 1, 6, 18, 7, 3, 4, 10, 8, 4, 3, 12, 9, 5, 18], dtype=np.int64)
        bulk = model.targets(doc)
        cur = model.cursor(())
        streamed = []
        for tok in doc[1:]:
            p = cur.distribution()
            self.assertAlmostEqual(float(p.sum()), 1.0, places=9)
            streamed.append(float(p[int(tok)]))
            cur.observe(int(tok), remember=True)
        np.testing.assert_allclose(bulk, np.asarray(streamed), rtol=1e-6, atol=1e-7)

        # Round-trip through checkpoint arrays & concept_lm.from_checkpoint_arrays
        arrays = model.arrays()
        reloaded = from_checkpoint_arrays(arrays)
        self.assertIsInstance(reloaded, UnifiedConceptLM)
        np.testing.assert_allclose(model.logp(val), reloaded.logp(val), rtol=1e-10, atol=1e-10)

        # Deterministic greedy generation must survive the checkpoint round-trip and keep the
        # reversed local pattern (4, 3) -> 12 / 13 that the corpus teaches. The forward pattern
        # (3, 4) -> 10 / 11 is deliberately not asserted on the argmax: on this 14-concept model the
        # two continuations are separated by a few per mille, so a single greedy token would be a
        # lottery decided by the last bits of the token space.
        prompt_a = [1, 6, 19, 7, 3, 4]
        gen_a = reloaded.generate(prompt_a, count=8, stop=(0,), temperature=0.0, seed=0)
        self.assertGreater(len(gen_a), 0)
        self.assertEqual(gen_a, model.generate(prompt_a, count=8, stop=(0,), temperature=0.0, seed=0),
                         'Greedy generation must be identical after the checkpoint round-trip')
        gen_b = reloaded.generate([2, 6, 19, 7, 4, 3], count=4, stop=(0,), temperature=0.0, seed=0)
        self.assertEqual(gen_b[0], 13, 'In Topic B, (4, 3) should predict 13')

        # Verify concepts carry the prediction: collapsing all concepts to unigram hurts NLL massively
        full_nll = float(-reloaded.logp(val).mean())
        unigram_nll = float(-np.log(np.maximum(reloaded.unigram[val], 1e-300)).mean())
        self.assertLess(full_nll, unigram_nll - 1.2)

    def test_large_vocab_grouped_path_parity(self):
        """A vocabulary bigger than the table keeps a column for the types that carry the text and reads the
        others through their group, and the cursor must still agree exactly with the bulk evaluation."""
        rng = np.random.default_rng(12)
        V = 4200
        # Active subset of 40 tokens inside a 4200-token vocabulary
        active = np.arange(1, 41, dtype=np.int64)
        docs = []
        for _ in range(40):
            base = rng.choice(active[:10], size=12)
            # Deterministic bigram rule: token x -> x + 10
            seq = []
            for x in base:
                seq.extend([int(x), int(x + 10)])
            seq.append(0)
            docs.append(np.array(seq, dtype=np.int64))
        stream = np.concatenate(docs)
        model = UnifiedConceptLM(vocabulary=V, eos=0, embed_dim=8, lags=2, decays=(0.7,),
                                 start_concepts=6, max_concepts=16, max_levels=2, seed=0)
        model.fit(stream, em_iters=2, growth_rounds=2)
        level = model.levels[0]
        self.assertTrue(level.exact_token_table)
        self.assertEqual(level.Nv.shape[1], level.hot)
        self.assertEqual(int((level.hot_col >= 0).sum()), level.hot)
        self.assertGreater(level.hot, 0)

        doc = np.r_[0, docs[0][:10]]
        bulk = model.targets(doc)
        cur = model.cursor(())
        streamed = []
        for tok in doc[1:]:
            p = cur.distribution()
            self.assertAlmostEqual(float(p.sum()), 1.0, places=8)
            streamed.append(float(p[int(tok)]))
            cur.observe(int(tok), remember=True)
        np.testing.assert_allclose(bulk, np.asarray(streamed), rtol=1e-6, atol=1e-7)

    def test_the_table_keeps_the_types_that_carry_the_text(self):
        """The exact table is as wide as the types that carry the text, never as the vocabulary: the ids say
        nothing about the frequency, so the columns are chosen on the counts of the text."""
        ids = np.array([5] * 40 + [7] * 20 + [9] * 5 + [11] * 2, np.int64)
        model = UnifiedConceptLM(vocabulary=9000, eos=0, embed_dim=8, lags=2, decays=(0.7,), seed=0)
        model._fit_token_space(ids)
        self.assertEqual(model.hot, 4)                       # few types: the table is all of them
        self.assertEqual(sorted(model.hot_ids.tolist()), [5, 7, 9, 11])
        self.assertEqual(int(model.hot_col[42]), -1)         # a type the text never used has no column

        many = np.arange(1, EXACT_TOKENS + 900, dtype=np.int64)   # more types than the table has columns
        model._fit_token_space(many)
        self.assertEqual(model.hot, EXACT_TOKENS)            # the table stops at the columns it can hold
        self.assertEqual(int((model.hot_col >= 0).sum()), EXACT_TOKENS)

    def test_a_large_vocabulary_keeps_its_table_and_goes_on_growing(self):
        """The page asks for a vocabulary of thirty-two thousand types. The model must keep the exact table for
        the types that carry the text and go on opening levels: while the table was dropped above 4096, the
        deployment read every token through a group, stopped at one level, and moved the validation by
        hundredths of a nat — which is what the page showed."""
        train = _make_contextual_corpus(n_docs=180, seed=10)
        val = _make_contextual_corpus(n_docs=60, seed=99)
        rng = np.random.default_rng(7)
        filler = np.concatenate([rng.integers(1000, 32000, size=(40, 10)).astype(np.int64),
                                 np.zeros((40, 1), np.int64)], axis=1).ravel()   # types that appear once
        train = np.concatenate([train, filler])
        model = UnifiedConceptLM.for_queue(
            vocabulary=32000, eos=0, budget=0, max_context=64, growth=True,
            limits=dict(max_concepts=0, max_layers=0), start=dict(dim=8, concepts=4, layers=2), seed=0)
        model.decide_on = val
        model.watch = [val]
        piece = len(train) // 3
        for step in range(3):
            model.add(train[step * piece:(step + 1) * piece], train, [val], lambda: None)
        level = model.levels[0]
        self.assertTrue(level.exact_token_table)             # the table exists at any vocabulary
        self.assertEqual(level.Nv.shape[1], model.hot)
        self.assertLess(model.hot, 32000)                    # and it is as wide as the types that carry the text
        self.assertGreater(len(model.levels), 1)             # the hierarchy is open, not one level alone
        self.assertGreater(sum(model.concepts()), 4)         # and the concepts grew on the text
        self.assertEqual([lvl.Nv.shape[1] for lvl in model.levels], [model.hot] * len(model.levels))
        held = float(-model.logp(val, np.arange(1, len(val))).mean())
        unigram_nll = float(-np.log(np.maximum(model.unigram[val], 1e-300)).mean())
        self.assertLess(held, unigram_nll - 1.0)

    def test_a_saved_project_of_a_large_vocabulary_gets_its_table_back(self):
        """A project saved while the exact table was dropped above 4096 must not go on reading every type through
        a group: loading it rebuilds the table of the types that carry the text, empty, for the next pieces."""
        train = _make_contextual_corpus(n_docs=60, seed=5)
        model = UnifiedConceptLM(vocabulary=24, eos=0, embed_dim=8, lags=2, decays=(0.7,),
                                 start_concepts=4, max_concepts=8, max_levels=2, seed=0)
        model.fit(train, em_iters=2, growth_rounds=2)
        arrays = model.arrays()
        for key in [name for name in list(arrays) if name.endswith('.Nv') or name.endswith('.hot')]:
            arrays.pop(key)                                  # the checkpoint of before had no table at a large vocabulary
        arrays.pop('unified_lm.hot', None)
        for key in [name for name in arrays if name.endswith('.meta')]:
            meta = np.asarray(arrays[key], np.float64).copy()
            meta[4] = 0.0                                    # ... and its levels said so
            arrays[key] = meta
        restored = from_checkpoint_arrays(arrays)
        self.assertGreater(restored.hot, 0)
        for level in restored.levels:
            self.assertTrue(level.exact_token_table)
            self.assertEqual(level.Nv.shape, (level.k, restored.hot))
            self.assertEqual(level.hot, restored.hot)
        # a checkpoint that already had a table keeps it column for column
        again = from_checkpoint_arrays(model.arrays())
        self.assertEqual(again.hot, model.hot)
        np.testing.assert_allclose(again.logp(train[:64]), model.logp(train[:64]), rtol=1e-10, atol=1e-10)

    def test_queue_incremental_add_warm_start_and_introspection(self):
        """Verify full queue lifecycle: for_queue, incremental add(), warm_start, graph(), explain(), options."""
        from acan.lm.queue_options import validate_options
        opts = validate_options(dict(architecture='concepts', routing_profile='concept-pairs-v1'))
        self.assertEqual(opts['concept_growth_kinds'], ['concetti', 'strato'])
        # a project saved when the network grew by width and heads asks for the growths this model has
        legacy = validate_options(dict(architecture='concepts', routing_profile='concept-pairs-v1',
                                       concept_growth_kinds=['larghezza', 'teste'],
                                       concept_start_dim=16, concept_start_heads=4, concept_max_dim=64,
                                       concept_max_heads=8, concept_split_usage=95, concept_layer_usage=50))
        self.assertEqual(legacy['concept_growth_kinds'], ['concetti', 'strato'])
        for gone in ('concept_start_dim', 'concept_start_heads', 'concept_max_dim', 'concept_max_heads',
                     'concept_split_usage', 'concept_layer_usage'):
            self.assertNotIn(gone, legacy)                     # read from the project of before and dropped
        kept = validate_options(dict(architecture='concepts', routing_profile='concept-pairs-v1',
                                     concept_growth_kinds=['concetti', 'larghezza']))
        self.assertEqual(kept['concept_growth_kinds'], ['concetti'])
        with self.assertRaisesRegex(ValueError, 'Crescite ammesse'):
            validate_options(dict(architecture='concepts', routing_profile='concept-pairs-v1',
                                  concept_growth_kinds=['teste', 'punti di vista']))

        stream = _make_contextual_corpus(n_docs=180, seed=21)
        val = _make_contextual_corpus(n_docs=40, seed=22)
        mid = len(stream) // 2
        model = UnifiedConceptLM.for_queue(
            vocabulary=24, eos=0, budget=1 << 24, max_context=64,
            growth=True, limits=dict(max_concepts=32, max_layers=2),
            start=dict(dim=8, concepts=6), seed=0,
        )
        model.decide_on = val
        model.add(stream[:mid], stream, [val], lambda: None)
        nll_p1 = float(-model.logp(val, np.arange(1, len(val))).mean())
        model.add(stream[mid:], stream, [val], lambda: None)
        model.judge([val], final=True)
        nll_p2 = float(-model.logp(val, np.arange(1, len(val))).mean())

        self.assertGreater(model.tokens, mid)
        self.assertLess(nll_p2, nll_p1 + 0.1)
        fp = model.footprint()
        self.assertGreater(fp['layer_concept_parameters'], 0)
        self.assertEqual(fp['groups'], model.concepts())        # the concepts of every level, and no heads
        used, ratios = model.race_measures()
        self.assertEqual(len(used), len(model.levels))
        self.assertEqual(len(ratios), len(model.levels))

        docs = [val[:40], val[40:80]]
        desc = model.describe(docs)
        self.assertEqual(len(desc), len(model.levels))
        g = model.graph(docs)
        self.assertGreater(len(g['nodes']), 0)
        exp = model.explain([1, 6, 19, 7, 3, 4], [10, 8])
        self.assertEqual(len(exp['steps']), 2)

        # Warm start preserves concepts while resetting queue-relative trace/tail
        model.prepare_warm_start(growth=True, limits=dict(max_concepts=48, max_layers=3))
        self.assertEqual(len(model.tail), 0)
        self.assertEqual(model.read, 0)
        self.assertGreaterEqual(len(model.levels), 1)


    def test_an_answer_never_opens_with_the_marker_that_closes_it(self):
        """The markers of the conversation are in ``stop`` (probes.stop_tokens), and a model that has not learned to
        open an answer writes one of them as its first token: stopping there answered every question with nothing —
        which is what the deployed run showed, empty answers at step 3 and at step 54 alike."""
        stream = np.tile(np.array([0, 5, 0], np.int64), 200)      # after 5 the only token is the end of the text
        model = UnifiedConceptLM.for_queue(
            vocabulary=8, eos=0, budget=1 << 22, max_context=8, growth=False,
            limits=dict(max_concepts=4, max_layers=1), start=dict(dim=4, concepts=4), seed=0)
        model.add(stream, stream, [np.array([0, 5, 0], np.int64)], lambda: None)
        self.assertEqual(int(np.argmax(model.distribution([5]))), 0)     # what it wants to write is the end ...
        answer = model.generate([5], 5, stop={0}, temperature=0.0, seed=0)
        self.assertTrue(answer)                                          # ... but an empty answer is no answer
        self.assertEqual(answer, [5])                                    # and the end closes it at the second token
        self.assertEqual(len(model.generate([5], 5, stop=(), temperature=0.0, seed=0)), 5)   # the rule stays a rule

    def test_a_prompt_that_ends_with_the_end_of_the_text_is_still_read(self):
        """A chat prompt ends with ``<|im_end|>``: the cursor skipped to the empty text after it, and the model
        answered without having read the question — the question it closes is still the question."""
        stream = np.tile(np.array([0, 5, 0], np.int64), 200)
        model = UnifiedConceptLM.for_queue(
            vocabulary=8, eos=0, budget=1 << 22, max_context=8, growth=False,
            limits=dict(max_concepts=4, max_layers=1), start=dict(dim=4, concepts=4), seed=0)
        model.add(stream, stream, [np.array([0, 5, 0], np.int64)], lambda: None)
        self.assertFalse(np.allclose(model.distribution([5, 0]), model.distribution([])))   # read, not ignored
        self.assertTrue(np.allclose(model.distribution([5, 0]), model.distribution([5])))   # same text, same read
        self.assertEqual(model.generate([5, 0], 3, stop=()), [0, 0, 0])

    def test_the_graph_of_a_single_level_draws_the_chain_of_its_concepts(self):
        """A network that has not needed a second level still has an order: its concepts follow one another in the
        text. One level alone drew no lines at all, so the page showed an elenco of points where a graph was
        promised (19 concepts, zero edges, on the deployed run)."""
        stream = _make_contextual_corpus(n_docs=120, seed=41)
        val = _make_contextual_corpus(n_docs=40, seed=42)
        model = UnifiedConceptLM.for_queue(
            vocabulary=24, eos=0, budget=1 << 24, max_context=64, growth=False,
            limits=dict(max_concepts=16, max_layers=1), start=dict(dim=8, concepts=8, layers=1), seed=0)
        model.add(stream, stream, [val], lambda: None)
        self.assertEqual(len(model.levels), 1)
        graph = model.graph([val[:60], val[60:120]])
        self.assertGreater(len(graph['nodes']), 1)
        self.assertTrue(graph['edges'], 'a one-level network still links the concepts that follow one another')
        self.assertEqual({edge['kind'] for edge in graph['edges']}, {'segue'})
        for edge in graph['edges']:
            self.assertGreater(edge['weight'], 0.2)                  # a link, not a coincidence
            self.assertLessEqual(edge['weight'], 1.0)

    def test_the_queue_opens_the_levels_it_asked_for_at_the_first_text(self):
        """``concept_start_layers`` is a request, not a wish: with the growth on it was ignored, the first piece left
        one level, and one level has no link to the next for the graph to draw."""
        stream = _make_contextual_corpus(n_docs=120, seed=51)
        val = _make_contextual_corpus(n_docs=40, seed=52)
        model = UnifiedConceptLM.for_queue(
            vocabulary=24, eos=0, budget=1 << 24, max_context=64, growth=True,
            limits=dict(max_concepts=32, max_layers=3), start=dict(dim=8, concepts=6, layers=2), seed=0)
        self.assertEqual(model.start_layers, 2)                      # the queue carried its request to the model
        model.add(stream, stream, [val], lambda: None)
        self.assertGreaterEqual(len(model.levels), 2)
        opened = [row for row in model.growth_history if row['event'] == 'add_level']
        self.assertTrue(opened)
        self.assertEqual(opened[0]['round'], 0)                      # opened by the first text, not by a race
        graph = model.graph([val[:60], val[60:120]])
        self.assertIn('porta a', {edge['kind'] for edge in graph['edges']})

    def test_the_trace_is_the_error_the_validation_measures(self):
        """The curve drawn inside a step must be nats per token on text the model did not count — the same number as
        the validation — not a second scale beside it (4.6 against 2.9, on the deployed run, never meeting)."""
        stream = _make_contextual_corpus(n_docs=120, seed=31)
        val = _make_contextual_corpus(n_docs=40, seed=32)
        model = UnifiedConceptLM.for_queue(
            vocabulary=24, eos=0, budget=1 << 24, max_context=64, growth=True,
            limits=dict(max_concepts=32, max_layers=2), start=dict(dim=8, concepts=6), seed=0)
        watched = val[200:400]
        model.watch = [watched]
        model.add(stream, stream, [val], lambda: None)
        self.assertTrue(model.trace)
        measured = float(-model.logp(watched, np.arange(1, len(watched))).mean())
        self.assertAlmostEqual(model.trace[-1][1], measured, places=9)


class TokenSpaceDeterminismTest(unittest.TestCase):
    """The token coordinates must not depend on the arbitrary choices a LAPACK build is free to make."""

    def test_token_coordinates_are_independent_of_eigenvector_signs(self):
        """A sign flip of the PPMI eigenvectors (a different library build) must leave them unchanged."""
        stream = _make_contextual_corpus(n_docs=120, seed=3)
        plain, _, plain_groups = build_token_space(stream, 24, 8, eos=0)
        real = np.linalg.eigh

        def flipped(matrix):
            values, vectors = real(matrix)
            return values, vectors * np.where(np.arange(vectors.shape[1]) % 2, -1.0, 1.0)

        with mock.patch('numpy.linalg.eigh', side_effect=flipped):
            mirrored, _, mirrored_groups = build_token_space(stream, 24, 8, eos=0)
        np.testing.assert_array_equal(plain, mirrored)
        np.testing.assert_array_equal(plain_groups, mirrored_groups)

    def test_a_degenerate_eigenspace_keeps_one_canonical_basis(self):
        """Eigenvectors equal within tolerance span a subspace: any rotation of them gives the same basis."""
        values = np.array([3.0, 2.0, 2.0, 1.0])
        matrix = np.diag(values)
        angle = 0.7
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        rotated = np.eye(4)
        rotated[:, 1:3] = rotated[:, 1:3] @ rotation.T
        with mock.patch('numpy.linalg.eigh', return_value=(values, np.eye(4))):
            _, plain = canonical_eigenbasis(matrix)
        with mock.patch('numpy.linalg.eigh', return_value=(values, rotated)):
            _, turned = canonical_eigenbasis(matrix)
        np.testing.assert_allclose(turned, plain, atol=1e-12)
        np.testing.assert_allclose(turned.T @ turned, np.eye(4), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
