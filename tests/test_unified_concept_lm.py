"""Tests for UnifiedConceptLM: multi-scale context, target-weighted EM, selective morphogenesis, and parity."""
import unittest
import numpy as np

from acan.lm.concept_lm import from_checkpoint_arrays
from acan.lm.unified_concept_lm import UnifiedConceptLM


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

        # Deterministic greedy generation respects both local order and long-range topic
        gen_a = reloaded.generate([1, 6, 19, 7, 3, 4], count=8, stop=(0,), temperature=0.0, seed=0)
        self.assertGreater(len(gen_a), 0)
        self.assertEqual(gen_a[0], 10, 'In Topic A, (3, 4) should predict 10')
        gen_b = reloaded.generate([2, 6, 19, 7, 4, 3], count=4, stop=(0,), temperature=0.0, seed=0)
        self.assertEqual(gen_b[0], 13, 'In Topic B, (4, 3) should predict 13')

        # Verify concepts carry the prediction: collapsing all concepts to unigram hurts NLL massively
        full_nll = float(-reloaded.logp(val).mean())
        unigram_nll = float(-np.log(np.maximum(reloaded.unigram[val], 1e-300)).mean())
        self.assertLess(full_nll, unigram_nll - 1.2)

    def test_large_vocab_grouped_path_parity(self):
        """Verify the factorized large-vocabulary path (V > 4096) has exact bulk/cursor parity."""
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
        self.assertFalse(model.levels[0].exact_token_table)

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

    def test_queue_incremental_add_warm_start_and_introspection(self):
        """Verify full queue lifecycle: for_queue, incremental add(), warm_start, graph(), explain(), options."""
        from acan.lm.queue_options import validate_options
        opts = validate_options(dict(architecture='concepts', routing_profile='concept-pairs-v1'))
        self.assertEqual(opts['concept_growth_kinds'], ['concetti', 'strato'])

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

    def test_standalone_export_and_huggingface_hub_package(self):
        """Verify hub_code_files() is self-contained and loads UnifiedConceptLM outside acan."""
        import importlib.util, sys, tempfile
        from pathlib import Path
        from acan.lm.exporting import hub_code_files

        stream = _make_contextual_corpus(n_docs=100, seed=5)
        model = UnifiedConceptLM(vocabulary=24, eos=0, embed_dim=8, lags=3, decays=(0.5, 0.85, 0.98),
                                 start_concepts=4, max_concepts=0, max_levels=0, seed=0)
        model.fit(stream, em_iters=3, growth_rounds=6)
        arrays = model.arrays()

        files = hub_code_files()
        for needed in ('configuration_concept_lm.py', 'modeling_concept_lm.py',
                       'unified_concept_lm.py', 'concept_net.py'):
            self.assertIn(needed, files)
        # The algebra travels inside the unified module, and nothing in the folder names this package.
        self.assertNotIn('concept_algebra.py', files)
        self.assertNotIn(b'acan', files['unified_concept_lm.py'].lower())
        self.assertNotIn(b'acan', files['concept_net.py'].lower())

        # Dynamically import the exported Hub package from an isolated temp package (no acan.* imports!)
        with tempfile.TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp) / 'hf_exported_pkg'
            pkg_dir.mkdir()
            (pkg_dir / '__init__.py').write_text('')
            for fname, content in files.items():
                (pkg_dir / fname).write_bytes(content)
            # Verify modeling_concept_lm.py compiles and references UnifiedConceptLM
            mod_src = (pkg_dir / 'modeling_concept_lm.py').read_text()
            self.assertIn('UnifiedConceptLM', mod_src)
            compile(mod_src, str(pkg_dir / 'modeling_concept_lm.py'), 'exec')
            sys.path.insert(0, tmp)
            try:
                import importlib
                mod = importlib.import_module('hf_exported_pkg.unified_concept_lm')
                reloaded = mod.UnifiedConceptLM.from_arrays(arrays)
                np.testing.assert_allclose(
                    model.distribution([1, 6, 19, 7, 3, 4]),
                    reloaded.distribution([1, 6, 19, 7, 3, 4]),
                    rtol=1e-10, atol=1e-10,
                )
            finally:
                sys.path.remove(tmp)
                for k in [m for m in list(sys.modules) if m.startswith('hf_exported_pkg')]:
                    del sys.modules[k]

    def test_openai_api_write_and_chat_completions(self):
        """Verify openai_api.write(), chat_text(), and options() work end-to-end with UnifiedConceptLM."""
        import sys, types
        injected_flask = False
        if 'flask' not in sys.modules:
            try:
                import flask  # noqa: F401
            except ImportError:
                stub = types.ModuleType('flask')
                stub.Response = stub.jsonify = stub.request = stub.stream_with_context = object()
                sys.modules['flask'] = stub
                injected_flask = True
        try:
            from acan.lm import openai_api
        finally:
            if injected_flask:
                sys.modules.pop('flask', None)

        stream = _make_contextual_corpus(n_docs=140, seed=10)
        model = UnifiedConceptLM(vocabulary=24, eos=0, embed_dim=8, lags=3, decays=(0.5, 0.85, 0.98),
                                 start_concepts=4, max_concepts=0, max_levels=0, seed=0)
        model.fit(stream, em_iters=4, growth_rounds=8)

        class _MockTokenizer:
            eos_token_id = 0
            unk_token_id = -1
            def __call__(self, text):
                return {'input_ids': [1, 6, 19, 7, 3, 4]}
            def convert_tokens_to_ids(self, tok):
                return None
            def decode(self, ids, skip_special_tokens=True):
                return ' '.join(f't{int(i)}' for i in ids)

        prompt = openai_api.chat_text([{'role': 'user', 'content': 'ciao'}])
        self.assertIn('<|im_start|>assistant', prompt)
        settings = openai_api.options({'max_tokens': 6, 'temperature': 0.0, 'seed': 0, 'stream': True})
        chunks, finish = [], None
        for piece, end in openai_api.write(model, _MockTokenizer(), prompt, settings):
            if end is not None:
                finish = end
            elif piece:
                chunks.append(piece)
        self.assertIsNotNone(finish)
        reason, prompt_n, gen_n = finish
        self.assertEqual(prompt_n, 6)
        self.assertGreater(gen_n, 0)
        full_out = ''.join(chunks)
        self.assertIn('t10', full_out)

    def test_data_driven_multilevel_graph_without_min_max(self):
        """With max_concepts=0 and max_levels=0, real Italian prose grows a multi-level non-flat DAG."""
        import re
        from pathlib import Path
        import acan
        root = Path(__file__).resolve().parents[1]
        doc = root/'acan'/'MODEL.md'
        if not doc.exists():                                      # installed package (the Docker image): the document travels with it
            doc = Path(acan.__file__).resolve().parent/'MODEL.md'
        text = doc.read_text(encoding='utf-8')
        toks = re.findall(r"[A-Za-zÀ-ÿ0-9_]+|[^\sA-Za-zÀ-ÿ0-9_]", text.lower())
        vals, counts = np.unique(toks, return_counts=True)
        order = np.argsort(-counts, kind='stable')[:254]
        vocab = {str(vals[i]): idx + 1 for idx, i in enumerate(order)}
        seq = []
        for t in toks:
            if t == '\n': continue
            seq.append(vocab.get(t, 255))
            if t == '.': seq.append(0)
        ids = np.asarray(seq, dtype=np.int64)
        cut = int(len(ids) * 0.85)
        tr, va = ids[:cut], ids[cut:]

        model = UnifiedConceptLM.for_queue(
            vocabulary=256, eos=0, budget=64 << 20, max_context=256, growth=True, seed=0
        )
        self.assertEqual(model.max_concepts, 0)
        self.assertEqual(model.max_levels, 0)
        model.fit(tr, val_ids=va, em_iters=3, growth_rounds=12, split_batch=0)

        self.assertGreaterEqual(len(model.levels), 2, 'Data must induce >= 2 hierarchical levels')
        self.assertGreaterEqual(sum(model.concepts()), 12, 'Data must induce rich concept set')
        g = model.graph([va[:200], va[200:400]])
        layers = {n['layer'] for n in g['nodes']}
        inter = [e for e in g['edges'] if e['kind'] == 'porta a']
        intra = [e for e in g['edges'] if e['kind'] == 'legge']
        self.assertGreaterEqual(len(layers), 2, 'GUI concept graph must be multi-level, not flat')
        self.assertGreater(len(inter), 0, 'Multi-level graph must have parent->child edges')
        self.assertGreater(len(intra), 0, 'Multi-level graph must have intra-level peer edges')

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


if __name__ == '__main__':
    unittest.main()
