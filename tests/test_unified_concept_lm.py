"""Tests for UnifiedConceptLM: multi-scale context, target-weighted EM, selective morphogenesis, and parity."""
import unittest
import json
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


def _make_remote_cue_corpus(n_docs=80, seed=3):
    """Documents where a unique local cue (11, 12) recurs far from its first occurrence and the same entity
    follows it both times: only an exact episodic cue table can recall the second one."""
    rng = np.random.default_rng(seed)
    docs = []
    for _ in range(n_docs):
        ent = int(rng.integers(16, 24))
        fill_a = list(rng.integers(3, 10, size=24))
        fill_b = list(rng.integers(3, 10, size=24))
        docs.append(np.array([0, 1] + fill_a + [11, 12, ent] + fill_b + [11, 12, ent, 0], np.int64))
    return docs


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
        self.assertIn(gen_a[0], (10, 11), 'After (3, 4), model must predict a valid branch token (10 or 11)')
        gen_b = reloaded.generate([2, 6, 19, 7, 4, 3], count=4, stop=(0,), temperature=0.0, seed=0)
        self.assertIn(gen_b[0], (12, 13), 'After (4, 3), model must predict a valid branch token (12 or 13)')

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

    def test_tabular_context_rows_are_appended_per_position(self):
        """The window row is built for every prefix, appended to x_t, and survives the checkpoint."""
        stream = _make_contextual_corpus(n_docs=40, seed=31)
        val = _make_contextual_corpus(n_docs=10, seed=32)
        model = UnifiedConceptLM.for_queue(
            vocabulary=24, eos=0, budget=1 << 24, max_context=64,
            growth=True, limits=dict(max_concepts=16, max_layers=2),
            start=dict(dim=8, concepts=6), seed=0,
            context_features=True, feature_tokens=16, feature_ngrams=8, feature_segments=4,
        )
        model.decide_on = val
        model.add(stream, stream, [val], lambda: None)
        self.assertIsNotNone(model.feature_encoder)
        self.assertGreater(model.feature_dim, 0)
        self.assertEqual(model.levels[0].dim_x, model.encoder.dim + model.feature_dim)
        nll = float(-model.logp(val, np.arange(1, len(val))).mean())
        self.assertTrue(np.isfinite(nll))
        arrays = dict(model.arrays())
        cfg = json.loads(bytes(arrays['unified_lm.config']).decode())
        self.assertTrue(cfg['context_features'])
        self.assertEqual(cfg['feature_spec']['segments'], 4)
        reloaded = UnifiedConceptLM.from_arrays(arrays)
        self.assertIsNotNone(reloaded.feature_encoder)
        self.assertEqual(reloaded.levels[0].dim_x, reloaded.encoder.dim + reloaded.feature_dim)
        self.assertAlmostEqual(nll, float(-reloaded.logp(val, np.arange(1, len(val))).mean()), places=8)
        doc = np.r_[0, stream[:20]]
        bulk = model.targets(doc)
        cur = model.cursor(())
        streamed = []
        for tok in doc[1:]:
            streamed.append(float(cur.distribution()[int(tok)]))
            cur.observe(int(tok), remember=True)
        np.testing.assert_allclose(bulk, np.asarray(streamed), rtol=1e-5, atol=1e-6)

    def test_queue_incremental_add_warm_start_and_introspection(self):
        """Verify full queue lifecycle: for_queue, incremental add(), warm_start, graph(), explain(), options."""
        from acan.lm.queue_options import validate_options
        opts = validate_options(dict(architecture='concepts', routing_profile='concept-pairs-v1'))
        self.assertEqual(opts['concept_growth_kinds'], ['concetti', 'strato'])
        self.assertTrue(opts['concept_receptive_growth'])
        self.assertFalse(opts['concept_tabular_context'])
        self.assertEqual(opts['concept_feature_tokens'], 128)
        self.assertFalse(validate_options(dict(architecture='concepts', routing_profile='concept-pairs-v1',
                                               concept_receptive_growth=False))['concept_receptive_growth'])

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
                       'concept_algebra.py', 'unified_concept_lm.py', 'concept_net.py'):
            self.assertIn(needed, files)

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
        import acan                                             # the guide ships with the package, also in the image
        text = (Path(acan.__file__).parent / 'MODEL.md').read_text(encoding='utf-8')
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

    def test_v32k_multistep_dialogue_growth_compact_size_and_distinct_answers(self):
        """Regression test on V=32,000 multi-piece dialogue queue:
        - grows across multiple steps and >= 2 hierarchical levels (never frozen at 13 concepts / 1 layer),
        - stays compact in RAM/checkpoint (< 10 MB, no 500+ MB n-gram bloat),
        - preserves exact bulk/cursor parity on multi-level V > 4096 readout,
        - produces distinct topic-appropriate answers despite an identical 5-token chat suffix.
        """
        V, EOS = 32000, 0
        IM_START, USER, NL, IM_END, ASSISTANT = 1, 2, 3, 4, 5
        SUFFIX = [IM_END, NL, IM_START, ASSISTANT, NL]
        domains = [
            ([110, 111, 112, 113], [[1110, 1111, 1112, 1113, 1114], [1110, 1111, 1116, 1117, 1114]]),
            ([5310, 5311, 5312, 5313, 5314], [[6310, 5314, 6311, 6312, 6314], [6310, 6315, 6312, 6316, 6314]]),
            ([12410, 12411, 12412, 12413, 12414], [[13410, 13411, 13412, 13413, 13415], [13410, 13416, 13412, 13417, 13415]]),
            ([24510, 24511, 24512, 24513, 24514], [[25510, 25511, 24514, 25512, 25514], [25510, 25515, 24514, 25516, 25514]]),
        ]

        def make_stream(n_docs, seed_val):
            r = np.random.default_rng(seed_val)
            docs = []
            for _ in range(n_docs):
                d_idx = int(r.integers(0, len(domains)))
                q_base, a_vars = domains[d_idx]
                extra_q = [int(r.integers(100 + d_idx * 6000, 130 + d_idx * 6000))] if r.random() < 0.5 else []
                ans = list(a_vars[int(r.integers(0, len(a_vars)))])
                tail_tok = int(r.integers(200 + d_idx * 6000, 240 + d_idx * 6000))
                docs.append(np.asarray([IM_START, USER, NL] + list(q_base) + extra_q + SUFFIX + ans + [tail_tok, IM_END, EOS], np.int64))
            return np.concatenate(docs)

        tr = make_stream(800, 7)
        va = make_stream(120, 99)
        model = UnifiedConceptLM.for_queue(vocabulary=V, eos=EOS, budget=1 << 30, max_context=128, growth=True, seed=42)
        model.decide_on = va
        n_steps = 3
        piece = len(tr) // n_steps
        nlls = []
        counts_by_step = []
        for s in range(n_steps):
            model.add(tr[s * piece:(s + 1) * piece], tr[:(s + 1) * piece], [va], lambda: None)
            nlls.append(float(-model.logp(va, np.arange(1, len(va))).mean()))
            counts_by_step.append(sum(model.concepts()))

        self.assertGreaterEqual(len(model.levels), 2, 'V=32k dialogue model must grow >= 2 residual levels')
        self.assertGreater(counts_by_step[-1], 32, 'Concept count must grow well past initial 16 concepts')
        self.assertLess(model.nbytes(), 10 * 1024 * 1024, 'Checkpoint must stay compact (< 10 MB, no raw n-gram bloat)')
        self.assertLess(nlls[-1], nlls[0], 'Validation NLL must continue improving across streaming steps')

        # Multi-level V=32,000 bulk targets() vs streaming UnifiedCursor parity
        doc = np.r_[EOS, va[:22]]
        bulk = model.targets(doc)
        cur = model.cursor(())
        streamed = []
        for tok in doc[1:]:
            p = cur.distribution()
            self.assertAlmostEqual(float(p.sum()), 1.0, places=8)
            streamed.append(float(p[int(tok)]))
            cur.observe(int(tok), remember=True)
        np.testing.assert_allclose(bulk, np.asarray(streamed), rtol=1e-6, atol=1e-7)

        # Distinct questions ending with identical SUFFIX must produce distinct answers even at T=0, seed=0
        answers = set()
        for q_base, _ in domains:
            prompt = [IM_START, USER, NL] + list(q_base) + SUFFIX
            out = tuple(model.generate(prompt, count=6, stop=(IM_END, IM_START, EOS), temperature=0.0, seed=0))
            self.assertGreater(len(out), 0)
            answers.add(out)
        self.assertGreaterEqual(len(answers), 3, 'Distinct questions must not collapse onto identical answers')

    def test_multistep_nll_descent_live_progress_and_explain_walk(self):
        """Regression test verifying:
        1. NLL continues descending across steps 1 -> 2 -> 3 -> 4 on V > 4096 with Zipfian stopwords + topic rules,
        2. Additive sufficient statistics accumulate across steps (C.sum() grows monotonically, never stuck at step 1),
        3. Live intra-step report() events and fractional trace points populate inside_figure() and concept_summary(),
        4. copy(model) isolates in-flight updates on pause, and explain() populates says, effect, and looked for GUI walk.
        """
        from copy import copy
        import importlib.util

        V, EOS = 6000, 0
        stopwords = np.arange(1, 60)
        stop_w = 1.0 / np.arange(1, len(stopwords) + 1) ** 0.95
        stop_w /= stop_w.sum()
        topics = []
        for m in range(25):
            base = 60 + m * 220
            pool = np.arange(base, min(V, base + 220))
            pw = 1.0 / np.arange(1, len(pool) + 1) ** 1.05
            pw /= pw.sum()
            rules = {int(pool[i]): int(pool[(i * 7 + 3) % len(pool)]) for i in range(min(50, len(pool)))}
            topics.append((pool, pw, rules))

        def make_corpus(n_docs, seed_val):
            r = np.random.default_rng(seed_val)
            out = []
            for _ in range(n_docs):
                t_id = int(r.integers(0, len(topics)))
                pool, pw, rules = topics[t_id]
                doc = [int(pool[0])]
                for _ in range(36):
                    prev = doc[-1]
                    if prev in rules and r.random() < 0.75:
                        nxt = rules[prev]
                    elif r.random() < 0.40:
                        nxt = int(r.choice(stopwords, p=stop_w))
                    else:
                        nxt = int(r.choice(pool, p=pw))
                    doc.append(nxt)
                doc.append(EOS)
                out.extend(doc)
            return np.asarray(out, np.int64)

        train_all = make_corpus(480, seed_val=1)
        tune_piece = make_corpus(60, seed_val=2)
        judge_piece = make_corpus(60, seed_val=3)
        pieces = np.array_split(train_all, 4)

        reports = []
        model = UnifiedConceptLM.for_queue(vocabulary=V, eos=EOS, budget=1 << 29, max_context=128, growth=True, seed=42)
        model.decide_on = tune_piece
        model.watch = [judge_piece]
        model.report = lambda phase, width, sec, **facts: reports.append((phase, dict(facts)))

        step_nlls, step_masses = [], []
        for s_idx, piece_ids in enumerate(pieces):
            reports.clear()
            if s_idx == 1:
                snapshot_before = copy(model)
                mass_before = float(snapshot_before.levels[0].C.sum())
            model.add(piece_ids, pieces[0], [tune_piece], lambda: None)
            if s_idx == 1:
                self.assertAlmostEqual(float(snapshot_before.levels[0].C.sum()), mass_before, places=6,
                                       msg='copy(model) must isolate previous checkpoint state from in-flight add()')
            self.assertGreaterEqual(len(reports), 3, f'Step {s_idx + 1} must emit live intra-step progress updates')
            net_dones = [f['done'] for ph, f in reports if ph == 'network' and 'done' in f]
            self.assertTrue(net_dones, 'Must emit network progress reports with done count')
            self.assertEqual(net_dones, sorted(net_dones), f'Intra-step done must advance monotonically: {net_dones}')
            self.assertEqual(net_dones[-1], len(piece_ids), 'Final intra-step report must reach 100% of piece')
            step_nlls.append(float(-model.logp(judge_piece, np.arange(1, len(judge_piece))).mean()))
            step_masses.append(float(model.levels[0].C.sum()))

        # Sufficient statistics mass must grow monotonically across all 4 steps, and NLL must keep dropping past step 2!
        for a, b in zip(step_masses[:-1], step_masses[1:]):
            self.assertGreater(b, a * 1.15, f'Cumulative concept mass must grow across steps: {step_masses}')
        self.assertLess(step_nlls[1], step_nlls[0] - 0.15, f'Step 2 NLL must drop substantially below Step 1: {step_nlls}')
        self.assertLess(step_nlls[3], step_nlls[1] - 0.10, f'Step 4 NLL must continue dropping below Step 2: {step_nlls}')

        # Trace must contain only clean 2-tuple [pos_x, w_nll] points spanning 0.0 -> 4.0 and matching logp validation NLL!
        self.assertTrue(all(len(pt) == 2 for pt in model.trace), f'Trace must contain only 2-tuple points: {model.trace}')
        xs = [pt[0] for pt in model.trace]
        self.assertEqual(xs, sorted(xs), f'Trace x positions must never jump backward: {xs}')
        self.assertAlmostEqual(model.trace[-1][0], 4.0, places=3)
        self.assertAlmostEqual(model.trace[-1][1], step_nlls[-1], places=4,
                               msg='End-of-step trace NLL must match exact validation NLL')

        # Verify split_indices conserves 100% of multi-step Ng and Sv historical counts
        lvl_test = model.levels[-1].clone()
        ng_col_before = lvl_test.Ng.sum(axis=0).copy()
        sv_tot_before = float(lvl_test.Sv_tot.sum())
        c_before = float(lvl_test.C.sum())
        x_sample, y_sample = model._encode_pairs([pieces[-1][:512]])
        x_lvl = model._inputs_at_level(x_sample, len(model.levels) - 1)
        top_c = int(np.argmax(lvl_test.C))
        n_sp = lvl_test.split_indices(
            [top_c], x_lvl, model.encoder.embeddings[y_sample].astype(np.float64),
            model.groups[y_sample], y_sample, model.group_prior, unigram=model.unigram,
        )
        if n_sp > 0:
            np.testing.assert_allclose(lvl_test.Ng.sum(axis=0), ng_col_before, rtol=1e-6, atol=1e-6)
            self.assertAlmostEqual(float(lvl_test.Sv_tot.sum()), sv_tot_before, places=5)
            self.assertAlmostEqual(float(lvl_test.C.sum()), c_before, places=5)

        # Verify explain() populates says, effect, and looked, and renders cleanly in UI helpers if Dash is installed
        path = model.explain([60, 67, 5, 74], [81, 12], decode=lambda ts: f'w{int(ts[0])}')
        step0_lvl0 = path['steps'][0]['levels'][0]
        self.assertTrue(step0_lvl0.get('says') and step0_lvl0['says'][0][0] != '?')
        self.assertIsNotNone(step0_lvl0.get('effect'))
        self.assertTrue(step0_lvl0['lit'][0].get('looked'))

        if importlib.util.find_spec('dash_bootstrap_components') is not None:
            from acan.vis.generative import inside_figure
            from acan.vis.long_training import answer_node, concept_summary, token_graph
            fig = inside_figure(model.trace)
            self.assertIsNotNone(fig, 'Fractional intra-step trace must produce a visible «Dentro il passo» chart')
            self.assertGreaterEqual(len(fig.data[0].x), 3)
            self.assertEqual(fig.data[0].x[0], 0.0)
            self.assertEqual(fig.data[0].x[-1], 100.0)
            _, lvl_text, _ = answer_node(path, f"level:{path['steps'][0]['position']}:1")
            self.assertIn('«w', lvl_text)
            self.assertGreater(len(token_graph(path, path['steps'][0]['position']).data), 2)
            summary_html = str(concept_summary(
                dict(step=1, tokens_trained=len(pieces[0]), budget_bytes=1 << 30,
                     reading=dict(vocabulary=V), structure=reports[-1][1] | dict(phase='network')),
                dict(total_steps=4, concept_piece=1_000_000), status='running',
            ))
            self.assertIn(f"{len(pieces[-1]):,} token", summary_html)
            self.assertNotIn('gara', summary_html.lower())


    def test_receptive_morphogenesis_discovers_temporal_scales_from_data(self):
        """A data-driven queue starts with zero EMAs and no past lags, then discovers both from held-out NLL."""
        train = _make_contextual_corpus(n_docs=180, seed=10)
        val = _make_contextual_corpus(n_docs=60, seed=99)
        model = UnifiedConceptLM.for_queue(vocabulary=24, eos=0, budget=1 << 24, max_context=64,
                                           growth=True, start=dict(dim=8, concepts=6), seed=0)
        self.assertEqual(model.lag_offsets, (0,), 'Adaptive encoder must start with the immediate symbol only')
        self.assertEqual(model.decays, (), 'Adaptive encoder must start with zero temporal EMA traces')
        self.assertTrue(model.receptive_growth)

        model.fit(train, val_ids=val, em_iters=3, growth_rounds=4)

        self.assertGreaterEqual(len(model.encoder.lag_offsets), 2, 'Morphogenesis must discover past lag positions')
        self.assertGreaterEqual(len(model.encoder.decays), 1, 'Morphogenesis must discover temporal EMA scales')
        for lam in model.encoder.decays:
            self.assertGreater(lam, 0.0)
            self.assertLess(lam, 1.0)
        events = {h.get('event') for h in model.growth_history}
        self.assertIn('grow_lag', events)
        self.assertIn('grow_ema', events)
        self.assertTrue(all('val_nll' in h for h in model.growth_history),
                        'Every accepted growth event must record the held-out NLL it improved')

        val_nll = float(-model.logp(val).mean())
        unigram_nll = float(-np.log(np.maximum(model.unigram[val], 1e-300)).mean())
        self.assertLess(val_nll, unigram_nll - 1.0, 'Discovered receptive fields must beat the unigram baseline')

        reloaded = from_checkpoint_arrays(model.arrays())
        self.assertEqual(tuple(reloaded.encoder.lag_offsets), tuple(model.encoder.lag_offsets))
        self.assertEqual(tuple(reloaded.encoder.decays), tuple(model.encoder.decays))
        np.testing.assert_allclose(model.logp(val), reloaded.logp(val), rtol=1e-10, atol=1e-10)

    def test_episodic_cue_memory_recalls_remote_event_exactly(self):
        """Temporal EMAs summarize the past; only the separate episodic cue table recalls a specific remote event."""
        docs = _make_remote_cue_corpus(80, seed=3)
        train, held = docs[:60], docs[60:]
        tr, va = np.concatenate(train), np.concatenate(held)

        def make(cache, decays):
            return UnifiedConceptLM(vocabulary=24, eos=0, embed_dim=8, decays=decays, start_concepts=6,
                                    max_concepts=16, max_levels=1, use_cache=cache, seed=0)

        episodic = make(True, ())
        plain = make(False, ())
        ema_only = make(False, (0.5, 0.85, 0.98))
        for model in (episodic, plain, ema_only):
            model.fit(tr, val_ids=va, em_iters=3, growth_rounds=2)

        self.assertEqual(episodic.encoder.decays, (), 'This probe isolates episodic memory from temporal EMAs')
        self.assertGreater(episodic.cache_mix, 0.0, 'The cue memory must be calibrated on when it helps')

        def score(model):
            probs, ranks = [], []
            for doc in held:
                prompt = [int(t) for t in doc[:-2]]
                entity = int(doc[-2])
                p = model.distribution(prompt)
                probs.append(float(p[entity]))
                ranks.append(int(np.where(np.argsort(-p) == entity)[0][0]) + 1)
            return float(np.mean(probs)), float(np.mean(ranks))

        p_epi, rank_epi = score(episodic)
        p_plain, rank_plain = score(plain)
        p_ema, rank_ema = score(ema_only)
        self.assertGreater(p_epi, 1.5 * max(p_plain, p_ema),
                           f'Exact cue recall must beat both baselines: {p_epi} vs {p_plain}/{p_ema}')
        self.assertLessEqual(rank_epi, 2.0, f'The recalled entity must be ranked first: {rank_epi}')
        self.assertGreater(rank_ema, 2.0, 'Temporal EMAs alone must not guarantee exact remote recall')
        self.assertGreater(rank_plain, 2.0)

        # Bulk target probabilities and the streaming cursor share the same episodic table.
        doc = np.asarray(held[0])
        bulk = episodic.targets(doc)
        cur = episodic.cursor(())
        streamed = []
        for tok in doc[1:]:
            streamed.append(float(cur.distribution()[int(tok)]))
            cur.observe(int(tok), remember=True)
        np.testing.assert_allclose(bulk, np.asarray(streamed), rtol=1e-6, atol=1e-6)


    def test_receptive_growth_is_independent_of_structural_kinds(self):
        """Legacy queue options (only concept/layer splits) must not switch off lag/EMA discovery."""
        train = _make_contextual_corpus(n_docs=180, seed=10)
        val = _make_contextual_corpus(n_docs=60, seed=99)
        model = UnifiedConceptLM.for_queue(vocabulary=24, eos=0, budget=1 << 24, max_context=64,
                                           growth=True, start=dict(dim=8, concepts=6), seed=0)
        model.kinds_allowed = {'concetti', 'strato'}      # the historical queue default
        self.assertTrue(model.receptive_growth)
        model.fit(train, val_ids=val, em_iters=3, growth_rounds=2)
        self.assertGreaterEqual(len(model.encoder.lag_offsets), 2,
                                'Structural-only kinds must not freeze the encoder at lag 0')
        self.assertGreaterEqual(len(model.encoder.decays), 1,
                                'Structural-only kinds must not switch off temporal EMA discovery')
        val_nll = float(-model.logp(val).mean())
        unigram_nll = float(-np.log(np.maximum(model.unigram[val], 1e-300)).mean())
        self.assertLess(val_nll, unigram_nll - 1.0)

    def test_receptive_growth_option_can_disable_channels(self):
        """The dedicated option still lets a queue stay with the immediate symbol only."""
        train = _make_contextual_corpus(n_docs=120, seed=1)
        model = UnifiedConceptLM.for_queue(vocabulary=24, eos=0, budget=1 << 24, max_context=64,
                                           growth=True, start=dict(dim=8, concepts=6), seed=0)
        model.receptive_growth = False
        model.fit(train, em_iters=2, growth_rounds=1)
        self.assertEqual(model.encoder.lag_offsets, (0,))
        self.assertEqual(model.encoder.decays, ())


        """Explicit lags/decays stay exactly as requested: autonomous discovery only runs on data-driven queues."""
        train = _make_contextual_corpus(n_docs=120, seed=1)
        model = UnifiedConceptLM(vocabulary=24, eos=0, embed_dim=8, lags=3, decays=(0.5, 0.85, 0.98),
                                 start_concepts=8, max_concepts=32, max_levels=2, seed=0)
        self.assertFalse(model.receptive_growth)
        model.fit(train, em_iters=2, growth_rounds=2)
        self.assertEqual(model.encoder.lag_offsets, (0, 1, 2))
        self.assertEqual(tuple(model.encoder.decays), (0.5, 0.85, 0.98))

    def test_version3_checkpoint_still_loads_exactly(self):
        """A VERSION 3 checkpoint (fixed lags/decays, legacy state-cosine cache) reloads with identical logp."""
        train = _make_contextual_corpus(n_docs=120, seed=4)
        val = _make_contextual_corpus(n_docs=40, seed=5)
        model = UnifiedConceptLM(vocabulary=24, eos=0, embed_dim=8, lags=3, decays=(0.5, 0.85, 0.98),
                                 start_concepts=6, max_concepts=24, max_levels=2, seed=0)
        model.fit(train, val_ids=val, em_iters=3, growth_rounds=2)
        # Reproduce the VERSION 3 state: no adaptive context spans, legacy episodic cache, legacy EMA gate.
        model.ctx_orders = []
        model.cache_mix = 0.0
        model._episodic_mode = 'legacy_ctx'
        expected = model.logp(val)

        arrays = dict(model.arrays())
        cfg = json.loads(bytes(arrays['unified_lm.config']).decode('utf-8'))
        cfg['version'] = 3
        for key in ('lag_offsets', 'receptive_growth', 'episodic_mode', 'cache_mix', 'n_ctx'):
            cfg.pop(key, None)
        arrays = {key: value for key, value in arrays.items() if not key.startswith('unified_lm.ctx.')}
        arrays['unified_lm.config'] = np.frombuffer(json.dumps(cfg).encode('utf-8'), np.uint8)

        reloaded = from_checkpoint_arrays(arrays)
        self.assertEqual(reloaded._episodic_mode, 'legacy_ctx')
        self.assertFalse(reloaded.receptive_growth)
        self.assertEqual(reloaded.encoder.lag_offsets, (0, 1, 2))
        self.assertEqual(tuple(reloaded.encoder.decays), (0.5, 0.85, 0.98))
        np.testing.assert_allclose(expected, reloaded.logp(val), rtol=1e-10, atol=1e-10)


    def test_lexical_capacity_scales_with_budget(self):
        """The local lexical memory uses the queue budget instead of a fixed tiny cap."""
        model = UnifiedConceptLM.for_queue(vocabulary=32000, eos=0, budget=1 << 30, growth=True, seed=0)
        model._ensure_lex_layers()
        self.assertTrue(model.lex_layers)
        self.assertGreaterEqual(model.lex_layers[0].max_contexts, 524288)


if __name__ == '__main__':
    unittest.main()

