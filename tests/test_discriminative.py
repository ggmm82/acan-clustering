"""Regression tests for ACAN 15.0 unified Hybrid Concept-State + Concept-FiLM discriminative operator."""
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from acan import ConceptModel
from acan.core import discriminative
from acan.lm.tabular_lm import (
    CONCEPT_MEMORY_FORMAT,
    DISCRIMINATIVE_FORMAT,
    STATE_CONCEPT_FORMAT,
    TabularNextTokenModel,
)


class DiscriminativeOperatorTests(unittest.TestCase):
    def test_symbolic_trace_bulk_matches_streaming_cursor(self):
        rng = np.random.default_rng(7)
        V, d = 64, 16
        E = rng.standard_normal((V, d)).astype(np.float32) * 0.3
        salience = rng.uniform(0.2, 1.5, size=V).astype(np.float32)
        salience[0] = 0.0
        horizons = (12, 64)
        sal_horizons = (4, 16)
        sal_tau = 0.70
        docs = [rng.integers(1, V, size=25, dtype=np.int64), rng.integers(1, V, size=18, dtype=np.int64)]

        lags_list, starts_list, bulk_traces = [], [], [[] for _ in range(len(horizons) + len(sal_horizons))]
        offset = 0
        for doc in docs:
            lags, traces, _ = discriminative.extract_symbolic_block(
                doc, E, salience, k_lags=5, horizons=horizons, eos=0,
                sal_horizons=sal_horizons, sal_tau=sal_tau,
            )
            lags_list.append(lags)
            starts_list.append(offset)
            offset += len(lags)
            for hi in range(len(bulk_traces)):
                bulk_traces[hi].append(traces[hi])

        # Verify recompute_traces_from_lags and recompute_salient_traces_from_lags match extract_symbolic_block
        all_lags = np.vstack(lags_list)
        doc_starts = np.zeros(len(all_lags), dtype=bool)
        doc_starts[starts_list] = True
        recomp = (
            discriminative.recompute_traces_from_lags(E, all_lags[:, 0], salience, doc_starts, horizons)
            + discriminative.recompute_salient_traces_from_lags(
                E, all_lags[:, 0], salience, doc_starts, sal_horizons, sal_tau=sal_tau, eos=0,
            )
        )
        for hi in range(len(bulk_traces)):
            expected = np.vstack(bulk_traces[hi])
            np.testing.assert_allclose(recomp[hi], expected, rtol=1e-5, atol=1e-6)

        # Verify O(d) streaming cursor state matches bulk traces at every single position (including eos=0 reset)
        doc_with_eos = np.concatenate([docs[0], np.array([0], dtype=np.int64), docs[1]])
        exp_lags, exp_tr, _ = discriminative.extract_symbolic_block(
            doc_with_eos, E, salience, k_lags=5, horizons=horizons, eos=0,
            sal_horizons=sal_horizons, sal_tau=sal_tau,
        )
        state = discriminative.initial_trace_state(
            d, horizons=horizons, k_lags=5, sal_horizons=sal_horizons, sal_tau=sal_tau,
        )
        for pos in range(len(doc_with_eos)):
            cur_lags, cur_tr, state = discriminative.step_symbolic_state(
                state, int(doc_with_eos[pos]), E, salience, eos=0
            )
            np.testing.assert_array_equal(cur_lags, exp_lags[pos])
            for hi in range(len(bulk_traces)):
                np.testing.assert_allclose(cur_tr[hi], exp_tr[hi][pos], rtol=1e-5, atol=1e-6)

        # Verify salient-only frozen trace does NOT decay across low-salience filler tokens
        sal_test = np.full(V, 0.1, dtype=np.float32)
        sal_test[1] = 1.0
        sal_test[0] = 0.0
        seq_f = np.r_[1, np.full(500, 2, dtype=np.int64)]
        _, tr_f, _ = discriminative.extract_symbolic_block(
            seq_f, E, sal_test, k_lags=5, horizons=horizons, eos=0,
            sal_horizons=sal_horizons, sal_tau=0.5,
        )
        np.testing.assert_allclose(tr_f[2][-1], tr_f[2][1], rtol=1e-5, atol=1e-6)

    def test_unbiased_sampled_softmax_and_concept_film_learning(self):
        rng = np.random.default_rng(13)
        V, d, k_lags, k_c = 600, 32, 3, 4
        # Deterministic 3rd-order modular rule modulated by concept regime
        n_rows = 4096
        lags = rng.integers(0, 60, size=(n_rows, k_lags), dtype=np.int32)
        regime = rng.integers(0, k_c, size=n_rows, dtype=np.int32)
        q = np.zeros((n_rows, k_c), dtype=np.float32)
        q[np.arange(n_rows), regime] = 1.0
        y = ((lags[:, 0] * 3 + lags[:, 1] * 5 + lags[:, 2] * 7 + regime * 11) % 60).astype(np.int32)

        model = discriminative.ConceptExponentialFamily(
            V, d, k_lags=k_lags, horizons=(), d_num=0, k_concepts=k_c,
            h_dim=96, lr=6e-3, k_neg=128, seed=13,
        )
        self.assertTrue(model.use_sampled)
        g_before = model.G.copy()
        bc_before = model.B_concept.copy()

        def eval_nll():
            rd = model.export_reading(s_prior=1.0, s_graph=0.0, s_disc=1.0)
            th = discriminative.compute_theta(rd, lags=lags[:256], q_concept=q[:256])
            lg = th @ rd['E'].T + rd['b'][None, :]
            mx = lg.max(axis=1, keepdims=True)
            lse = mx[:, 0] + np.log(np.exp(lg - mx).sum(axis=1))
            return float(-(lg[np.arange(256), y[:256]] - lse).mean())

        nll0 = eval_nll()
        model.step_chunk(y, lags=lags, q_concept=q, batch_size=256, epochs=6)
        nll1 = eval_nll()

        self.assertLess(nll1, nll0 - 1.5)
        self.assertGreater(float(np.abs(model.G - g_before).max()), 1e-4)
        self.assertGreater(float(np.abs(model.B_concept - bc_before).max()), 1e-4)

        # Verify Concept-FiLM changes theta when concept membership changes
        rd = model.export_reading(s_prior=1.0, s_graph=0.0, s_disc=1.0)
        q0 = np.zeros((8, k_c), dtype=np.float32)
        q0[:, 0] = 1.0
        q1 = np.zeros((8, k_c), dtype=np.float32)
        q1[:, 1] = 1.0
        th0 = discriminative.compute_theta(rd, lags=lags[:8], q_concept=q0)
        th1 = discriminative.compute_theta(rd, lags=lags[:8], q_concept=q1)
        self.assertGreater(float(np.abs(th0 - th1).max()), 1e-3)

    def test_pure_numeric_tabular_streaming_table_with_discriminative_gating(self):
        rng = np.random.default_rng(42)
        n = 4600  # > refine_rows so ConceptModel exercises streaming fit_chunks
        x1 = rng.uniform(-2.0, 2.0, size=n)
        x2 = rng.uniform(-2.0, 2.0, size=n)
        x3 = rng.normal(0.0, 1.0, size=n)
        r2 = x1 ** 2 + x2 ** 2
        # Nonlinear concentric-ring + quadrant XOR target
        y_cls = ((r2 > 2.2).astype(int) * 2 + (((x1 * x2) > 0.0).astype(int)))
        df = pd.DataFrame({'x1': x1, 'x2': x2, 'x3': x3, 'y': [f'c{v}' for v in y_cls]})
        train_df, test_df = df.iloc[:4200].reset_index(drop=True), df.iloc[4200:].reset_index(drop=True)

        cm = ConceptModel(seed=42).fit(train_df, labels=['y'])
        probs, cats = cm.predict_proba(test_df, 'y')
        self.assertEqual(probs.shape, (len(test_df), 4))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        idx_map = {c: i for i, c in enumerate(cats)}
        y_true = np.array([idx_map[v] for v in test_df['y']])
        acc = float((probs.argmax(axis=1) == y_true).mean())
        self.assertGreater(acc, 0.88)

    def test_tabular_lm_v9_checkpoint_roundtrip_cursor_and_validation(self):
        rng = np.random.default_rng(11)
        V = 48
        # Structured multi-topic phrase grammar with lag-4 dependencies (strongly beats static SVD)
        topics = [
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
            [25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36],
        ]
        # Distinct successor table depending on (t-1, t-3)
        docs = []
        for d_i in range(180):
            top = topics[d_i % len(topics)]
            seq = [top[0], top[1], top[2], top[3]]
            for pos in range(140):
                if pos % 5 == 0:
                    nxt = top[(seq[-1] + seq[-4]) % len(top)]
                else:
                    nxt = top[(pos + (seq[-1] % 3)) % len(top)]
                if rng.random() < 0.08:
                    nxt = int(rng.integers(37, V))
                seq.append(nxt)
            docs.append(np.asarray(seq, dtype=np.int64))
        train_docs, cal_docs, test_docs = docs[:150], docs[150:168], docs[168:]

        lm = TabularNextTokenModel(V, eos=0, embed_dim=16, seed=3)
        lm.fit(train_docs, calibration_sequences=cal_docs)
        head = lm.model.observed_targets['y']
        self.assertIsNotNone(head.get('discriminative'))
        self.assertGreater(float(head['discriminative']['s_disc']), 0.0)

        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, 'model.safetensors')
            lm.save(ckpt)
            raw = TabularNextTokenModel._load_safetensors_native(ckpt)
            meta = json.loads(raw['tabular_concept_model.meta'].tobytes().decode('utf-8'))
            self.assertEqual(meta['format'], STATE_CONCEPT_FORMAT)

            loaded = TabularNextTokenModel.load(ckpt)
            # Exact save/load parity
            for doc in test_docs[:3]:
                lp_orig = list(lm.score_documents([doc]))[0][0]
                lp_load = list(loaded.score_documents([doc]))[0][0]
                np.testing.assert_allclose(lp_orig, lp_load, rtol=1e-5, atol=1e-5)

            # Exact O(d) cursor vs bulk parity
            doc = test_docs[0][:50]
            lp_bulk = list(loaded.score_documents([doc]))[0][0]
            cur = loaded.cursor([int(doc[0])])
            cur_lps = []
            for pos in range(1, len(doc)):
                p = cur.distribution()
                self.assertAlmostEqual(float(p.sum()), 1.0, places=5)
                cur_lps.append(float(np.log(max(p[int(doc[pos])], 1e-300))))
                cur.observe(int(doc[pos]))
            np.testing.assert_allclose(lp_bulk, np.asarray(cur_lps), rtol=1e-5, atol=1e-5)

            # Corrupt discriminative tensor must be rejected strictly
            bad_tensors = dict(raw)
            bad_e = bad_tensors['disc.E'].copy()
            bad_e[0, 0] = np.nan
            bad_tensors['disc.E'] = bad_e
            bad_path = os.path.join(td, 'bad_nan.safetensors')
            TabularNextTokenModel._save_safetensors_native(bad_tensors, bad_path)
            with self.assertRaises(ValueError):
                TabularNextTokenModel.load(bad_path)

            # Invalid s_disc metadata must be rejected strictly
            bad_meta = dict(meta)
            bad_meta['discriminative'] = dict(meta['discriminative'], s_disc=0.0)
            bad_tensors2 = dict(raw)
            bad_tensors2['tabular_concept_model.meta'] = np.frombuffer(
                json.dumps(bad_meta).encode('utf-8'), np.uint8
            ).copy()
            bad_path2 = os.path.join(td, 'bad_meta.safetensors')
            TabularNextTokenModel._save_safetensors_native(bad_tensors2, bad_path2)
            with self.assertRaises(ValueError):
                TabularNextTokenModel.load(bad_path2)

    def test_sparse_adam_legacy_state_and_concept_level_preservation(self):
        opt = discriminative.SparseAdam((16, 4), lr=1e-2)
        del opt._inv_bc1
        del opt._inv_bc2
        param = np.zeros((16, 4), dtype=np.float32)
        u_ids = np.array([1, 5, 9], dtype=np.int32)
        grad = np.ones((3, 4), dtype=np.float32)
        opt.update(param, u_ids, grad, lr_scale=1.0)
        self.assertTrue(hasattr(opt, '_inv_bc1'))
        self.assertGreater(float(np.abs(param[u_ids]).min()), 1e-4)
        self.assertEqual(float(np.abs(param[0]).max()), 0.0)

    def test_multi_corpus_warm_start_additive_continuation_from_v9_checkpoint(self):
        rng = np.random.default_rng(19)
        V = 48
        topics = [
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
            [25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36],
        ]

        def make_docs(n_docs, shift):
            out = []
            for d_i in range(n_docs):
                top = topics[(d_i + shift) % len(topics)]
                seq = [top[0], top[1], top[2], top[3]]
                for pos in range(120):
                    if pos % 4 == 0:
                        nxt = top[(seq[-1] + seq[-4] + shift) % len(top)]
                    else:
                        nxt = top[(pos + (seq[-1] % 3)) % len(top)]
                    if rng.random() < 0.05:
                        nxt = int(rng.integers(37, V))
                    seq.append(nxt)
                out.append(np.asarray(seq, dtype=np.int64))
            return out

        corpus1 = make_docs(180, shift=0)
        cal1 = make_docs(18, shift=0)
        corpus2 = make_docs(160, shift=1)
        cal2 = make_docs(18, shift=1)
        test2 = make_docs(4, shift=1)

        with tempfile.TemporaryDirectory() as td:
            ckpt1 = os.path.join(td, 'corpus1.safetensors')
            m1 = TabularNextTokenModel(V, eos=0, embed_dim=16, seed=5)
            m1.fit(corpus1, calibration_sequences=cal1)
            self.assertIsNotNone(m1.model.observed_targets['y'].get('discriminative'))
            rows1 = int(m1.model.rows)
            m1.save(ckpt1)

            # Zero-copy load + exact additive continuation onto Corpus 2
            loaded1 = TabularNextTokenModel.load(ckpt1)
            nll2_before = float(-np.concatenate([list(loaded1.score_documents([d]))[0][0] for d in test2]).mean())
            cont_state = loaded1.to_continuation_state()
            self.assertEqual(cont_state['rows'], 0)
            self.assertEqual(cont_state['model']['_prior_rows'], rows1)
            self.assertIsNotNone(cont_state['model']['outcome']['disc'])

            m2 = TabularNextTokenModel(V, eos=0, embed_dim=16, seed=5)
            m2.fit(corpus2, calibration_sequences=cal2, resume=cont_state)
            rows2 = int(m2.model.rows)
            self.assertGreater(rows2, 10_000)

            ckpt2 = os.path.join(td, 'corpus2.safetensors')
            m2.save(ckpt2)
            loaded2 = TabularNextTokenModel.load(ckpt2)
            self.assertEqual(int(loaded2.model.rows), rows1 + rows2)
            nll2_after = float(-np.concatenate([list(loaded2.score_documents([d]))[0][0] for d in test2]).mean())
            self.assertLess(nll2_after, nll2_before - 0.15)

            # Exact O(d) cursor parity on the continued v9 checkpoint
            doc = test2[0][:40]
            lp_bulk = list(loaded2.score_documents([doc]))[0][0]
            cur = loaded2.cursor([int(doc[0])])
            cur_lps = []
            for pos in range(1, len(doc)):
                p = cur.distribution()
                cur_lps.append(float(np.log(max(p[int(doc[pos])], 1e-300))))
                cur.observe(int(doc[pos]))
            np.testing.assert_allclose(lp_bulk, np.asarray(cur_lps), rtol=1e-5, atol=1e-5)

    @unittest.skipUnless(__import__('importlib.util').util.find_spec('transformers') is not None,
                         'Requires the llm extra (transformers)')
    def test_tabular_trainer_multi_corpus_queue_warm_start_and_passes(self):
        from pathlib import Path
        from acan.lm.concept_trainer import run_training
        from acan.lm.store import Store, owner_key

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = Store(root)
            owner = owner_key('a' * 64)
            para1 = 'hello world alpha beta gamma delta epsilon zeta. ' * 25
            raw1 = '\n\n'.join(f'Documento {i}: ' + para1 for i in range(60)).encode('utf-8')
            c1 = store.create_corpus(owner, 'corpus1.txt', len(raw1))
            store.append_corpus(c1['id'], owner, 0, raw1)
            store.finish_corpus(c1['id'], owner)
            para2 = 'python bash linux concept graph streaming model. ' * 25
            raw2 = '\n\n'.join(f'Sezione {i}: ' + para2 for i in range(60)).encode('utf-8')
            c2 = store.create_corpus(owner, 'corpus2.txt', len(raw2))
            store.append_corpus(c2['id'], owner, 0, raw2)
            store.finish_corpus(c2['id'], owner)
            base_cfg = dict(
                architecture='tabular-next', routing_profile='concept-pairs-v1', protocol='controlled-v1',
                vocabulary=4000, device='cpu', seed=7, sequence_length=32, validation_batches=2,
                save_steps=5, save_seconds=300, milestone_steps=0, chat_probes=False, probe_prompts=[],
                auto_resume=False, passes=1.0, concept_piece=50_000,
                tabular_context=256, tabular_start_dim=16, tabular_feature_segments=16,
                tabular_max_concepts=32, tabular_max_tokens=10_000, tabular_step_rows=5_000,
                tabular_max_rows=0, tabular_refine_rows=2_000, tabular_decode_temperature=1.0,
                tabular_covariance=False,
            )
            j1 = store.create_job(owner, dict(base_cfg, corpus_id=c1['id'], warm_start=False, name='Coda · 1',
                                              series=dict(id='qtest', order=0, variant='queue', label='corpus1.txt')))
            j2 = store.create_job(owner, dict(base_cfg, corpus_id=c2['id'], warm_start=True, passes=2.0,
                                              name='Coda · 2',
                                              series=dict(id='qtest', order=1, variant='queue', label='corpus2.txt')))
            run_training(root, j1['id'])
            s1 = store.job(j1['id'])
            self.assertEqual(s1['status'], 'completed', msg=s1.get('error'))
            self.assertTrue(s1['checkpoint'])

            run_training(root, j2['id'])
            s2 = store.job(j2['id'])
            self.assertEqual(s2['status'], 'completed', msg=s2.get('error'))
            self.assertTrue(s2['checkpoint'])
            self.assertGreater(int(s2['progress']['tokens_trained']), int(s1['progress']['tokens_trained']))

    def test_hybrid_concept_state_block_parity_and_gradients(self):
        rng = np.random.default_rng(17)
        blk = discriminative.HybridConceptStateBlock(
            d=16, n_heads=4, h_win=3, win_size=6, conv_k=4, h_mult=2, seed=7,
        )
        x = rng.normal(size=(2, 10, 16)).astype(np.float32)
        ds = np.zeros((2, 10), dtype=bool)
        ds[0, 4] = True
        ds[1, 0] = True
        ds[1, 7] = True
        st0 = blk.init_state(2)
        st0 = (
            rng.normal(size=st0[0].shape).astype(np.float32) * 0.2,
            rng.normal(size=st0[1].shape).astype(np.float32) * 0.2,
            rng.normal(size=st0[2].shape).astype(np.float32) * 0.2,
            np.ones(st0[3].shape, dtype=bool),
            rng.normal(size=st0[4].shape).astype(np.float32) * 0.2,
        )
        w_out = rng.normal(size=(2, 10, 16)).astype(np.float32)
        y_c, st_c, cache = blk.forward_chunk(x, st0, doc_starts=ds, need_cache=True)
        _, grads = blk.backward_chunk(w_out, cache)

        # Exact EOS-aware chunkwise vs O(1) token-by-token cursor parity
        for b in range(2):
            st_b = tuple(arr[b].copy() for arr in st0)
            for t in range(10):
                yt, st_b = blk.step_token(x[b, t], st_b, reset_before=bool(ds[b, t]))
                np.testing.assert_allclose(yt, y_c[b, t], rtol=1e-5, atol=1e-5)
            for a_st, c_st in zip(st_b, st_c):
                np.testing.assert_allclose(
                    a_st.astype(np.float32), c_st[b].astype(np.float32), rtol=1e-5, atol=1e-5,
                )

        # Finite-difference gradient check across every parameter of HybridConceptStateBlock
        eps = 5e-3
        for name in blk.params:
            p = getattr(blk, name)
            idx = tuple(min(1, s - 1) for s in p.shape)
            orig = float(p[idx])
            p[idx] = orig + eps
            yp, _, _ = blk.forward_chunk(x, st0, doc_starts=ds, need_cache=False)
            p[idx] = orig - eps
            ym, _, _ = blk.forward_chunk(x, st0, doc_starts=ds, need_cache=False)
            p[idx] = orig
            fd = float(np.sum((yp - ym) * w_out) / (2.0 * eps))
            an = float(grads[name][idx])
            rel = abs(fd - an) / max(abs(fd), abs(an), 1e-2)
            self.assertLess(rel, 2e-2, msg=f'Gradient mismatch on {name}: an={an}, fd={fd}')

    def test_nucleus_sampling_and_clean_bpe_concept_bank(self):
        from acan.lm.tabular_lm import _draw_token
        probs = np.array([0.45, 0.35, 0.05, 0.05, 0.05, 0.05], dtype=np.float64)
        self.assertEqual(_draw_token(probs, temperature=0.0, top_p=0.5), 0)
        rng = np.random.default_rng(123)
        draws = {_draw_token(probs, temperature=1.0, top_p=0.75, rng=rng) for _ in range(100)}
        self.assertTrue(draws.issubset({0, 1}), msg=f'Unexpected tail draw under top_p=0.75: {draws}')

        # Verify whole-word BPE filter excludes control bytes & mid-word suffixes from ConceptBank slots
        V = 600
        def decode_tok(ids):
            t = int(ids[0])
            if t == 0:
                return '<eos>'
            if t == 1:
                return '\x02'
            if t == 2:
                return '\ufffd'
            if t < 150:
                return f'suff{t}'       # mid-word BPE fragment (no leading space)
            return f' parola{t}'        # whole-word / word-start BPE token

        rng_seq = np.random.default_rng(9)
        docs = []
        for _ in range(40):
            base = rng_seq.integers(150, V, size=120)
            # Inject mid-word fragments and control tokens frequently
            base[::7] = rng_seq.integers(1, 150, size=len(base[::7]))
            docs.append(np.concatenate([base, [0]]))
        lm = TabularNextTokenModel(V, eos=0, embed_dim=16, auto_dim=False, seed=3, decode=decode_tok)
        enc = lm._ensure_causal_encoder(docs)
        bank = enc.concept_bank
        if bank is not None and bank.width > 0:
            assigned = np.flatnonzero(bank.slot_of >= 0)
            self.assertGreater(len(assigned), 0)
            # None of the assigned ConceptBank tokens may be control bytes, U+FFFD, or mid-word suffixes
            self.assertTrue(np.all(assigned >= 150), msg=f'Polluted BPE IDs in ConceptBank: {assigned[:10]}')

    def test_torch_engine_parity_and_portability(self):
        """Hardware-agnostic PyTorch engine matches pure NumPy to < 1e-4 and pickles cleanly."""
        import pickle
        self.assertEqual(discriminative.active_backend('numpy'), 'numpy')
        torch_mod, _ = discriminative._get_torch()
        if torch_mod is None:
            self.skipTest('PyTorch not installed; pure-NumPy fallback verified.')
        self.assertIn(discriminative.active_backend('torch'), ('cpu', 'cuda'))

        for vocab, d in ((64, 32), (1024, 64)):
            rng = np.random.default_rng(123 + vocab)
            sal = rng.uniform(0.2, 1.0, vocab).astype(np.float32)
            prior = rng.uniform(0.1, 1.0, vocab)
            prior /= prior.sum()
            kw = dict(
                k_lags=5, horizons=(12, 64), use_swiglu=True,
                d_num=8, k_concepts=4, concept_level=0,
                prior=prior, salience=sal, lr=4e-3, k_neg=128,
                state_layers=2, win_size=16, state_heads=4, conv_k=4,
                seed=42, eos=0,
            )
            m_np = discriminative.ConceptExponentialFamily(vocab, d, backend='numpy', **kw)
            m_pt = discriminative.ConceptExponentialFamily(vocab, d, backend='torch', **kw)

            n_rows = 300
            y = rng.integers(0, vocab, n_rows, dtype=np.int32)
            lags = rng.integers(-1, vocab, (n_rows, 5), dtype=np.int32)
            lags[:, 0] = rng.integers(0, vocab, n_rows, dtype=np.int32)
            ds = (rng.random(n_rows) < 0.05)
            ds[0] = True
            x_num = rng.standard_normal((n_rows, 8)).astype(np.float32)
            q_c = rng.dirichlet(np.ones(4), n_rows).astype(np.float32)

            for _ in range(3):
                m_np.step_chunk(y, lags=lags, doc_starts=ds, x_num=x_num, q_concept=q_c)
                m_pt.step_chunk(y, lags=lags, doc_starts=ds, x_num=x_num, q_concept=q_c)

            r_np = m_np.export_reading()
            r_pt = m_pt.export_reading()
            for key in ('E', 'b', 'ln_f', 'W_lin', 'W1', 'b1', 'Wv', 'bv', 'W2', 'gamma', 'G', 'B_concept'):
                diff = float(np.max(np.abs(r_np[key] - r_pt[key])))
                self.assertLess(diff, 1e-4, msg=f'V={vocab} {key} parity diff={diff:.2e}')
            for li in range(len(r_np['state_blocks'])):
                for key in m_np.state_blocks[li].params:
                    diff = float(np.max(np.abs(r_np['state_blocks'][li][key] - r_pt['state_blocks'][li][key])))
                    self.assertLess(diff, 1e-4, msg=f'V={vocab} blk{li}.{key} parity diff={diff:.2e}')

            # extract_state_block parity: torch vs numpy vs single-token streaming cursor
            seq = rng.integers(1, vocab, 280, dtype=np.int64)
            seq[35] = 0
            seq[190] = 0
            h_np, _ = discriminative.extract_state_block(seq, r_pt, chunk_len=32, backend='numpy')
            h_pt, _ = discriminative.extract_state_block(seq, r_pt, chunk_len=None, backend='torch')
            st_cur = discriminative.initial_hybrid_state(r_pt, batch=1)
            h_cur = np.empty_like(h_np)
            for t, tok in enumerate(seq):
                h_cur[t], st_cur = discriminative.step_state_stack(st_cur, int(tok), r_pt)
            self.assertLess(float(np.max(np.abs(h_pt - h_np))), 1e-5)
            self.assertLess(float(np.max(np.abs(h_pt - h_cur))), 1e-5)

            # Pickle portability (both engine and reading cache) + adapt_concepts continuation
            blob = pickle.dumps((m_pt, r_pt))
            m_pt2, r_pt2 = pickle.loads(blob)
            self.assertIsNone(m_pt2._torch_engine)
            m_pt2.adapt_concepts(np.array([0, 0, 1, 2, 3]))
            self.assertEqual(m_pt2.k_concepts, 5)
            q_c5 = rng.dirichlet(np.ones(5), n_rows).astype(np.float32)
            m_pt2.step_chunk(y, lags=lags, doc_starts=ds, x_num=x_num, q_concept=q_c5)
            self.assertEqual(m_pt2.rows_seen, 4 * n_rows)
            h_pt2, _ = discriminative.extract_state_block(seq[:40], r_pt2, backend='torch')
            self.assertLess(float(np.max(np.abs(h_pt2 - h_pt[:40]))), 1e-5)


if __name__ == '__main__':
    unittest.main()
