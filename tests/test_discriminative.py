"""Regression tests for ACAN 14.0 unified discriminative Concept-FiLM exponential-family operator."""
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from acan import ConceptModel
from acan.core import discriminative
from acan.lm.tabular_lm import DISCRIMINATIVE_FORMAT, TabularNextTokenModel


class DiscriminativeOperatorTests(unittest.TestCase):
    def test_symbolic_trace_bulk_matches_streaming_cursor(self):
        rng = np.random.default_rng(7)
        V, d = 64, 16
        E = rng.standard_normal((V, d)).astype(np.float32) * 0.3
        salience = rng.uniform(0.2, 1.5, size=V).astype(np.float32)
        horizons = (12, 64)
        docs = [rng.integers(1, V, size=25, dtype=np.int64), rng.integers(1, V, size=18, dtype=np.int64)]

        lags_list, starts_list, bulk_traces = [], [], [[] for _ in horizons]
        offset = 0
        for doc in docs:
            lags, traces, _ = discriminative.extract_symbolic_block(doc, E, salience, k_lags=5, horizons=horizons, eos=0)
            lags_list.append(lags)
            starts_list.append(offset)
            offset += len(lags)
            for hi in range(len(horizons)):
                bulk_traces[hi].append(traces[hi])

        # Verify recompute_traces_from_lags matches extract_symbolic_block
        all_lags = np.vstack(lags_list)
        doc_starts = np.zeros(len(all_lags), dtype=bool)
        doc_starts[starts_list] = True
        recomp = discriminative.recompute_traces_from_lags(E, all_lags[:, 0], salience, doc_starts, horizons)
        for hi in range(len(horizons)):
            expected = np.vstack(bulk_traces[hi])
            np.testing.assert_allclose(recomp[hi], expected, rtol=1e-5, atol=1e-6)

        # Verify O(d) streaming cursor state matches bulk traces at every single position (including eos=0 reset)
        doc_with_eos = np.concatenate([docs[0], np.array([0], dtype=np.int64), docs[1]])
        exp_lags, exp_tr, _ = discriminative.extract_symbolic_block(
            doc_with_eos, E, salience, k_lags=5, horizons=horizons, eos=0
        )
        state = discriminative.initial_trace_state(d, horizons=horizons, k_lags=5)
        for pos in range(len(doc_with_eos)):
            cur_lags, cur_tr, state = discriminative.step_symbolic_state(
                state, int(doc_with_eos[pos]), E, salience, eos=0
            )
            np.testing.assert_array_equal(cur_lags, exp_lags[pos])
            for hi in range(len(horizons)):
                np.testing.assert_allclose(cur_tr[hi], exp_tr[hi][pos], rtol=1e-5, atol=1e-6)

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
            self.assertEqual(meta['format'], DISCRIMINATIVE_FORMAT)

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


if __name__ == '__main__':
    unittest.main()
