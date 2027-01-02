"""Regression tests for domain-agnostic R^2 column-peeling complementary perspectives and compaction."""
import json
import os
import tempfile
import unittest

import numpy as np
from scipy import sparse

from acan.core import perspectives
from acan.core.concepts import ConceptModel, Encoder
from acan.lm.tabular_lm import PERSPECTIVE_FORMAT, TabularNextTokenModel


class ComplementaryPerspectivesTests(unittest.TestCase):
    def test_constrained_step_refits_correlated_view_after_another_hits_zero(self):
        # The unconstrained minimum is (-1, 2). With the first coordinate
        # clamped to 0, the second has to move from 2 to 1.5.
        initial = np.array([.5, .5])
        hessian = np.array([[2., 1.], [1., 2.]])
        grad = hessian @ (initial - [-1., 2.])
        step = ConceptModel._constrained_fisher_step(initial, grad, hessian, [(0., 5.)] * 2)
        np.testing.assert_allclose(step, [0., 1.5], atol=1e-5)

    def test_r2_peeling_discovers_complementary_subspaces_without_column_names(self):
        rng = np.random.default_rng(7)
        n = 2048
        # Two completely independent discrete latent factors encoded into disjoint column blocks:
        # Block A (cols 0..23) drives the first 4 target dims with strong amplitude;
        # Block B (cols 24..47) drives the next 4 target dims with moderate amplitude;
        # Block C (cols 48..63) is pure noise.
        a_id = rng.integers(0, 8, size=n)
        b_id = rng.integers(0, 8, size=n)
        a_proto = rng.normal(scale=2.5, size=(8, 24))
        b_proto = rng.normal(scale=1.2, size=(8, 24))
        x = np.zeros((n, 64), dtype=np.float32)
        x[:, :24] = a_proto[a_id] + rng.normal(scale=0.25, size=(n, 24))
        x[:, 24:48] = b_proto[b_id] + rng.normal(scale=0.25, size=(n, 24))
        x[:, 48:] = rng.normal(scale=1.0, size=(n, 16))
        x = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-6)

        y_proto_a = rng.normal(scale=3.0, size=(8, 8))
        y_proto_b = rng.normal(scale=1.0, size=(8, 8))
        y_emb = (y_proto_a[a_id] + y_proto_b[b_id]).astype(np.float32)

        # Primary projection dominated by Block A (just like lag_0 in causal text tables).
        w0 = np.zeros((64, 8), dtype=np.float32)
        w0[:24] = np.linalg.lstsq(x[:, :24], y_emb, rcond=None)[0]
        z0 = x @ w0
        primary_proj = dict(
            W=w0,
            mean=z0.mean(axis=0),
            std=np.maximum(z0.std(axis=0), 1e-6),
        )
        specs = perspectives.discover(x, y_emb, primary_proj, max_extra=2, r_view=16, k_leaf=32, k_proto=16, seed=42)
        self.assertGreaterEqual(len(specs), 1)
        # First complementary perspective must predominantly recover Block B (cols 24..47), NOT Block A.
        cols0 = set(int(c) for c in specs[0]['cols'])
        block_a_overlap = len(cols0 & set(range(24)))
        block_b_overlap = len(cols0 & set(range(24, 48)))
        self.assertLessEqual(block_a_overlap, 2)
        self.assertGreaterEqual(block_b_overlap, 18)

    def test_low_dimensional_tables_return_no_perspectives(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(1024, 16)).astype(np.float32)
        y = rng.normal(size=(1024, 8)).astype(np.float32)
        proj = dict(W=rng.normal(size=(16, 8)), mean=np.zeros(8), std=np.ones(8))
        self.assertEqual(perspectives.discover(x, y, proj), [])

    def test_prepared_csc_tile_reader_matches_tile_log_ratio_exactly(self):
        rng = np.random.default_rng(11)
        n, d, v = 64, 56, 400
        z = rng.normal(size=(512, 8)).astype(np.float32)
        tree = perspectives._nested_tree(z, k_leaf=32, seed=3)
        cols = np.arange(0, 28, dtype=np.int32)
        spec = dict(
            cols=cols,
            W=rng.normal(size=(28, 8)).astype(np.float32),
            mean=np.zeros(8, dtype=np.float32),
            std=np.ones(8, dtype=np.float32),
            centroids=tree['centroids'],
            c_norm=tree['c_norm'],
            parents=tree['parents'],
            widths=tree['widths'],
            d_full=d,
        )
        states = perspectives.init_counts([spec], v)
        x_tr = rng.normal(size=(1000, d)).astype(np.float32)
        y_tr = rng.integers(0, v, size=1000, dtype=np.int32)
        own = perspectives.route_argmax(spec, x_tr)
        perspectives.flush_counts([spec], states, [[own]], y_tr, v)
        prior = np.full(v, 1.0 / v, dtype=np.float64)
        log_prior = np.log(prior)
        head_p = dict(kappa=4.0, temp=0.5, stats=perspectives.layer_stats(states[0]['counts']))

        x_te = rng.normal(size=(n, d)).astype(np.float32)
        routed = perspectives.route_topk(spec, x_te, temp=0.5)
        full_ref = perspectives.tile_log_ratio(spec, head_p, routed, None, log_prior, prior)
        reader = perspectives.prepare_tile_reader(spec, head_p, routed)
        parts = []
        for c0 in range(0, v, 100):
            c1 = min(c0 + 100, v)
            parts.append(perspectives.read_tile_log_ratio(
                reader, slice(c0, c1), log_prior[c0:c1], prior[c0:c1]
            ))
        tiled_out = np.hstack(parts)
        np.testing.assert_allclose(tiled_out, full_ref, rtol=1e-5, atol=1e-6)

        # Single-token sparse inference expands the mixture backwards through
        # shared parents. Compare against the independent full forward pass.
        for i in range(5):
            single = tuple(part[i:i + 1] for part in routed)
            result = perspectives.tile_log_ratio(spec, head_p, single, None, log_prior, prior)
            np.testing.assert_allclose(result[0], full_ref[i], rtol=1e-5, atol=1e-6)

    def test_target_only_calibration_agrees_with_full_vocabulary_grid(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(64, 5)).astype('f')
        tree = perspectives._nested_tree(rng.normal(size=(512, 5)).astype('f'), 32)
        spec = dict(tree, W=np.eye(5, dtype='f'), cols=np.arange(5),
                    mean=np.zeros(5, dtype='f'), std=np.ones(5, dtype='f'), d_full=5)
        y = rng.integers(0, 13, len(x))
        prior = rng.dirichlet(np.ones(13))
        matrices = [rng.poisson(.7, size=(w, 13)) for w in tree['widths']]
        for counts in (matrices, [sparse.csr_matrix(m, dtype='f') for m in matrices]):
            cfg = perspectives.calibrate_perspective(spec, counts, x, y, prior)
            grid = {}
            for temp in (.25, .5, 1., 4., 16., 64.):
                ids, wt = perspectives.route_topk(spec, x, temp=temp)
                for kappa in (1., 4., 16.):
                    p = perspectives.mix_on_cols(spec, cfg['stats'], ids, wt, kappa, prior)
                    grid[kappa, temp] = np.log(p[np.arange(len(y)), y]).mean()
            self.assertAlmostEqual(grid[cfg['kappa'], cfg['temp']], max(grid.values()), places=6)

    def test_delayed_compaction_works_with_measured_fractional_parents(self):
        rng = np.random.default_rng(19)
        m = ConceptModel(max_concepts=64, seed=0)
        # Build 4 existing levels with widths [2, 5, 8, 12] and fractional measured parents.
        widths = [2, 5, 8, 12]
        levels = []
        counts = []
        for idx, k in enumerate(widths):
            p = None
            if idx > 0:
                prev_k = widths[idx - 1]
                p = rng.uniform(0.05, 1.0, size=(prev_k, k))
                p /= p.sum(axis=0, keepdims=True)
            stats = dict(
                C=np.full(k, 100.0),
                Cm=np.full((k, 4), 100.0),
                U=np.zeros((k, 4)),
                Q=np.full((k, 4), 100.0),
                N=np.zeros((k, 0)),
                PV=np.full((k, 4), 100.0),
                PP=np.zeros((k, 0)),
                PG=np.zeros((k, 0)),
            )
            levels.append(dict(depth=idx + 1, concepts=k, mass=np.full(k, 1.0 / k), parents=p,
                               statistics=stats, table=dict(C=stats['C'].copy(), U=stats['U'].copy())))
            counts.append(np.ones((k, 10), dtype=np.float64))
        m.levels = levels
        m.statistics = levels[-1]['statistics']
        m.outcome = dict(categories=10, counts=counts, cond=None)
        # Install an online candidate of width 18: level index 2 (width 8, between 5 and 12:
        # 8 < round(1.75 * 5)=9 and 12 <= round(2.6 * 5)=13) must be compacted cleanly!
        k_new = 18
        p_new = rng.uniform(0.05, 1.0, size=(12, k_new))
        p_new /= p_new.sum(axis=0, keepdims=True)
        cand_stats = dict(
            C=np.full(k_new, 100.0), Cm=np.full((k_new, 4), 100.0),
            U=np.zeros((k_new, 4)), Q=np.full((k_new, 4), 100.0),
            N=np.zeros((k_new, 0)), PV=np.full((k_new, 4), 100.0),
            PP=np.zeros((k_new, 0)), PG=np.zeros((k_new, 0)),
        )
        m.candidates = [dict(
            k=k_new, statistics=cand_stats, parents=p_new, parent=np.arange(k_new) % 12,
            table=dict(C=cand_stats['C'].copy(), U=cand_stats['U'].copy()),
            counts=np.ones((k_new, 10), dtype=np.float64),
            replace=False, online=True, total=20_000, checks=0, cond=None,
        )]
        m._install_candidate()
        self.assertEqual([int(len(lv['mass'])) for lv in m.levels], [2, 5, 12, 18])
        # Verify the compounded parent matrix between width 5 and width 12 remains column-stochastic.
        p_comp = m.levels[2]['parents']
        self.assertEqual(p_comp.shape, (5, 12))
        np.testing.assert_allclose(p_comp.sum(axis=0), 1.0, atol=1e-12)

    def test_v8_checkpoint_roundtrip_and_invalid_v8_rejection(self):
        rng = np.random.default_rng(23)
        # Generate structured multi-horizon synthetic text so perspectives activate on a small vocab.
        vocab = 64
        topic_tokens = [np.arange(2 + 10 * t, 2 + 10 * (t + 1)) for t in range(4)]
        docs = []
        for d_i in range(40):
            t = d_i % 4
            pool = topic_tokens[t]
            seq = [0]
            for pos in range(120):
                if pos % 3 == 0:
                    tok = int(pool[rng.integers(0, len(pool))])
                elif pos % 3 == 1:
                    tok = int(42 + (seq[-1] % 10))
                else:
                    tok = int(pool[(seq[-2] + t) % len(pool)])
                seq.append(tok)
            seq.append(0)
            docs.append(np.asarray(seq, dtype=np.int64))
        model = TabularNextTokenModel(
            vocab, eos=0, embed_dim=16, seed=42, max_concepts=32,
            refine_rows=1024, chunk_rows=1024, live_rows=0,
        )
        model.fit(docs[:32], calibration_sequences=docs[32:36])
        probe = docs[36][:40]
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'model.safetensors')
            model.save(path)
            loaded = TabularNextTokenModel.load(path)
            lp1 = model.logp(probe)
            lp2 = loaded.logp(probe)
            np.testing.assert_allclose(lp1, lp2, rtol=1e-5, atol=1e-6)
            p1, _ = model.predict_proba(probe[:20])
            p2, _ = loaded.predict_proba(probe[:20])
            np.testing.assert_allclose(p1, p2, rtol=1e-5, atol=1e-6)
            cur = loaded.cursor(probe[:19])
            cur.observe(int(probe[19]), remember=False)
            np.testing.assert_allclose(cur.distribution(), p2, rtol=1e-5, atol=1e-6)

            # Corrupt format to v8 with missing/invalid perspective weights and verify ValueError.
            tensors = TabularNextTokenModel._load_safetensors_native(path)
            meta = json.loads(tensors['tabular_concept_model.meta'].tobytes().decode('utf-8'))
            meta['format'] = PERSPECTIVE_FORMAT
            meta['perspectives'] = dict(s_base=-1.0, s_prior=1.0, items=[])
            tensors['tabular_concept_model.meta'] = np.frombuffer(
                json.dumps(meta).encode('utf-8'), np.uint8
            ).copy()
            bad_path = os.path.join(td, 'bad_v8.safetensors')
            TabularNextTokenModel._save_safetensors_native(tensors, bad_path)
            with self.assertRaises(ValueError):
                TabularNextTokenModel.load(bad_path)


if __name__ == '__main__':
    unittest.main()
