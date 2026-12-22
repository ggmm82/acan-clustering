"""Tabular encodings of variable-length token sequences for classification and generative prediction.

This module provides two levels of sequence-to-table encoding:

1. Whole-sequence & fixed-window prefix encoders (:class:`TextFeatureEncoder`,
   :class:`TextTabularClassifier`, :class:`WindowFeatureEncoder`) for classification and explicit
   small-vocabulary tabular baselines.
2. Causal next-token tabular encoding (:func:`build_canonical_semantic_space`,
   :class:`MultiViewTabularEncoder` / :class:`CausalTabularTextEncoder`): converts a sequence
   ``(w_0, ..., w_{T-1})`` of *any* length into a single causal table with one row per position ``t``
   whose **last ``L`` columns** are the canonical ``L^2(pi)``-orthonormal semantic vector
   ``Y_t = e_{w_{t+1}}`` of the next token to predict, and whose preceding predictor columns encode
   ``w_{0:t}`` across local lags, salience-gated temporal traces, the unbounded whole prefix, and
   per-document episodic cues — with ``O(1)`` streaming state per token, ready for hierarchical
   concept discovery in :class:`acan.core.concepts.ConceptModel`.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.sparse import csr_matrix

from acan.core.concepts import ConceptModel


def _hash64(values, seed=0):
    """Deterministic SplitMix-like hash for non-negative integer arrays (wrapping uint64)."""
    z = np.asarray(values, np.uint64) + np.uint64(seed & 0xFFFFFFFF) + np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over='ignore'):
        z ^= z >> np.uint64(30)
        z *= np.uint64(0xBF58476D1CE4E5B9)
        z ^= z >> np.uint64(27)
        z *= np.uint64(0x94D049BB133111EB)
        z ^= z >> np.uint64(31)
    return z


def _entropy(counts):
    p = np.asarray(counts, np.float64)
    p = p[p > 0]
    if not len(p):
        return 0.0
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


def _canonical_sign_columns(matrix):
    """Fix deterministic sign of singular vectors so SVD coordinates are reproducible across BLAS builds."""
    out = np.array(matrix, copy=True)
    if out.ndim != 2 or not out.size:
        return out
    idx = np.argmax(np.abs(out), axis=0)
    signs = np.sign(out[idx, np.arange(out.shape[1])])
    signs[signs == 0] = 1.0
    return out * signs[None, :]


def token_salience_gates(pi, eos=0):
    """Information-theoretic salience gate ``g(v) in [0.05, 1]`` from unigram ``pi`` (``0`` on ``eos``)."""
    pi = np.asarray(pi, np.float64)
    valid = pi.copy()
    if 0 <= int(eos) < len(valid) and len(valid) > 1:
        valid[int(eos)] = valid.max()
    info = -np.log(np.clip(valid, 1e-12, 1.0))
    lo = float(np.min(info)) if len(info) else 0.0
    hi = float(np.percentile(info, 95)) if len(info) else 1.0
    span = max(hi - lo, 1e-6)
    gates = np.clip(0.05 + 0.95 * (info - lo) / span, 0.05, 1.0).astype(np.float32)
    if 0 <= int(eos) < len(gates):
        gates[int(eos)] = 0.0
    return gates


def build_canonical_semantic_space(ids, vocabulary, embed_dim=64, context_dim=None, eos=0, seed=42):
    """Build KL-optimal ``L^2(pi)``-orthonormal target semantic vectors ``E_y in R^{V x L}`` and causal ``E_x``.

    ``E_y`` satisfies ``sum_v pi_v E_y[v] = 0`` and ``E_y^T diag(pi) E_y = I_L`` so that any tabular
    concept accumulating only the ``L``-column target sum ``U_k^(y) = sum_{t in k} E_y[w_{t+1}]`` recovers
    token probabilities directly via ``P_k(v) propto pi_v * phi(1 + <mu_k^(y), E_y[v]>)``.
    """
    V = max(int(vocabulary), 2)
    eos = int(eos)
    ids = np.asarray(ids, np.int64).reshape(-1)
    ids = ids[(ids >= 0) & (ids < V)]
    counts = np.bincount(ids, minlength=V).astype(np.float64) if len(ids) else np.zeros(V, np.float64)
    total = float(counts.sum())
    pi = (counts + 0.5) / max(total + 0.5 * V, 1.0)

    L = max(4, min(int(embed_dim), V - 1))
    d_x = max(4, min(int(context_dim) if context_dim is not None else min(48, L), L))
    rng = np.random.default_rng(int(seed))

    # Reserve a small injective lexical signature slice so rare/unseen tokens remain distinct in R^L.
    d_sig = 0 if L <= 8 else min(max(4, L // 10), 16, L - 4)
    d_sem = L - d_sig

    n_ctx = min(V, max(64, min(6144, int(max(L * 24, 512)))))
    rank = np.argsort(-counts, kind='stable')
    tok_bin = np.empty(V, np.int64)
    n_exact = min(V, max(1, int(n_ctx * 0.9)))
    if n_exact >= V:
        tok_bin[rank] = np.arange(V, dtype=np.int64)
        n_ctx = V
    else:
        tok_bin[rank[:n_exact]] = np.arange(n_exact, dtype=np.int64)
        tok_bin[rank[n_exact:]] = n_exact + rng.integers(0, max(n_ctx - n_exact, 1), size=V - n_exact)

    if len(ids) >= 3 and d_sem > 0:
        v1 = ids[:-1] != eos
        r1, c1 = tok_bin[ids[:-1]][v1], ids[1:][v1]
        v2 = (ids[:-2] != eos) & (ids[1:-1] != eos)
        r2, c2 = n_ctx + tok_bin[ids[:-2]][v2], ids[2:][v2]
        R = 2 * n_ctx
        rows = np.concatenate([r1, r2])
        cols = np.concatenate([c1, c2])
        wts = np.concatenate([np.ones(len(r1), np.float64), np.full(len(r2), 0.35, np.float64)])
    elif len(ids) >= 2 and d_sem > 0:
        v1 = ids[:-1] != eos
        rows = tok_bin[ids[:-1]][v1]
        cols = ids[1:][v1]
        wts = np.ones(len(rows), np.float64)
        R = n_ctx
    else:
        rows = np.empty(0, np.int64)
        cols = np.empty(0, np.int64)
        wts = np.empty(0, np.float64)
        R = n_ctx

    if len(rows) > 0 and d_sem > 0:
        keys = rows * V + cols
        order = np.argsort(keys, kind='stable')
        ks, ws = keys[order], wts[order]
        ui = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        uk, uw = ks[ui], np.add.reduceat(ws, ui)
        ur, uc = uk // V, uk % V
        w_tot = max(float(uw.sum()), 1.0)
        nr = np.bincount(ur, weights=uw, minlength=R)
        nc = np.bincount(uc, weights=uw, minlength=V)
        pc = nc / w_tot

        # KL-optimal row/column scaling: weights frequent contexts by sqrt(p_r) and shrinks rare noise.
        row_scale = np.sqrt(nr / w_tot) / (nr + 16.0)
        col_scale = np.sqrt(nc / (nc + 12.0)) / np.sqrt(np.maximum(pc, 0.5 / w_tot))
        S_cnt = csr_matrix((uw, (ur, uc)), shape=(R, V))
        ST_cnt = S_cnt.T.tocsr()

        def mat_m(qv):
            x = col_scale[:, None] * qv
            return row_scale[:, None] * (S_cnt @ x - nr[:, None] * (pc[:, None] * x).sum(0, keepdims=True))

        def mat_mt(qr):
            x = row_scale[:, None] * qr
            return col_scale[:, None] * (ST_cnt @ x - pc[:, None] * (nr[:, None] * x).sum(0, keepdims=True))

        k_proj = min(R, V, d_sem + 12)
        qv, _ = np.linalg.qr(mat_mt(rng.standard_normal((R, k_proj))))
        for _ in range(3):
            qr_mat, _ = np.linalg.qr(mat_m(qv))
            qv, _ = np.linalg.qr(mat_mt(qr_mat))
        ub, sb, vtb = np.linalg.svd(mat_m(qv), full_matrices=False)
        v_svd = _canonical_sign_columns(qv @ vtb.T)
        ub = _canonical_sign_columns(ub)

        got = v_svd.shape[1]
        if got < d_sem:
            pad = rng.standard_normal((V, d_sem - got))
            v_use = np.hstack([v_svd, pad])
        else:
            v_use = v_svd[:, :d_sem]
        f_sem = col_scale[:, None] * v_use

        got_x = min(ub.shape[1], d_x)
        u_ctx = ub[:n_ctx, :got_x] * np.sqrt(np.maximum(sb[:got_x], 1e-8))[None, :]
        if got_x < d_x:
            u_ctx = np.hstack([u_ctx, rng.standard_normal((n_ctx, d_x - got_x)) * 0.1])
        ex_raw = u_ctx[tok_bin]
    else:
        f_sem = rng.standard_normal((V, d_sem))
        ex_raw = rng.standard_normal((V, d_x))

    if d_sig > 0:
        base_std = max(float(np.std(f_sem)), 1e-3) if f_sem.size else 1.0
        sig_scale = np.minimum(np.sqrt(1.0 / np.maximum(pi * V, 0.25)), 10.0)
        f_sig = rng.standard_normal((V, d_sig)) * (0.22 * base_std * sig_scale[:, None])
        f_raw = np.hstack([f_sem, f_sig]) if d_sem > 0 else f_sig
    else:
        f_raw = f_sem

    # Exact centering and QR orthonormalization in L^2(pi): sum_v pi_v e_v = 0, E_y^T diag(pi) E_y = I_L.
    f_raw = f_raw - (pi[:, None] * f_raw).sum(0, keepdims=True)
    sqrt_pi = np.sqrt(pi)
    qw, _ = np.linalg.qr(sqrt_pi[:, None] * f_raw)
    qw = _canonical_sign_columns(qw)
    e_y = (qw[:, :L] / sqrt_pi[:, None]).astype(np.float32)

    nx = np.linalg.norm(ex_raw, axis=1, keepdims=True)
    active_nx = nx[counts > 2]
    med = max(float(np.median(active_nx)) if len(active_nx) else float(np.median(nx)), 1e-6)
    ex_bounded = ex_raw / np.maximum(nx, 1e-6) * np.tanh(nx / med)
    ex_mu = (pi[:, None] * ex_bounded).sum(0, keepdims=True)
    ex_std = np.sqrt((pi[:, None] * (ex_bounded - ex_mu) ** 2).sum(0, keepdims=True) + 1e-6)
    e_x = ((ex_bounded - ex_mu) / ex_std).astype(np.float32)

    gates = token_salience_gates(pi, eos=eos)
    return dict(
        target_embeddings=e_y,
        context_embeddings=e_x,
        counts=counts,
        pi=pi,
        salience=gates,
        token_bins=tok_bin,
    )


def build_pmi_semantic_space(ids, vocabulary, embed_dim=64, context_dim=None, eos=0, seed=42):
    """Build bounded-norm shifted-PMI exponential-family target vectors ``U_y`` and context vectors ``E_x``.

    Unlike density-ratio ``L^2(pi)`` coordinates (whose rare-token norm scales as ``pi_v^{-1/2}`` and
    destabilizes exponential tilts), shifted positive PMI factorizes log-odds directly and normalizes
    each target vector onto the unit ball ``||u_v||_2 <= 1`` before centering in ``pi``. This gives
    uniformly bounded natural-parameter inner products ``<theta, u_v>`` across the entire vocabulary.
    """
    V = max(int(vocabulary), 2)
    eos = int(eos)
    ids = np.asarray(ids, np.int64).reshape(-1)
    ids = ids[(ids >= 0) & (ids < V)]
    counts = np.bincount(ids, minlength=V).astype(np.float64) if len(ids) else np.zeros(V, np.float64)
    total = max(float(counts.sum()), 1.0)
    pi = (counts + 0.5) / (total + 0.5 * V)

    L = max(4, min(int(embed_dim), V - 1))
    d_x = max(4, min(int(context_dim) if context_dim is not None else min(48, L), L))
    rng = np.random.default_rng(int(seed))

    n_exact = min(V, 4096)
    n_tail = 0 if n_exact >= V else 512
    n_ctx = n_exact + n_tail
    rank = np.argsort(-counts, kind='stable')
    tok_bin = np.empty(V, np.int64)
    tok_bin[rank[:n_exact]] = np.arange(n_exact, dtype=np.int64)
    if n_tail:
        tok_bin[rank[n_exact:]] = n_exact + rng.integers(0, n_tail, size=V - n_exact)

    rows_l, cols_l, wts_l = [], [], []
    for lag, weight, blk in ((1, 1.0, 0), (2, 0.5, 1), (3, 0.25, 1), (4, 0.15, 1)):
        if len(ids) <= lag:
            continue
        valid = np.ones(len(ids) - lag, bool)
        for j in range(lag):
            valid &= (ids[j:len(ids) - lag + j] != eos)
        if not valid.any():
            continue
        r = blk * n_ctx + tok_bin[ids[:-lag][valid]]
        c = ids[lag:][valid]
        rows_l.append(r)
        cols_l.append(c)
        wts_l.append(np.full(len(r), weight, np.float64))

    R = 2 * n_ctx
    if rows_l:
        rows = np.concatenate(rows_l)
        cols = np.concatenate(cols_l)
        wts = np.concatenate(wts_l)
        keys = rows * V + cols
        order = np.argsort(keys, kind='stable')
        ks, ws = keys[order], wts[order]
        ui = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        uk, uw = ks[ui], np.add.reduceat(ws, ui)
        ur, uc = uk // V, uk % V

        nr = np.bincount(ur, weights=uw, minlength=R)
        nc = np.bincount(uc, weights=uw, minlength=V)
        w_tot = max(float(uw.sum()), 1.0)
        nc_s = nc ** 0.75
        p_c_s = nc_s[uc] / max(float(nc_s.sum()), 1.0)
        p_r = nr[ur] / w_tot
        p_rc = uw / w_tot
        pmi = np.log(np.maximum(p_rc, 1e-12) / np.maximum(p_r * p_c_s, 1e-12))
        sppmi = np.maximum(pmi - 0.5, 0.0) * np.sqrt(uw / (uw + 3.0))

        mat = csr_matrix((sppmi, (ur, uc)), shape=(R, V))
        mat_t = mat.T.tocsr()

        k_proj = min(R, V, L + 12)
        qv, _ = np.linalg.qr(mat_t @ rng.standard_normal((R, k_proj)))
        for _ in range(3):
            qr_mat, _ = np.linalg.qr(mat @ qv)
            qv, _ = np.linalg.qr(mat_t @ qr_mat)
        ub, sb, vtb = np.linalg.svd(mat @ qv, full_matrices=False)
        v_svd = _canonical_sign_columns(qv @ vtb.T)
        u_svd = _canonical_sign_columns(ub)
        got = min(v_svd.shape[1], L)
        s_top = np.maximum(sb[:got], 1e-6)
        raw_y = v_svd[:, :got] * np.sqrt(s_top)[None, :]
        if got < L:
            raw_y = np.hstack([raw_y, rng.standard_normal((V, L - got)) * 0.05])
        got_x = min(u_svd.shape[1], d_x)
        raw_x = u_svd[:n_ctx, :got_x] * np.sqrt(np.maximum(sb[:got_x], 1e-6))[None, :]
        if got_x < d_x:
            raw_x = np.hstack([raw_x, rng.standard_normal((n_ctx, d_x - got_x)) * 0.05])
        ex_all = raw_x[tok_bin]
    else:
        raw_y = rng.standard_normal((V, L))
        ex_all = rng.standard_normal((V, d_x))

    nrm_y = np.linalg.norm(raw_y, axis=1, keepdims=True)
    u_y = np.where(nrm_y > 1e-8, raw_y / np.maximum(nrm_y, 1e-8), 0.0)
    u_y = (u_y - (pi[:, None] * u_y).sum(0, keepdims=True)).astype(np.float32)

    nrm_x = np.linalg.norm(ex_all, axis=1, keepdims=True)
    u_x = np.where(nrm_x > 1e-8, ex_all / np.maximum(nrm_x, 1e-8), 0.0)
    u_x = u_x - (pi[:, None] * u_x).sum(0, keepdims=True)
    ex_std = np.sqrt((pi[:, None] * (u_x ** 2)).sum(0, keepdims=True) + 1e-6)
    e_x = (u_x / ex_std).astype(np.float32)

    gates = token_salience_gates(pi, eos=eos)
    return dict(
        target_embeddings=u_y,
        context_embeddings=e_x,
        counts=counts,
        pi=pi,
        salience=gates,
        token_bins=tok_bin,
    )


class MultiViewTabularEncoder:
    """Encode a token sequence of *any* length into a multi-view causal table predicting ``E_y[w_{t+1}]``.

    At every position ``t``, the causal prefix ``w_{0:t}`` is projected onto multiple complementary
    viewpoints (exact local order ``h = 1..max_local_order``, dyadic salience-weighted exponential
    traces ``ema_horizons``, unbounded whole-prefix mean ``h = inf``, and optional causal episodic
    cues in ``R^L``), while ``encode_table`` appends the ``L`` target columns ``Y_t = E_y[w_{t+1}]``
    at the right end of every row. ``features_document`` and ``step`` match causally at every position.
    """

    IDENTITY_NAMES = ('id_a', 'id_b', 'id_c', 'id_d')   # optional legacy hash signature
    IDENTITY_BUCKETS = 64

    def __init__(self, vocabulary, target_embeddings, context_embeddings=None, salience=None,
                 ema_horizons=(8, 64), max_local_order=3, anchor_dim=24, eos=0, episodic=True,
                 segments=32, profile_embeddings=None, phase=True, identity=False):
        self.vocabulary = int(vocabulary)
        self.eos = int(eos)
        self.target_embeddings = np.asarray(target_embeddings, np.float32)
        if self.target_embeddings.ndim != 2 or self.target_embeddings.shape[0] != self.vocabulary:
            raise ValueError('target_embeddings deve avere forma (vocabulary, L).')
        self.target_dim = int(self.target_embeddings.shape[1])
        if context_embeddings is None:
            d_ctx = min(48, self.target_dim)
            nrm = np.linalg.norm(self.target_embeddings[:, :d_ctx], axis=1, keepdims=True)
            med = max(float(np.median(nrm)), 1e-6)
            context_embeddings = self.target_embeddings[:, :d_ctx] / np.maximum(nrm, 1e-6) * np.tanh(nrm / med)
        self.context_embeddings = np.asarray(context_embeddings, np.float32)
        self.context_dim = int(self.context_embeddings.shape[1])
        self.anchor_dim = max(1, min(int(anchor_dim), self.context_dim))
        if salience is None:
            salience = np.ones(self.vocabulary, np.float32)
            if 0 <= self.eos < self.vocabulary:
                salience[self.eos] = 0.0
        self.salience = np.asarray(salience, np.float32)
        self.max_local_order = max(1, int(max_local_order))
        self.ema_horizons = tuple(sorted({int(h) for h in ema_horizons if int(h) >= 2}))
        self.episodic = bool(episodic)
        self.segments = max(1, int(segments))              # phase of the position inside a segment
        self.phase = bool(phase)
        self.identity = bool(identity)
        self.profile = profile_embeddings is not None      # optional profile columns
        self.profile_embeddings = (self.target_embeddings if profile_embeddings is None
                                   else np.asarray(profile_embeddings, np.float32))
        self.profile_dim = int(self.profile_embeddings.shape[1]) if self.profile else 0
        self._names, self._slices = self._build_schema()

    def _build_schema(self):
        names = []
        slices = {}
        # Local exact lag views: lag 0 (w_t), lag 1 (w_{t-1}), ..., lag (max_local_order - 1)
        start = 0
        for lag in range(self.max_local_order):
            names += [f'local_lag{lag}_{j}' for j in range(self.context_dim)]
        names += [f'local_mask_{lag}' for lag in range(1, self.max_local_order)]
        slices['local'] = (start, len(names))

        for h in self.ema_horizons:
            s0 = len(names)
            names += [f'ema_{h}_{j}' for j in range(self.context_dim)]
            names += [f'ema_{h}_anchor_{j}' for j in range(self.anchor_dim)]
            slices[f'ema_{h}'] = (s0, len(names))

        s_glob = len(names)
        names += [f'global_prefix_{j}' for j in range(self.context_dim)]
        names += [f'global_anchor_{j}' for j in range(self.anchor_dim)]
        names.append('log_prefix_length')
        slices['global'] = (s_glob, len(names))

        if self.episodic:
            s_ep = len(names)
            names += [f'episodic_sem_{j}' for j in range(self.target_dim)]
            names.append('episodic_support')
            slices['episodic'] = (s_ep, len(names))

        return names, slices

    @property
    def feature_names(self):
        return list(self._names)

    @property
    def target_names(self):
        return [f'target_sem_{j}' for j in range(self.target_dim)]

    @property
    def table_columns(self):
        return self.feature_names + self.target_names

    @property
    def width(self):
        return len(self._names)

    @property
    def immediate_width(self):
        return self.max_local_order * self.context_dim + max(0, self.max_local_order - 1)

    @property
    def compact_feature_names(self):
        names = []
        for lag in range(self.max_local_order):
            names += [f'local_lag{lag}_{j}' for j in range(self.context_dim)]
        names += [f'local_mask_{lag}' for lag in range(1, self.max_local_order)]
        for h in self.ema_horizons:
            names += [f'ema_{h}_{j}' for j in range(self.context_dim)]
        names += [f'global_prefix_{j}' for j in range(self.context_dim)]
        names.append('log_prefix_length')
        if self.phase:
            names += ['position_sin', 'position_cos']
        if self.profile:
            names += [f'profile_{j}' for j in range(self.profile_dim)]
        if self.episodic:
            names += [f'episodic_sem_{j}' for j in range(self.target_dim)]
            names.append('episodic_support')
        if self.identity:
            names += list(self.IDENTITY_NAMES)
        return names

    @property
    def compact_width(self):
        width = self.immediate_width + len(self.ema_horizons) * self.context_dim + self.context_dim + 1
        width += 2 if self.phase else 0
        width += self.profile_dim if self.profile else 0
        width = width + self.target_dim + 1 if self.episodic else width
        return width + (len(self.IDENTITY_NAMES) if self.identity else 0)

    def identity_values(self, tokens):
        """Bucket label of the standing token in each identity column.

        A mixed hash of the token a row stands after (splitmix64, one salt per column): the four
        labels together name the token among sixty-four to the fourth, and each label alone is close
        to a random half of the vocabulary. A linear map would not do: ``(token * s) % 64`` only ever
        reads the token modulo 64 and every column would name the same six bits.
        """
        codes = np.asarray(tokens, np.uint64).reshape(-1)
        mask = np.uint64(0xFFFFFFFFFFFFFFFF)
        out = np.empty((len(codes), len(self.IDENTITY_NAMES)), np.int64)
        for i in range(len(self.IDENTITY_NAMES)):
            salt = np.uint64((0x9E3779B97F4A7C15 + 0x51ED270B * i) & 0xFFFFFFFFFFFFFFFF)
            x = (codes + salt) & mask
            x = ((x + np.uint64(0x9E3779B97F4A7C15)) * np.uint64(0xBF58476D1CE4E5B9)) & mask
            x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & mask
            x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & mask
            x = x ^ (x >> np.uint64(31))
            out[:, i] = (x % np.uint64(self.IDENTITY_BUCKETS)).astype(np.int64)
        return out

    @property
    def view_slices(self):
        return dict(self._slices)

    def _segment_views(self, seg, with_follow=False):
        """Compute all causal view arrays on a single EOS-free segment (or ending with EOS)."""
        T = len(seg)
        d_x = self.context_dim
        d_a = self.anchor_dim
        L = self.target_dim
        ex = self.context_embeddings[seg]
        anchor = ex[:, :d_a]
        gs = self.salience[seg][:, None]
        w_ex = gs * ex

        # 1. Local exact keys & lag embeddings (with MAR masks for t < lag)
        s64 = seg.astype(np.int64)
        local_keys = [s64]
        lag_blocks = [ex]
        mask_cols = []
        V = self.vocabulary
        prev_key = s64
        for lag in range(1, self.max_local_order):
            blk = np.zeros_like(ex)
            msk = np.zeros((T, 1), np.float32)
            k_arr = np.full(T, -1, dtype=np.int64)
            if T > lag:
                blk[lag:] = ex[:-lag]
                msk[lag:, 0] = 1.0
                # Collision-free polynomial/SplitMix64 key for orders > 2 when V^3 > int64:
                if lag == 1 and V <= 1_000_000_000:
                    k_arr[1:] = s64[:-1] * V + s64[1:]
                elif lag == 2 and V <= 2_000_000:
                    k_arr[2:] = (s64[:-2] * V + s64[1:-1]) * V + s64[2:]
                else:
                    h_prev = _hash64(prev_key[lag - 1:-1], seed=lag * 131).astype(np.int64) & 0x3FFFFFFFFFFFFFFF
                    k_arr[lag:] = ((h_prev * 1000003) ^ s64[lag:]) & 0x7FFFFFFFFFFFFFFF
            prev_key = k_arr
            local_keys.append(k_arr)
            lag_blocks.append(blk)
            mask_cols.append(msk)
        local_x = np.hstack(lag_blocks + mask_cols) if mask_cols else ex

        # 2. Vectorized dyadic salience-weighted causal EMAs via IIR lfilter (zero Python loops!)
        ema_views = {}
        for h in self.ema_horizons:
            alpha = 1.0 / float(h)
            ema_arr = np.zeros_like(ex)
            if T > 1:
                num = lfilter([alpha], [1.0, -(1.0 - alpha)], w_ex[:-1], axis=0).astype(np.float32)
                den = lfilter([alpha], [1.0, -(1.0 - alpha)], gs[:-1], axis=0).astype(np.float32)
                ema_arr[1:] = num / np.maximum(den, 1e-6)
            ema_views[h] = np.hstack([ema_arr, anchor])

        # 3. Unbounded whole-prefix global view ("fino a tutto", h = inf)
        glob_arr = np.zeros_like(ex)
        if T > 1:
            wc = np.cumsum(gs[:-1], axis=0, dtype=np.float32)
            ec = np.cumsum(w_ex[:-1], axis=0, dtype=np.float32)
            glob_arr[1:] = ec / np.maximum(wc, 1e-6)
        log_pos = np.log1p(np.arange(T, dtype=np.float32))[:, None]
        global_x = np.hstack([glob_arr, anchor, log_pos])

        # 4. Memory of the document: a slice of every row is the cue of the pair of symbols just
        # seen. At t the record of the pair (w_{t-2}, w_{t-1}) is updated with the follower w_t, then
        # the cue of the pair (w_{t-1}, w_t) is the mean follower vector of its earlier occurrences
        # in this same document. Only the past is read: the row of position t is a function of
        # w_{0:t}, so the block and the streaming cursor compute the same row and the generation
        # can carry the memory along without ever seeing the future.
        ep_mu = np.zeros((T, L), np.float32)
        ep_sup = np.zeros(T, np.float32)
        if self.episodic and T >= 3:
            cue2 = {}
            cue1 = {}
            seg_list = seg.tolist()
            ey_seg = self.target_embeddings[seg]
            sal_seg = self.salience
            for t in range(1, T):
                pw, wt = seg_list[t - 1], seg_list[t]
                cey = ey_seg[t]
                if t >= 2:
                    w_prev2 = seg_list[t - 2]
                    if max(float(sal_seg[w_prev2]), float(sal_seg[pw])) > 0.12:
                        kp = (w_prev2, pw)
                        rec = cue2.get(kp)
                        if rec is None:
                            cue2[kp] = [1.0, cey.copy()]
                        else:
                            rec[0] += 1.0
                            rec[1] = rec[1] + cey
                if sal_seg[pw] > 0.55:
                    r1 = cue1.get(pw)
                    if r1 is None:
                        cue1[pw] = [1.0, cey.copy()]
                    else:
                        r1[0] += 1.0
                        r1[1] = r1[1] + cey
                hit2 = cue2.get((pw, wt)) if max(float(sal_seg[pw]), float(sal_seg[wt])) > 0.12 else None
                if hit2 is not None:
                    c2, u2 = hit2
                    ep_mu[t] = u2 / np.float32(c2 + 1.0)
                    ep_sup[t] = c2 * math.sqrt(float(sal_seg[pw]) * float(sal_seg[wt]))
                elif sal_seg[wt] > 0.55:
                    hit1 = cue1.get(wt)
                    if hit1 is not None:
                        c1, u1 = hit1
                        ep_mu[t] = u1 / np.float32(c1 + 2.0)
                        ep_sup[t] = 0.4 * c1 * float(sal_seg[wt])

        if self.episodic:
            # the cue is a direction bounded in norm (<= 1) and a support in [0, 1]: a Gaussian attribute
            norms = np.linalg.norm(ep_mu, axis=1, keepdims=True)
            ep_mu = (ep_mu / np.maximum(norms, 1e-6) * np.tanh(norms)).astype(np.float32)
            ep_sup = np.tanh(ep_sup)

        return dict(
            local_keys=local_keys,
            local_x=local_x,
            ema_views=ema_views,
            global_x=global_x,
            profile_x=self.profile_embeddings[seg] if self.profile else np.zeros((T, 0), np.float32),
            ep_mu=ep_mu,
            ep_support=ep_sup,
        )

    def extract_views(self, ids, include_sources=False):
        """Extract structured causal arrays across ``ids`` (splitting causally after ``eos``)."""
        ids = np.asarray(ids, np.int64).reshape(-1)
        T = len(ids)
        if not T:
            return dict(
                local_keys=[np.empty(0, np.int64) for _ in range(self.max_local_order)],
                local_x=np.zeros((0, self._slices['local'][1] - self._slices['local'][0]), np.float32),
                ema_views={h: np.zeros((0, self.context_dim + self.anchor_dim), np.float32) for h in self.ema_horizons},
                global_x=np.zeros((0, self.context_dim + self.anchor_dim + 1), np.float32),
                profile_x=np.zeros((0, self.profile_dim), np.float32),
                ep_mu=np.zeros((0, self.target_dim), np.float32),
                ep_support=np.zeros(0, np.float32),
            )
        if ids.min() < 0 or ids.max() >= self.vocabulary:
            raise ValueError('Token fuori vocabolario nella sequenza.')

        # Split right AFTER each EOS token so every new document starts with clean causal state.
        cuts = np.flatnonzero(ids == self.eos)
        bounds = []
        st = 0
        for c in cuts:
            bounds.append((st, int(c) + 1))
            st = int(c) + 1
        if st < T:
            bounds.append((st, T))

        if len(bounds) == 1:
            return self._segment_views(ids)

        parts = [self._segment_views(ids[a:b]) for a, b in bounds]
        merged = dict(
            local_keys=[np.concatenate([p['local_keys'][j] for p in parts]) for j in range(self.max_local_order)],
            local_x=np.vstack([p['local_x'] for p in parts]),
            ema_views={h: np.vstack([p['ema_views'][h] for p in parts]) for h in self.ema_horizons},
            global_x=np.vstack([p['global_x'] for p in parts]),
            profile_x=np.vstack([p['profile_x'] for p in parts]),
            ep_mu=np.vstack([p['ep_mu'] for p in parts]),
            ep_support=np.concatenate([p['ep_support'] for p in parts]),
        )
        return merged

    def _phase(self, log_position):
        # Where the position falls inside its segment of segments rows: the phase of the step.
        position = np.round(np.expm1(np.asarray(log_position, np.float32))).astype(np.int64)
        return ((position % self.segments) + 0.5) / float(self.segments)

    def compact_features_from_views(self, views, positions=None):
        """Build the non-redundant continuous predictor matrix ``X in R^{P x compact_width}`` for ``ConceptModel``."""
        lx = views['local_x']
        if not len(lx):
            return np.zeros((0, self.compact_width), np.float32)
        sl = slice(None) if positions is None else np.asarray(positions, np.int64)
        d_x = self.context_dim
        blocks = [lx[sl]]
        for h in self.ema_horizons:
            blocks.append(views['ema_views'][h][sl, :d_x])
        gx = views['global_x']
        blocks.append(gx[sl, :d_x])
        blocks.append(gx[sl, -1:])
        if self.phase:
            angle = 2*np.pi*self._phase(gx[sl, -1:])            # where the position falls in its segment
            blocks.append(np.hstack([np.sin(angle), np.cos(angle)]))
        if self.profile:                                        # the follower profile of the last token, E_y[w_t]
            blocks.append(views['profile_x'][sl])
        if self.episodic:                                       # the document's own cue memory, row by row
            blocks.append(views['ep_mu'][sl])
            blocks.append(views['ep_support'][sl][:, None])
        return np.hstack(blocks).astype(np.float32)

    def compact_row_from_snap(self, snap):
        """Build the single non-redundant continuous predictor row ``x in R^{compact_width}`` matching ``compact_features_from_views``."""
        d_x = self.context_dim
        parts = [snap['local_x']]
        for h in self.ema_horizons:
            parts.append(snap['ema_views'][h][:d_x])
        gx = snap['global_x']
        parts.append(gx[:d_x])
        parts.append(gx[-1:])
        if self.phase:
            angle = float(2*np.pi*self._phase(np.array([[gx[-1]]], np.float32))[0, 0])
            parts.append(np.array([np.sin(angle), np.cos(angle)], np.float32))
        if self.profile:
            parts.append(snap['profile_x'])
        if self.episodic:
            parts.append(snap['ep_mu'])
            parts.append(np.array([snap['ep_support']], np.float32))
        return np.concatenate(parts).astype(np.float32)

    def discrete_keys_from_views(self, views, positions=None):
        """Convert causal predecessor ``local_keys`` into ``uint64`` codes (``0`` when absent, ``>= 1`` when present) for ``Table``."""
        sl = slice(None) if positions is None else np.asarray(positions, np.int64)
        out = []
        for k_arr in views['local_keys']:
            sub = k_arr[sl]
            codes = np.zeros(len(sub), dtype=np.uint64)
            valid = sub >= 0
            if valid.any():
                codes[valid] = sub[valid].astype(np.uint64) + np.uint64(1)
            out.append(codes)
        return out

    def discrete_keys_from_snap(self, snap):
        """Convert streaming ``snap['local_keys']`` into ``uint64`` codes (``0`` when absent, ``>= 1`` when present)."""
        return [np.uint64(int(k) + 1) if int(k) >= 0 else np.uint64(0) for k in snap['local_keys']]

    def features_document(self, ids, positions=None):
        """Return causal multi-view tabular feature rows ``X in R^{P x width}`` for ``positions``."""
        ids = np.asarray(ids, np.int64).reshape(-1)
        T = len(ids)
        if not T:
            return np.zeros((0, self.width), np.float32)
        pos = np.arange(T, dtype=np.int64) if positions is None else np.asarray(positions, np.int64)
        pos = pos[(pos >= 0) & (pos < T)]
        if not len(pos):
            return np.zeros((0, self.width), np.float32)
        views = self.extract_views(ids)
        blocks = [views['local_x'][pos]]
        for h in self.ema_horizons:
            blocks.append(views['ema_views'][h][pos])
        blocks.append(views['global_x'][pos])
        if self.episodic:
            blocks.append(views['ep_mu'][pos])
            blocks.append(views['ep_support'][pos][:, None])
        return np.hstack(blocks).astype(np.float32)

    def encode(self, ids, position=None):
        ids = np.asarray(ids, np.int64).reshape(-1)
        if not len(ids):
            return np.zeros(self.width, np.float32)
        at = len(ids) - 1 if position is None else int(position)
        rows = self.features_document(ids, [at])
        return rows[0] if len(rows) else np.zeros(self.width, np.float32)

    def encode_table(self, ids, include_target=True):
        """Encode ``ids`` of any length ``T >= 2`` into ``(T - 1)`` rows whose last ``L`` columns are ``E_y[w_{t+1}]``."""
        ids = np.asarray(ids, np.int64).reshape(-1)
        if len(ids) < 2:
            cols = self.width + (self.target_dim if include_target else 0)
            return np.zeros((0, cols), np.float32)
        X = self.features_document(ids, positions=np.arange(len(ids) - 1, dtype=np.int64))
        if not include_target:
            return X
        Y = self.target_embeddings[ids[1:]]
        return np.hstack([X, Y]).astype(np.float32)

    def encode_sequence_frame(self, ids, include_target=True):
        """Return a ``pandas.DataFrame`` with one row per position and the last ``L`` columns equal to ``Y_t``."""
        mat = self.encode_table(ids, include_target=include_target)
        cols = self.table_columns if include_target else self.feature_names
        return pd.DataFrame(mat, columns=cols)

    def initial_state(self):
        return dict(
            history=[],
            ema_num={h: np.zeros(self.context_dim, np.float64) for h in self.ema_horizons},
            ema_den={h: 0.0 for h in self.ema_horizons},
            glob_num=np.zeros(self.context_dim, np.float64),
            glob_den=0.0,
            pos_in_doc=0,
            cue2={},
            cue1={},
        )

    def step_views(self, state, token, record=True):
        """Advance causal streaming state by one ``token`` in ``O(1)`` time and return structured view snapshot.

        With ``record=False`` the step neither copies nor extends the memory of the document:
        a symbol produced by the model updates the continuous state only, so the cost of the step stays
        independent of the document length (the memory is read, never duplicated).
        """
        token = int(token)
        if token < 0 or token >= self.vocabulary:
            raise ValueError('Token fuori vocabolario nello stato streaming.')

        hist = list(state['history'])
        ema_num = {h: v.copy() for h, v in state['ema_num'].items()}
        ema_den = dict(state['ema_den'])
        glob_num = state['glob_num'].copy()
        glob_den = float(state['glob_den'])
        pos = int(state['pos_in_doc'])
        if record:
            cue2 = {k: [v[0], v[1].copy()] for k, v in state['cue2'].items()}
            cue1 = {k: [v[0], v[1].copy()] for k, v in state['cue1'].items()}
        else:
            cue2, cue1 = state['cue2'], state['cue1']

        ex_t = self.context_embeddings[token]
        anchor = ex_t[:self.anchor_dim]
        ey_t = self.target_embeddings[token]
        g_t = float(self.salience[token])

        # The memory of the document records the follower of the pair just completed, as in the block.
        if record and self.episodic and len(hist) >= 1:
            pw = hist[-1]
            if len(hist) >= 2:
                w_prev2 = hist[-2]
                if max(float(self.salience[w_prev2]), float(self.salience[pw])) > 0.12:
                    kp = (w_prev2, pw)
                    rec = cue2.get(kp)
                    if rec is None:
                        cue2[kp] = [1.0, ey_t.copy()]
                    else:
                        rec[0] += 1.0
                        rec[1] = rec[1] + ey_t
            if float(self.salience[pw]) > 0.55:
                r1 = cue1.get(pw)
                if r1 is None:
                    cue1[pw] = [1.0, ey_t.copy()]
                else:
                    r1[0] += 1.0
                    r1[1] = r1[1] + ey_t

        hist.append(token)
        V = self.vocabulary
        local_keys = [token]
        lag_blocks = [ex_t]
        masks = []
        prev_k = token
        for lag in range(1, self.max_local_order):
            if len(hist) > lag:
                lag_tok = hist[-1 - lag]
                lag_blocks.append(self.context_embeddings[lag_tok])
                masks.append(np.float32(1.0))
                if lag == 1 and V <= 1_000_000_000:
                    k_val = int(hist[-2]) * V + token
                elif lag == 2 and V <= 2_000_000:
                    k_val = (int(hist[-3]) * V + int(hist[-2])) * V + token
                else:
                    h_p = int(_hash64(np.array([prev_k], np.int64), seed=lag * 131)[0]) & 0x3FFFFFFFFFFFFFFF
                    k_val = ((h_p * 1000003) ^ token) & 0x7FFFFFFFFFFFFFFF
            else:
                lag_blocks.append(np.zeros(self.context_dim, np.float32))
                masks.append(np.float32(0.0))
                k_val = -1
            prev_k = k_val
            local_keys.append(k_val)

        local_x = np.concatenate(lag_blocks + ([np.asarray(masks, np.float32)] if masks else [])).astype(np.float32)

        ema_views = {}
        for h in self.ema_horizons:
            cur_ema = (ema_num[h] / max(ema_den[h], 1e-6)).astype(np.float32) if pos > 0 else np.zeros(self.context_dim, np.float32)
            ema_views[h] = np.concatenate([cur_ema, anchor]).astype(np.float32)

        glob_vec = (glob_num / max(glob_den, 1e-6)).astype(np.float32) if pos > 0 else np.zeros(self.context_dim, np.float32)
        global_x = np.concatenate([glob_vec, anchor, np.array([math.log1p(pos)], np.float32)]).astype(np.float32)

        ep_mu = np.zeros(self.target_dim, np.float32)
        ep_sup = np.float32(0.0)
        if self.episodic and len(hist) >= 2:
            pw = hist[-2]                                   # the symbol before the one just read
            hit2 = cue2.get((pw, token)) if max(float(self.salience[pw]), g_t) > 0.12 else None
            if hit2 is not None:
                c2, u2 = hit2
                ep_mu = (u2 / np.float32(c2 + 1.0)).astype(np.float32)
                ep_sup = np.float32(c2 * math.sqrt(float(self.salience[pw]) * g_t))
            elif g_t > 0.55:
                hit1 = cue1.get(token)
                if hit1 is not None:
                    c1, u1 = hit1
                    ep_mu = (u1 / np.float32(c1 + 2.0)).astype(np.float32)
                    ep_sup = np.float32(0.4 * c1 * g_t)

        # Advance prefix accumulators for t + 1 (or reset if current token is EOS!)
        if token == self.eos:
            next_state = self.initial_state()
        else:
            w_ex = g_t * ex_t.astype(np.float64)
            for h in self.ema_horizons:
                alpha = 1.0 / float(h)
                ema_num[h] = (1.0 - alpha) * ema_num[h] + alpha * w_ex
                ema_den[h] = (1.0 - alpha) * ema_den[h] + alpha * g_t
            glob_num = glob_num + w_ex
            glob_den = glob_den + g_t
            next_state = dict(
                history=hist[-self.max_local_order:],
                ema_num=ema_num,
                ema_den=ema_den,
                glob_num=glob_num,
                glob_den=glob_den,
                pos_in_doc=pos + 1,
                cue2=cue2,
                cue1=cue1,
            )

        if self.episodic:
            norms = float(np.linalg.norm(ep_mu))
            ep_mu = (ep_mu / max(norms, 1e-6) * np.tanh(norms)).astype(np.float32)
            ep_sup = float(np.tanh(ep_sup))
        snap = dict(
            local_keys=local_keys,
            local_x=local_x,
            ema_views=ema_views,
            global_x=global_x,
            profile_x=self.profile_embeddings[token] if self.profile else np.zeros(0, np.float32),
            ep_mu=ep_mu,
            ep_support=float(ep_sup),
        )
        return snap, next_state

    def step(self, state, token):
        """Advance causal state by one ``token`` and return ``(flat_feature_row, next_state)``."""
        snap, next_state = self.step_views(state, token)
        parts = [snap['local_x']]
        for h in self.ema_horizons:
            parts.append(snap['ema_views'][h])
        parts.append(snap['global_x'])
        if self.episodic:
            parts.append(snap['ep_mu'])
            parts.append(np.array([snap['ep_support']], np.float32))
        return np.concatenate(parts).astype(np.float32), next_state


CausalTabularTextEncoder = MultiViewTabularEncoder


class TextFeatureEncoder:
    """Turn variable-length token sequences into fixed-length tabular rows.

    ``embeddings`` and ``groups`` are the assets of the latest ``UnifiedConceptLM`` checkpoint:
    the token embeddings give the segment/global content, the groups give the lexical counts.
    When ``model`` is supplied, its encoder and concept levels are used as a feature extractor:
    every segment receives the mean local state and, if ``segment_concepts`` is true, the mean
    responsibilities of each concept level; the row also receives their global means.
    """

    def __init__(self, vocabulary, groups=None, embeddings=None, segments=16,
                 token_bins=512, ngram_bins=512, ngram_orders=(1, 2, 3), seed=0,
                 model=None, segment_concepts=True, eos=0, ngram_vocab=None, segment_tokens=True,
                 segment_vocab=None):
        self.vocabulary = int(vocabulary)
        self.eos = int(eos)
        self.groups = None if groups is None else np.asarray(groups, np.int64)
        self.embeddings = None if embeddings is None else np.asarray(embeddings, np.float32)
        self.segments = max(0, int(segments))
        self.token_bins = max(0, int(token_bins))
        self.ngram_bins = max(0, int(ngram_bins))
        self.ngram_orders = tuple(sorted({int(o) for o in ngram_orders if int(o) > 0}))
        self.ngram_vocab = None if ngram_vocab is None else {
            tuple(int(t) for t in gram): i for i, gram in enumerate(ngram_vocab)}
        self.ngram_width = len(self.ngram_vocab) if self.ngram_vocab is not None else self.ngram_bins
        self.segment_vocab = None if segment_vocab is None else \
            np.asarray(sorted({int(t) for t in segment_vocab}), np.int64)
        self.segment_tokens = bool(segment_tokens)
        self.segment_width = (len(self.segment_vocab) if self.segment_vocab is not None
                              else (self.token_bins if self.segment_tokens else 0))
        self.seed = int(seed)
        self.model = model
        self.segment_concepts = bool(segment_concepts)
        self.embed_dim = int(self.embeddings.shape[1]) if self.embeddings is not None else 0
        self.state_dim = int(model.encoder.dim) if model is not None and model.encoder is not None else 0
        self.concept_dims = self._concept_dims()
        self._names = self._feature_names()

    @classmethod
    def from_model(cls, model, **kwargs):
        """Use a trained ``UnifiedConceptLM`` as the source of embeddings, groups and local state."""
        encoder = getattr(model, 'encoder', None)
        embeddings = None if encoder is None else encoder.embeddings
        return cls(getattr(model, 'vocabulary', 0), groups=getattr(model, 'groups', None),
                   embeddings=embeddings, model=model, eos=getattr(model, 'eos', 0), **kwargs)

    def _concept_dims(self):
        if self.model is None:
            return []
        return [int(lvl.k) for lvl in (getattr(self.model, 'levels', ()) or ())]

    def _feature_names(self):
        names = [f'token_{i}' for i in range(self.token_bins)]
        if self.groups is not None:
            names += [f'group_{i}' for i in range(int(self.groups.max()) + 1 if len(self.groups) else 0)]
        names += [f'ngram_{i}' for i in range(self.ngram_width)]
        if self.segments and (self.segment_width or self.embed_dim or self.state_dim or self.concept_dims):
            width = (self.segment_width + self.embed_dim + self.state_dim
                     + (sum(self.concept_dims) if self.segment_concepts else 0))
            names += [f'segment_{s}_{j}' for s in range(self.segments) for j in range(width)]
        names += [f'global_embed_{i}' for i in range(self.embed_dim)]
        names += [f'global_state_{i}' for i in range(self.state_dim)]
        names += [f'global_concept_{j}' for j in range(sum(self.concept_dims))]
        names += ['log_length', 'unique_fraction', 'entropy', 'eos_fraction']
        return names

    @property
    def feature_names(self):
        return list(self._names)

    @property
    def width(self):
        return len(self._names)

    def _token_counts(self, ids):
        n = max(len(ids), 1)
        if self.token_bins <= 0:
            return np.zeros(0, np.float64)
        if self.vocabulary <= self.token_bins:
            out = np.bincount(ids, minlength=self.vocabulary).astype(np.float64)
            if len(out) < self.token_bins:
                out = np.r_[out, np.zeros(self.token_bins - len(out))]
            return out[:self.token_bins] / n
        out = np.zeros(self.token_bins, np.float64)
        np.add.at(out, _hash64(ids, self.seed) % np.uint64(self.token_bins), 1.0)
        return out / n

    def _group_counts(self, ids):
        if self.groups is None or not len(self.groups):
            return np.zeros(0, np.float64)
        n_groups = int(self.groups.max()) + 1
        return np.bincount(self.groups[ids], minlength=n_groups).astype(np.float64) / max(len(ids), 1)

    def _ngram_counts(self, ids):
        if not self.ngram_orders or (self.ngram_vocab is None and self.ngram_bins <= 0):
            return np.zeros(0, np.float64)
        if self.ngram_vocab is not None:
            out = np.zeros(len(self.ngram_vocab), np.float64)
            total = 0
            for order in self.ngram_orders:
                if len(ids) < order:
                    continue
                for i in range(len(ids) - order + 1):
                    j = self.ngram_vocab.get(tuple(int(t) for t in ids[i:i + order]))
                    if j is not None:
                        out[j] += 1.0
                total += len(ids) - order + 1
            return out / max(total, 1)
        out = np.zeros(self.ngram_bins, np.float64)
        total = 0
        for order in self.ngram_orders:
            if len(ids) < order:
                continue
            h = np.zeros(len(ids) - order + 1, np.uint64)
            for j in range(order):
                h = h * np.uint64(1000003) + np.asarray(ids[j:len(ids) - order + 1 + j], np.uint64)
            np.add.at(out, h % np.uint64(self.ngram_bins), 1.0)
            total += len(h)
        return out / max(total, 1)

    def _segment_bounds(self, ids):
        if self.segments <= 0 or not len(ids):
            return []
        chunks = np.array_split(ids, min(self.segments, len(ids)))
        return [np.asarray(chunk, np.int64) for chunk in chunks] + \
               [np.empty(0, np.int64) for _ in range(self.segments - len(chunks))]

    def _segment_feature(self, seg):
        if self.segment_vocab is not None:
            counts = np.bincount(seg, minlength=max(self.vocabulary, 1)).astype(np.float64)
            tokens = counts[self.segment_vocab] / max(len(seg), 1)
        elif self.segment_tokens and self.token_bins:
            tokens = self._token_counts(seg)
        else:
            tokens = np.zeros(0, np.float64)
        embed = (self.embeddings[seg].mean(axis=0).astype(np.float64)
                 if self.embed_dim and len(seg) else np.zeros(self.embed_dim, np.float64))
        state = np.zeros(self.state_dim, np.float64)
        resp = np.zeros(sum(self.concept_dims), np.float64)
        if self.model is not None and self.model.encoder is not None and len(seg):
            x = self.model.encoder.encode_document(seg, normalize=True)
            if len(x):
                state = x.mean(axis=0).astype(np.float64)
                levels = getattr(self.model, 'levels', ()) or ()
                if levels:
                    cur, pieces = x, []
                    for lvl in levels:
                        t = lvl.route_context(cur)
                        pieces.append(t.mean(axis=0))
                        cur, _ = lvl.residual(cur, t=t)
                    if pieces:
                        resp = np.concatenate(pieces).astype(np.float64)
        return tokens, embed, state, resp

    def _global_from_segments(self, ids, chunks, segment_data):
        if self.embed_dim:
            global_embed = (self.embeddings[ids].mean(axis=0).astype(np.float64)
                            if len(ids) else np.zeros(self.embed_dim, np.float64))
        else:
            global_embed = np.zeros(0, np.float64)
        if not segment_data:
            return global_embed, np.zeros(self.state_dim, np.float64), np.zeros(sum(self.concept_dims), np.float64)
        lengths = np.asarray([len(c) for c in chunks], np.float64)
        total = max(float(lengths.sum()), 1.0)
        states = np.stack([d[2] for d in segment_data], axis=0)
        resps = np.stack([d[3] for d in segment_data], axis=0)
        return global_embed, (states * lengths[:, None]).sum(axis=0) / total, \
            (resps * lengths[:, None]).sum(axis=0) / total

    def encode(self, ids):
        ids = np.asarray(ids, np.int64)
        if len(ids) and (ids.min() < 0 or ids.max() >= self.vocabulary):
            raise ValueError('Token fuori vocabolario nella sequenza.')
        chunks = self._segment_bounds(ids)
        segment_data = [self._segment_feature(seg) for seg in chunks]
        parts = [self._token_counts(ids), self._group_counts(ids), self._ngram_counts(ids)]
        if self.segments and (self.segment_width or self.embed_dim or self.state_dim or self.concept_dims):
            for tokens, embed, state, resp in segment_data:
                if self.segment_width:
                    parts.append(tokens)
                parts.append(embed)
                parts.append(state)
                if self.segment_concepts:
                    parts.append(resp)
        global_embed, global_state, global_concept = self._global_from_segments(ids, chunks, segment_data)
        parts += [global_embed, global_state, global_concept]
        counts = np.bincount(ids, minlength=max(self.vocabulary, 1)).astype(np.float64) if len(ids) else np.zeros(0)
        stats = np.array([
            np.log1p(len(ids)),
            len(np.unique(ids)) / max(len(ids), 1),
            _entropy(counts),
            float((ids == self.eos).mean()) if len(ids) else 0.0,
        ], np.float64)
        parts.append(stats)
        return np.concatenate(parts).astype(np.float32)

    def encode_frame(self, sequences, labels=None):
        rows = [self.encode(seq) for seq in sequences]
        frame = pd.DataFrame(np.vstack(rows) if rows else np.zeros((0, self.width), np.float32),
                             columns=self.feature_names)
        if labels is not None:
            frame['y'] = list(labels)
        return frame


class TextTabularClassifier:
    """Learn ``p(y | row)`` with the tabular concept model on top of :class:`TextFeatureEncoder`."""

    def __init__(self, encoder, max_concepts=64, seed=0, **options):
        self.encoder = encoder
        clean = dict(max_concepts=int(max_concepts), seed=int(seed), covariance=True,
                     covariance_attributes=int(options.pop('covariance_attributes', 128)),
                     rows_per_concept=int(options.pop('rows_per_concept', 4)),
                     judged_rows=int(options.pop('judged_rows', 1000)),
                     restart_rows=int(options.pop('restart_rows', 1000)),
                     shared_start=int(options.pop('shared_start', 128)),
                     refine_rows=int(options.pop('refine_rows', 2000)),
                     chunk_rows=int(options.pop('chunk_rows', 2000)))
        clean.update(options)
        self.model = ConceptModel(**clean)
        self.classes_ = []

    def fit(self, sequences, labels):
        self.model.fit(self.encoder.encode_frame(sequences, labels), ['y'])
        self.classes_ = list(self.model.encoder.categories.get('y', []))
        return self

    def predict_proba(self, sequences):
        frame = self.encoder.encode_frame(sequences)
        return self.model.predict_proba(frame, 'y')

    def predict(self, sequences):
        probability, classes = self.predict_proba(sequences)
        return np.asarray(classes)[probability.argmax(1)]


class WindowFeatureEncoder:
    """Causal prefix row for next-token prediction.

    The features at position ``i`` use only ``ids[:i+1]`` and predict ``ids[i+1]``: the same
    text-to-tabular row as :class:`TextFeatureEncoder`, but computed on the prefix and with a
    ``step`` state so the unified model can use it per position.
    """

    def __init__(self, vocabulary, groups=None, token_vocab=None, group_vocab=None,
                 ngram_vocab=None, segments=32, segment_token_vocab=None,
                 segment_group_vocab=None, eos=0, window=1_048_576):
        self.vocabulary = int(vocabulary)
        self.eos = int(eos)
        self.groups = None if groups is None else np.asarray(groups, np.int64)
        default_tokens = range(min(self.vocabulary, 128))
        self.token_vocab = np.asarray(sorted({int(t) for t in (token_vocab if token_vocab is not None
                                                               else default_tokens)}), np.int64)
        self.n_groups = int(self.groups.max()) + 1 if self.groups is not None and len(self.groups) else 0
        self.group_vocab = (np.arange(self.n_groups, dtype=np.int64) if self.groups is not None
                            and group_vocab is None else np.asarray(sorted({int(g) for g in (group_vocab or ())}), np.int64))
        self.ngram_vocab = [] if ngram_vocab is None else [tuple(int(t) for t in gram) for gram in ngram_vocab]
        self.segments = max(1, int(segments))
        self.segment_token_vocab = np.asarray(sorted({int(t) for t in (segment_token_vocab
                                                                       if segment_token_vocab is not None
                                                                       else self.token_vocab[:16])}), np.int64)
        self.segment_group_vocab = np.asarray(sorted({int(g) for g in (segment_group_vocab
                                                                       if segment_group_vocab is not None
                                                                       else self.group_vocab[:16])}), np.int64)
        self.window = max(1, int(window))
        self._names = self._feature_names()

    def _feature_names(self):
        names = [f'token_{i}' for i in range(len(self.token_vocab))]
        names += [f'group_{i}' for i in range(len(self.group_vocab))]
        names += [f'ngram_{i}' for i in range(len(self.ngram_vocab))]
        names += [f'segment_{i}' for i in range(self.segments)]
        names += [f'segment_token_{i}' for i in range(len(self.segment_token_vocab))]
        names += [f'segment_group_{i}' for i in range(len(self.segment_group_vocab))]
        names += ['segment_length', 'log_length', 'unique_fraction', 'entropy', 'eos_fraction']
        return names

    @property
    def feature_names(self):
        return list(self._names)

    @property
    def width(self):
        return len(self._names)

    def _ngram_matches(self, ids):
        T = len(ids)
        out = np.zeros((T, len(self.ngram_vocab)), np.float64)
        for k, gram in enumerate(self.ngram_vocab):
            order = len(gram)
            if order == 0 or order > T:
                continue
            match = np.ones(T - order + 1, bool)
            for j, tok in enumerate(gram):
                match &= (ids[j:T - order + 1 + j] == tok)
            out[order - 1:, k] = match
        return out

    def _row(self, token_counts, group_counts, ngram_counts, seg_index, seg_token, seg_group,
             seg_len, position, unique, eos_count):
        n = max(position, 1)
        token = token_counts / n
        group = group_counts / n
        ngram = ngram_counts / n
        onehot = np.zeros(self.segments, np.float64)
        onehot[int(seg_index)] = 1.0
        seg_n = max(seg_len, 1)
        seg_t = seg_token / seg_n
        seg_g = seg_group / seg_n
        seg_fraction = np.array([min(seg_len / max(self.window / self.segments, 1.0), 1.0)], np.float64)
        p = group_counts / n
        p = p[p > 0]
        entropy = float(-(p * np.log(p)).sum()) if len(p) else 0.0
        stats = np.array([np.log1p(position), unique / n, entropy, eos_count / n], np.float64)
        return np.concatenate([token, group, ngram, onehot, seg_t, seg_g, seg_fraction, stats]).astype(np.float32)

    def features_document(self, ids, positions=None):
        ids = np.asarray(ids, np.int64)
        T = len(ids)
        if not T:
            return np.zeros((0, self.width), np.float32)
        every = np.arange(T, dtype=np.int64)
        positions = every if positions is None else np.asarray(positions, np.int64)
        positions = positions[(positions >= 0) & (positions < T)]
        if not len(positions):
            return np.zeros((0, self.width), np.float32)
        token_cum = np.cumsum(ids[:, None] == self.token_vocab[None, :], axis=0, dtype=np.float64)
        if self.groups is not None and len(self.group_vocab):
            gids = self.groups[ids]
            group_cum = np.cumsum(gids[:, None] == self.group_vocab[None, :], axis=0, dtype=np.float64)
        else:
            group_cum = np.zeros((T, len(self.group_vocab)), np.float64)
        ngram_cum = np.cumsum(self._ngram_matches(ids), axis=0)
        seg_index_all = np.minimum((every * self.segments) // self.window, self.segments - 1)
        change = np.r_[True, seg_index_all[1:] != seg_index_all[:-1]]
        starts_all = np.maximum.accumulate(np.where(change, every, 0))
        seg_index = seg_index_all[positions]
        starts = starts_all[positions]
        seg_len = positions - starts + 1
        prev_t = np.where((starts > 0)[:, None], token_cum[np.maximum(starts - 1, 0)], 0.0)
        seg_token = token_cum[positions, :len(self.segment_token_vocab)] - prev_t[:, :len(self.segment_token_vocab)]
        if group_cum.shape[1]:
            prev_g = np.where((starts > 0)[:, None], group_cum[np.maximum(starts - 1, 0)], 0.0)
            seg_group = group_cum[positions, :len(self.segment_group_vocab)] - prev_g[:, :len(self.segment_group_vocab)]
        else:
            seg_group = np.zeros((len(positions), 0), np.float64)
        seen, unique_all = set(), np.zeros(T)
        for i, tok in enumerate(ids):
            seen.add(int(tok))
            unique_all[i] = len(seen)
        eos_cum = np.cumsum(ids == self.eos)
        rows = [self._row(token_cum[i], group_cum[i], ngram_cum[i], seg_index[j], seg_token[j],
                          seg_group[j], seg_len[j], int(i) + 1, unique_all[i], eos_cum[i])
                for j, i in enumerate(positions)]
        return np.vstack(rows).astype(np.float32)

    def initial_state(self):
        return dict(tokens=np.zeros(len(self.token_vocab), np.float64),
                    groups=np.zeros(len(self.group_vocab), np.float64),
                    ngrams=np.zeros(len(self.ngram_vocab), np.float64),
                    seg_tokens=np.zeros(len(self.segment_token_vocab), np.float64),
                    seg_groups=np.zeros(len(self.segment_group_vocab), np.float64),
                    segment=0, seg_len=0, position=0, history=[], seen=set(), eos_count=0)

    def step(self, state, token):
        token = int(token)
        state = dict(state, tokens=state['tokens'].copy(), groups=state['groups'].copy(),
                     ngrams=state['ngrams'].copy(), seg_tokens=state['seg_tokens'].copy(),
                     seg_groups=state['seg_groups'].copy(), history=list(state['history']),
                     seen=set(state['seen']))
        state['position'] += 1
        pos = state['position']
        loc = np.flatnonzero(self.token_vocab == token)
        if len(loc):
            state['tokens'][loc[0]] += 1.0
        if self.groups is not None and len(self.group_vocab):
            g = int(self.groups[token])
            loc = np.flatnonzero(self.group_vocab == g)
            if len(loc):
                state['groups'][loc[0]] += 1.0
        order = max((len(g) for g in self.ngram_vocab), default=0)
        state['history'].append(token)
        for k, gram in enumerate(self.ngram_vocab):
            if len(gram) and len(state['history']) >= len(gram) and tuple(state['history'][-len(gram):]) == gram:
                state['ngrams'][k] += 1.0
        if order:
            state['history'] = state['history'][-max(order - 1, 1):]
        new_segment = min(((pos - 1) * self.segments) // self.window, self.segments - 1)
        if new_segment != state['segment']:
            state['segment'], state['seg_len'] = new_segment, 0
            state['seg_tokens'][:] = 0.0
            state['seg_groups'][:] = 0.0
        state['seg_len'] += 1
        loc = np.flatnonzero(self.segment_token_vocab == token)
        if len(loc):
            state['seg_tokens'][loc[0]] += 1.0
        if self.groups is not None and len(self.segment_group_vocab):
            g = int(self.groups[token])
            loc = np.flatnonzero(self.segment_group_vocab == g)
            if len(loc):
                state['seg_groups'][loc[0]] += 1.0
        state['seen'].add(token)
        if token == self.eos:
            state['eos_count'] += 1
        row = self._row(state['tokens'], state['groups'], state['ngrams'], state['segment'],
                        state['seg_tokens'], state['seg_groups'], state['seg_len'], pos,
                        len(state['seen']), state['eos_count'])
        return row, state

    def encode(self, ids, position=None):
        if not len(ids):
            return np.zeros(self.width, np.float32)
        rows = self.features_document(ids, None if position is None else [position])
        return rows[-1] if len(rows) else np.zeros(self.width, np.float32)

    def encode_frame(self, sequences, labels=None):
        rows = [self.encode(seq) for seq in sequences]
        frame = pd.DataFrame(np.vstack(rows) if rows else np.zeros((0, self.width), np.float32),
                             columns=self.feature_names)
        if labels is not None:
            frame['y'] = list(labels)
        return frame
