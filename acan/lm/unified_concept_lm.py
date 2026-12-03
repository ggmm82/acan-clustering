"""Unified Concept Language Model: tabular concept algebra with autonomous receptive & structural morphogenesis.

Unifies the tabular core (acan/core/concepts.py, acan/core/conditional.py) and generative
language pipeline in pure NumPy without manual context windows, fixed temporal decays, QKV attention,
raw n-gram lookup bloat, or global K -> 2K tournament races:

1. Autonomous causal context encoder (``ContextEncoder``): starts with zero temporal EMA traces
   (``decays=()``) and minimal immediate context (``lag_offsets=(0,)``), discovering from data how
   many local lag positions and how many continuous temporal summary scales (EMAs) are needed, how
   persistent each scale must be, and pruning redundant channels by exact exponential-family
   marginalization.
2. Target-weighted Natural-EM (``ConceptLevel``): maintains additive sufficient statistics over
   BOTH context x_t and next token y_t (C, Ux, Qx, Uy, Qy, Ng, plus Nv for V <= 4096 or compact
   top-B sparse followers Sv for V > 4096), updated exclusively via ``natural_em_step`` /
   ``natural_em_parameters`` from ``concept_algebra``.
3. Strict separation between temporal summary memory (EMAs) and associative episodic retrieval:
   EMAs summarize discourse state for concept routing, whereas episodic memory indexes specific salient
   events in an exact per-document cue table (cue span -> follower, EMA-free and invariant to temporal
   distance) mixed against the concept readout (``remember=False`` during autoregressive generation).
4. Selective local morphogenesis: co-evolves local context lags, temporal EMA scales, concept
   splits (conserving 100% of multi-step corpus history), redundancy merges, and residual depth
   whenever paired held-out NLL improves by > 1 SE.
5. Full queue, introspection, and export interface (``add``, ``judge``, ``prepare_warm_start``,
   ``logp``, ``prediction_cursor``, ``generate``, ``describe``, ``graph``, ``explain``,
   ``race_measures``, ``footprint``, ``arrays``, ``from_arrays``).
"""
from __future__ import annotations

import json
import math
import time
from types import SimpleNamespace

import numpy as np

from acan.concept_algebra import (
    KAPPA_GRID,
    categorical_reading,
    centre_variance,
    natural_em_parameters,
    natural_em_step,
)

VERSION = 4
EPS = 1e-12
# A split or a new level must lower the paired held-out NLL by at least this much (in nat): the 1-SE
# rule alone accepts ~1e-4 gains that do not generalize. The live dialogue queue also accepted splits
# at ~1.8e-3/2.5e-3, reached 611 concepts by step 22 and diverged (train 4.48 vs val 5.63), so
# structural growth needs a material margin on top of the paired test. Receptive channels keep their
# own 1e-3/SE gate below.
MIN_STRUCTURAL_GAIN = 3e-3
# Associative episodic memory: exact per-document cue recurrence over these span lengths. No EMA, no distance decay.
EPISODIC_ORDERS = (1, 2, 3)
EPISODIC_MIX_GRID = (0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9)
INV_SCALE_GRID = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
GROUP_KAPPA_GRID = (0.125, 0.5, 1.0, 2.0, 8.0, 32.0)
LEVEL_MIX_GRID = (0.0, 0.15, 0.35, 0.65, 1.0)
TOKEN_KAPPA_GRID = KAPPA_GRID + (512.0, 1024.0, 2048.0)


def _softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(e.sum(axis=axis, keepdims=True), 1e-300)


def _canonical_columns(vecs):
    """Fix eigenvector column signs deterministically across BLAS/LAPACK implementations."""
    vecs = vecs.copy()
    for j in range(vecs.shape[1]):
        col = vecs[:, j]
        piv = int(np.argmax(np.abs(col)))
        if col[piv] < 0.0:
            vecs[:, j] = -col
    return vecs


def _paired_better(new_lp, old_lp):
    """True when ``new_lp`` beats ``old_lp`` by more than one standard error of the paired gain."""
    diff = np.asarray(new_lp, np.float64) - np.asarray(old_lp, np.float64)
    if len(diff) <= 1:
        return bool(len(diff) == 1 and diff[0] > 0.0)
    se = diff.std(ddof=1) / math.sqrt(len(diff) - 1)
    return bool(diff.mean() > se + 1e-12)


def _split_documents(ids, eos, longest=None):
    """Split a flat token stream on ``eos``, prepending ``eos`` to every document."""
    ids = np.asarray(ids, np.int64)
    if not len(ids):
        return []
    cuts = np.flatnonzero(ids == eos) + 1
    raw = np.split(ids, cuts)
    docs = [np.r_[eos, doc] for doc in raw if len(doc) >= 1]
    if longest is not None and longest > 2:
        chunked = []
        for doc in docs:
            if len(doc) <= longest:
                chunked.append(doc)
            else:
                for start in range(0, len(doc) - 1, longest - 1):
                    seg = doc[start:start + longest]
                    if len(seg) >= 2:
                        chunked.append(seg)
        return chunked
    return docs


def _cap_validation_docs(docs, max_tokens=8192):
    """Take held-out documents up to ``max_tokens`` so 1-SE tests stay fast and low-variance."""
    kept, total = [], 0
    for doc in docs:
        if len(doc) < 2:
            continue
        kept.append(doc)
        total += len(doc) - 1
        if total >= max_tokens and len(kept) >= 8:
            break
    return kept


def _frequency_groups(freq, max_groups=None):
    size = max(1, int(math.ceil(len(freq) / max_groups))) if max_groups else max(1, int(math.ceil(math.sqrt(len(freq)))))
    rank = np.empty(len(freq), np.int64)
    rank[np.argsort(-freq, kind='stable')] = np.arange(len(freq))
    return rank // size


def _split_large_groups(classes, freq, limit):
    group = np.zeros(len(classes), np.int64)
    gid = 0
    for k in np.unique(classes):
        members = np.flatnonzero(classes == k)
        members = members[np.argsort(-freq[members], kind='stable')]
        for start in range(0, len(members), limit):
            group[members[start:start + limit]] = gid
            gid += 1
    return group


def _token_salience_gates(unigram, eos=None):
    """Information-content gates in [0.08, 1.0]: content words update long-range EMAs strongly,
    while ultra-frequent structural/template markers barely dilute semantic state."""
    info = -np.log(np.maximum(np.asarray(unigram, np.float64), 1e-12))
    lo = float(np.min(info))
    span = max(float(np.percentile(info, 95)) - lo, 1.0)
    gates = np.clip((info - lo) / span, 0.08, 1.0).astype(np.float32)
    if eos is not None and 0 <= int(eos) < len(gates):
        gates[int(eos)] = np.float32(0.05)
    return gates


def build_token_space(sample, vocabulary, embed_dim=16, eos=None, max_groups=None):
    """Discover multi-scale distributional token embeddings and lexical groups via PPMI-SVD + Fisher-EM."""
    sample = np.asarray(sample, np.int64)
    counts = np.bincount(sample, minlength=vocabulary).astype(np.float64)
    alpha_u = min(0.5, 1.0 / math.sqrt(max(vocabulary, 1))) if vocabulary > 256 else 1.0
    freq = counts + alpha_u
    unigram = freq / freq.sum()

    order = np.argsort(-counts, kind='stable')
    anchors = [int(t) for t in order if t != eos and counts[t] > 0][:min(64, vocabulary)]
    if len(anchors) < 2 or len(sample) < 16:
        rng = np.random.default_rng(0)
        emb = rng.normal(0.0, 0.25, size=(vocabulary, embed_dim)).astype(np.float32)
        groups = _frequency_groups(freq, max_groups=max_groups)
        return emb, unigram, groups

    k_anc = len(anchors)
    rank = np.full(vocabulary, -1, np.int32)
    rank[anchors] = np.arange(k_anc, dtype=np.int32)
    width = 2 * k_anc
    cooc = np.zeros((vocabulary, width), np.float64)
    # Local directional co-occurrence (lag 1 & 2) builds clean syntactic-semantic token coordinates;
    # longer-range topic aggregation is handled causally by ContextEncoder's salience-gated EMAs.
    for lag, weight in ((1, 1.0), (2, 0.25)):
        if len(sample) <= lag:
            continue
        left_src, right_src = sample[:-lag], sample[lag:]
        left_r = rank[left_src]
        sel_l = left_r >= 0
        if np.any(sel_l):
            idx_l = right_src[sel_l] * width + left_r[sel_l]
            cooc += weight * np.bincount(idx_l, minlength=vocabulary * width).reshape(vocabulary, width)
        right_r = rank[right_src]
        sel_r = right_r >= 0
        if np.any(sel_r):
            idx_r = left_src[sel_r] * width + (k_anc + right_r[sel_r])
            cooc += weight * np.bincount(idx_r, minlength=vocabulary * width).reshape(vocabulary, width)

    total = max(cooc.sum(), 1.0)
    denom = (cooc.sum(1, keepdims=True) + 1e-9) * (cooc.sum(0, keepdims=True) + 1e-9)
    ppmi = np.maximum(np.log((cooc * total) / denom + 1e-9), 0.0)
    ppmi /= np.maximum(np.linalg.norm(ppmi, axis=1, keepdims=True), 1e-6)
    _, evecs = np.linalg.eigh(ppmi.T @ ppmi)
    evecs = _canonical_columns(evecs[:, ::-1])
    d_take = min(embed_dim, width)
    coords = ppmi @ evecs[:, :d_take]
    if d_take < embed_dim:
        coords = np.concatenate([coords, np.zeros((vocabulary, embed_dim - d_take), np.float64)], axis=1)

    seen_idx = np.flatnonzero(counts > 0)
    id_rng = np.random.default_rng(1337)
    id_basis = id_rng.normal(0.0, 0.35, size=(vocabulary, embed_dim))
    if len(seen_idx) >= 2:
        mu = coords[seen_idx].mean(axis=0, keepdims=True)
        sd = np.maximum(coords[seen_idx].std(axis=0, keepdims=True), 1e-4)
        coords = (coords - mu) / sd
    coords = np.clip(coords + id_basis, -4.0, 4.0).astype(np.float32)

    target_g = max_groups or max(2, min(160, int(round(math.sqrt(vocabulary)))))
    n_clusters = max(1, min(target_g, len(seen_idx) // 2))
    if n_clusters < 2:
        return coords, unigram, np.zeros(vocabulary, dtype=np.int64)

    em_dim = min(embed_dim, 16)
    x_seen = coords[seen_idx, :em_dim].astype(np.float64)
    rng = np.random.default_rng(0)
    picks = np.linspace(0, len(seen_idx) - 1, n_clusters, dtype=int)
    g = x_seen[picks].copy() + rng.normal(0.0, 1e-3, size=(n_clusters, em_dim))
    root_v = np.maximum(x_seen.var(axis=0, keepdims=True), 1e-3)
    log_s = 0.5 * np.log(np.repeat(root_v, n_clusters, axis=0))
    log_c = np.full(n_clusters, -math.log(n_clusters))
    token_w = np.log1p(counts[seen_idx])
    for _ in range(6):
        inv_v = np.exp(-2.0 * log_s)
        quad = (x_seen * x_seen) @ inv_v.T - 2.0 * x_seen @ (g * inv_v).T + (g * g * inv_v).sum(-1)[None, :]
        logits = log_c[None, :] - 0.5 * quad - log_s.sum(-1)[None, :]
        resp = _softmax(logits, axis=1)
        w_resp = resp * token_w[:, None]
        bc = w_resp.sum(0)
        bu = w_resp.T @ x_seen
        bq = w_resp.T @ (x_seen * x_seen)
        log_c, g, log_s = natural_em_parameters(log_c, g, log_s, bc, bu, bq, root_v, 1e-2, 1.0, np)
        log_s = np.clip(log_s, -4.0, 3.0)
    inv_v = np.exp(-2.0 * log_s)
    quad_all = (x_seen * x_seen) @ inv_v.T - 2.0 * x_seen @ (g * inv_v).T + (g * g * inv_v).sum(-1)[None, :]
    logits_all = log_c[None, :] - 0.5 * quad_all - log_s.sum(-1)[None, :]
    classes = np.full(vocabulary, n_clusters, dtype=np.int64)
    classes[seen_idx] = logits_all.argmax(axis=1)
    limit = max(16, int(math.ceil(1.25 * math.sqrt(vocabulary))))
    groups = _split_large_groups(classes, freq, limit=limit)
    return coords, unigram, groups


class ContextEncoder:
    """Adaptive causal context encoder with variable local lag offsets and data-grown temporal EMA scales."""

    def __init__(self, embeddings, lags=1, decays=(), root_mean=None, root_std=None, token_gates=None,
                 lag_offsets=None, legacy_ema_gate=False):
        self.embeddings = np.asarray(embeddings, np.float32)
        if lag_offsets is not None:
            offs = sorted({max(0, int(d)) for d in lag_offsets})
            self.lag_offsets = tuple(offs) if offs else (0,)
        else:
            n_lags = max(1, int(lags))
            self.lag_offsets = tuple(range(n_lags))
        if 0 not in self.lag_offsets:
            self.lag_offsets = (0,) + self.lag_offsets
        self.decays = tuple(float(d) for d in decays)
        self.legacy_ema_gate = bool(legacy_ema_gate)
        self.embed_dim = int(self.embeddings.shape[1])
        self.dim = (len(self.lag_offsets) + len(self.decays)) * self.embed_dim
        self.root_mean = np.zeros(self.dim, np.float32) if root_mean is None else np.asarray(root_mean, np.float32)
        self.root_std = np.ones(self.dim, np.float32) if root_std is None else np.asarray(root_std, np.float32)
        self.token_gates = None if token_gates is None else np.asarray(token_gates, np.float32)
        norms = np.maximum(np.linalg.norm(self.embeddings.astype(np.float64), axis=1, keepdims=True), 1e-6)
        self.unit_embeddings = (self.embeddings.astype(np.float64) / norms)

    @property
    def lags(self):
        return len(self.lag_offsets)

    @property
    def max_lag(self):
        return max(self.lag_offsets) if self.lag_offsets else 0

    @property
    def n_channels(self):
        return len(self.lag_offsets) + len(self.decays)

    def clone(self):
        return ContextEncoder(
            self.embeddings.copy(),
            decays=self.decays,
            root_mean=self.root_mean.copy(),
            root_std=self.root_std.copy(),
            token_gates=None if self.token_gates is None else self.token_gates.copy(),
            lag_offsets=self.lag_offsets,
            legacy_ema_gate=self.legacy_ema_gate,
        )

    def _ema_doc_trace(self, e, gates_seq, lam):
        T = len(e)
        ema = np.empty_like(e)
        lam_f = float(lam)
        alpha = 1.0 - lam_f
        state = np.zeros(self.embed_dim, np.float32)
        if gates_seq is not None:
            if self.legacy_ema_gate:
                if lam_f >= 0.7:
                    g_arr = (np.float32(alpha) * gates_seq).astype(np.float32)
                else:
                    g_arr = None
            else:
                # Smooth persistence-weighted salience modulation across all scales (no arbitrary 0.7 cliff).
                g_arr = (np.float32(alpha) * (np.float32(1.0 - lam_f) + np.float32(lam_f) * gates_seq)).astype(np.float32)
        else:
            g_arr = None
        if g_arr is not None:
            om_g = (np.float32(1.0) - g_arr)
            scaled_e = g_arr[:, None] * e
            for t in range(T):
                state = om_g[t] * state + scaled_e[t]
                ema[t] = state
        else:
            lam32 = np.float32(lam_f)
            scaled_e = np.float32(alpha) * e
            for t in range(T):
                state = lam32 * state + scaled_e[t]
                ema[t] = state
        return ema

    def encode_document(self, ids, normalize=True):
        ids = np.asarray(ids, np.int64)
        T = len(ids)
        if T == 0:
            return np.zeros((0, self.dim), np.float32)
        e = self.embeddings[ids]
        cols = []
        for lag in self.lag_offsets:
            if lag == 0:
                cols.append(e)
            else:
                shifted = np.zeros_like(e)
                if lag < T:
                    shifted[lag:] = e[:-lag]
                cols.append(shifted)
        gates_seq = self.token_gates[ids] if self.token_gates is not None else None
        for lam in self.decays:
            cols.append(self._ema_doc_trace(e, gates_seq, lam))
        raw = cols[0].copy() if len(cols) == 1 else np.concatenate(cols, axis=1)
        if not normalize:
            return raw
        return (raw - self.root_mean) / self.root_std

    def raw_lag_pairs(self, docs, delta):
        delta = int(delta)
        parts = []
        for doc in docs:
            if len(doc) < 2:
                continue
            ids = np.asarray(doc[:-1], np.int64)
            T = len(ids)
            if delta == 0:
                parts.append(self.embeddings[ids])
            else:
                shifted = np.zeros((T, self.embed_dim), np.float32)
                if delta < T:
                    shifted[delta:] = self.embeddings[ids[:-delta]]
                parts.append(shifted)
        return np.concatenate(parts, axis=0) if parts else np.zeros((0, self.embed_dim), np.float32)

    def raw_ema_pairs(self, docs, lam):
        parts = []
        for doc in docs:
            if len(doc) < 2:
                continue
            ids = np.asarray(doc[:-1], np.int64)
            e = self.embeddings[ids]
            g_seq = self.token_gates[ids] if self.token_gates is not None else None
            parts.append(self._ema_doc_trace(e, g_seq, lam))
        return np.concatenate(parts, axis=0) if parts else np.zeros((0, self.embed_dim), np.float32)

    def insert_lag_channel(self, delta, mean_c, std_c):
        delta = int(delta)
        new_lags = sorted(set(self.lag_offsets) | {delta})
        pos = new_lags.index(delta)
        off = pos * self.embed_dim
        self.lag_offsets = tuple(new_lags)
        self.root_mean = np.r_[self.root_mean[:off], np.asarray(mean_c, np.float32), self.root_mean[off:]]
        self.root_std = np.r_[self.root_std[:off], np.maximum(np.asarray(std_c, np.float32), 1e-2), self.root_std[off:]]
        self.dim = self.n_channels * self.embed_dim
        return pos

    def insert_ema_channel(self, lam, mean_c, std_c):
        lam = float(lam)
        new_decays = sorted(list(self.decays) + [lam])
        ema_pos = new_decays.index(lam)
        ch_pos = len(self.lag_offsets) + ema_pos
        off = ch_pos * self.embed_dim
        self.decays = tuple(new_decays)
        self.root_mean = np.r_[self.root_mean[:off], np.asarray(mean_c, np.float32), self.root_mean[off:]]
        self.root_std = np.r_[self.root_std[:off], np.maximum(np.asarray(std_c, np.float32), 1e-2), self.root_std[off:]]
        self.dim = self.n_channels * self.embed_dim
        return ch_pos

    def replace_ema_channel(self, ema_idx, new_lam, mean_c, std_c):
        decs = list(self.decays)
        decs[int(ema_idx)] = float(new_lam)
        self.decays = tuple(decs)
        ch_pos = len(self.lag_offsets) + int(ema_idx)
        a, b = ch_pos * self.embed_dim, (ch_pos + 1) * self.embed_dim
        self.root_mean[a:b] = np.asarray(mean_c, np.float32)
        self.root_std[a:b] = np.maximum(np.asarray(std_c, np.float32), 1e-2)
        return ch_pos

    def drop_channel(self, ch_pos):
        ch_pos = int(ch_pos)
        n_l = len(self.lag_offsets)
        if ch_pos < n_l:
            if self.lag_offsets[ch_pos] == 0 or n_l <= 1:
                raise ValueError('Lag 0 anchor channel cannot be dropped.')
            lags_l = list(self.lag_offsets)
            lags_l.pop(ch_pos)
            self.lag_offsets = tuple(lags_l)
        else:
            decs = list(self.decays)
            decs.pop(ch_pos - n_l)
            self.decays = tuple(decs)
        a, b = ch_pos * self.embed_dim, (ch_pos + 1) * self.embed_dim
        self.root_mean = np.r_[self.root_mean[:a], self.root_mean[b:]]
        self.root_std = np.r_[self.root_std[:a], self.root_std[b:]]
        self.dim = self.n_channels * self.embed_dim

    def fit_normalization(self, docs):
        chunks = [self.encode_document(doc[:-1], normalize=False) for doc in docs if len(doc) >= 2]
        if not chunks:
            return
        all_x = np.concatenate(chunks, axis=0)
        self.root_mean = all_x.mean(axis=0).astype(np.float32)
        self.root_std = np.maximum(all_x.std(axis=0), 1e-2).astype(np.float32)

    def initial_state(self):
        return (
            [np.zeros(self.embed_dim, np.float32) for _ in range(self.max_lag)],
            [np.zeros(self.embed_dim, np.float32) for _ in self.decays],
        )

    def step(self, token, state):
        token = int(token)
        recent, emas = state
        e_t = self.embeddings[token]
        # recent stores [e_{t-max_lag}, ..., e_{t-2}, e_{t-1}] (most recent at the end)
        lag_cols = [e_t if d == 0 else recent[-d] for d in self.lag_offsets]
        one = np.float32(1.0)
        tg = self.token_gates[token] if self.token_gates is not None else one
        new_emas = []
        for lam, prev in zip(self.decays, emas):
            lam_f = float(lam)
            alpha = np.float32(1.0 - lam_f)
            if self.token_gates is not None:
                if self.legacy_ema_gate:
                    gt = alpha * tg if lam_f >= 0.7 else alpha
                else:
                    gt = alpha * (np.float32(1.0 - lam_f) + np.float32(lam_f) * tg)
                new_emas.append((one - gt) * prev + gt * e_t)
            else:
                new_emas.append(np.float32(lam_f) * prev + alpha * e_t)
        cols_all = lag_cols + new_emas
        raw = cols_all[0].copy() if len(cols_all) == 1 else np.concatenate(cols_all, axis=0)
        x_t = (raw - self.root_mean) / self.root_std
        max_l = self.max_lag
        new_recent = (recent + [e_t])[-max_l:] if max_l > 0 else []
        return x_t, (new_recent, new_emas)


class LexicalConceptLayer:
    """Bounded sparse lexical-concept follower layer read via salience-gated hierarchical smoothing.

    Accumulates additive counts (N_c(v), C_c, D_c) for local token-concept keys while strictly capping
    context count and top-M followers (~4-10 MB even on tens of millions of tokens). Salience gating
    suppresses template/boundary overrides so long-range multi-scale concept predictions dominate at
    turn starts while mid-phrase lexical precision improves continuously step after step.
    """

    def __init__(self, max_contexts=32768, top_m=16, kappa=2.0):
        self.max_contexts = int(max_contexts)
        self.top_m = int(top_m)
        self.kappa = float(kappa)
        self.keys = np.zeros(0, np.uint64)
        self.tot = np.zeros(0, np.float32)
        self.dist = np.zeros(0, np.uint16)
        self.f_idx = np.full((0, self.top_m), -1, np.int32)
        self.f_val = np.zeros((0, self.top_m), np.float32)
        self._kept_sum = None

    def _invalidate(self):
        self._kept_sum = None

    def kept_sum(self):
        if self._kept_sum is None:
            self._kept_sum = np.where(self.f_idx >= 0, self.f_val, 0.0).sum(axis=1, dtype=np.float64)
        return self._kept_sum

    def clone(self):
        other = LexicalConceptLayer(self.max_contexts, self.top_m, self.kappa)
        other.keys = self.keys.copy()
        other.tot = self.tot.copy()
        other.dist = self.dist.copy()
        other.f_idx = self.f_idx.copy()
        other.f_val = self.f_val.copy()
        return other

    def update(self, ctx_keys, y_tok, salience_fn=None):
        if not len(ctx_keys):
            return
        ctx_keys = np.asarray(ctx_keys, np.uint64)
        y_tok = np.asarray(y_tok, np.int32)
        order = np.lexsort((y_tok, ctx_keys))
        ks, ys = ctx_keys[order], y_tok[order]
        pair_chg = np.empty(len(ks), dtype=bool)
        pair_chg[0] = True
        pair_chg[1:] = (ks[1:] != ks[:-1]) | (ys[1:] != ys[:-1])
        p_idx = np.flatnonzero(pair_chg)
        p_keys = ks[p_idx]
        p_toks = ys[p_idx]
        p_cnts = np.diff(np.r_[p_idx, len(ks)]).astype(np.float32)

        if len(self.keys):
            valid = self.f_idx >= 0
            old_r, old_c = np.nonzero(valid)
            all_k = np.concatenate([self.keys[old_r], p_keys])
            all_t = np.concatenate([self.f_idx[old_r, old_c], p_toks])
            all_v = np.concatenate([self.f_val[old_r, old_c], p_cnts])
            ord2 = np.lexsort((all_t, all_k))
            ak, at, av = all_k[ord2], all_t[ord2], all_v[ord2]
            chg = np.empty(len(ak), dtype=bool)
            chg[0] = True
            chg[1:] = (ak[1:] != ak[:-1]) | (at[1:] != at[:-1])
            u_idx = np.flatnonzero(chg)
            uk_pair = ak[u_idx]
            ut_pair = at[u_idx]
            uv_pair = np.add.reduceat(av, u_idx)
        else:
            uk_pair, ut_pair, uv_pair = p_keys, p_toks, p_cnts

        k_chg = np.empty(len(uk_pair), dtype=bool)
        k_chg[0] = True
        k_chg[1:] = uk_pair[1:] != uk_pair[:-1]
        k_starts = np.flatnonzero(k_chg)
        u_keys = uk_pair[k_starts]
        k_lens = np.diff(np.r_[k_starts, len(uk_pair)])

        b_chg = np.empty(len(ks), dtype=bool)
        b_chg[0] = True
        b_chg[1:] = ks[1:] != ks[:-1]
        b_starts = np.flatnonzero(b_chg)
        b_keys = ks[b_starts]
        b_tots = np.diff(np.r_[b_starts, len(ks)]).astype(np.float32)

        new_tot = np.zeros(len(u_keys), np.float32)
        pos_b = np.searchsorted(u_keys, b_keys)
        new_tot[pos_b] += b_tots
        new_dist = np.minimum(k_lens, 65535).astype(np.uint16)
        if len(self.keys):
            pos_o = np.searchsorted(u_keys, self.keys)
            hit_o = (pos_o < len(u_keys)) & (u_keys[np.minimum(pos_o, max(len(u_keys) - 1, 0))] == self.keys)
            new_tot[pos_o[hit_o]] += self.tot[hit_o]
            new_dist[pos_o[hit_o]] = np.maximum(new_dist[pos_o[hit_o]], self.dist[hit_o])

        if len(u_keys) > self.max_contexts:
            score = new_tot.astype(np.float64)
            if salience_fn is not None:
                score = score * salience_fn(u_keys)
            keep_c = np.sort(np.argpartition(-score, self.max_contexts - 1)[:self.max_contexts])
            u_keys = u_keys[keep_c]
            new_tot = new_tot[keep_c]
            new_dist = new_dist[keep_c]
            k_starts = k_starts[keep_c]
            k_lens = k_lens[keep_c]

        n_ctx = len(u_keys)
        M = self.top_m
        f_idx = np.full((n_ctx, M), -1, np.int32)
        f_val = np.zeros((n_ctx, M), np.float32)
        small = np.flatnonzero(k_lens <= M)
        for slot in range(M):
            has = small[k_lens[small] > slot]
            if not len(has):
                break
            src = k_starts[has] + slot
            f_idx[has, slot] = ut_pair[src]
            f_val[has, slot] = uv_pair[src]
        for ci in np.flatnonzero(k_lens > M):
            st, ln = int(k_starts[ci]), int(k_lens[ci])
            ts = ut_pair[st:st + ln]
            vs = uv_pair[st:st + ln]
            top_b = np.argpartition(-vs, M - 1)[:M]
            ts, vs = ts[top_b], vs[top_b]
            ord_t = np.argsort(ts)
            f_idx[ci] = ts[ord_t]
            f_val[ci] = vs[ord_t]

        self.keys, self.tot, self.dist, self.f_idx, self.f_val = u_keys, new_tot, new_dist, f_idx, f_val
        self._invalidate()

    def apply_single(self, key, salience, prior_1d, kappa=None):
        if not len(self.keys):
            return prior_1d
        kv = np.uint64(key)
        pos = int(np.searchsorted(self.keys, kv))
        if pos >= len(self.keys) or self.keys[pos] != kv:
            return prior_1d
        tot = float(self.tot[pos])
        if tot <= 0.0:
            return prior_1d
        valid = self.f_idx[pos] >= 0
        toks = self.f_idx[pos, valid]
        vals = self.f_val[pos, valid].astype(np.float64)
        rem = max(tot - float(vals.sum()), 0.0)
        g = max(float(salience), 0.08)
        kp = self.kappa if kappa is None else float(kappa)
        w = (kp / (g * g * g)) * max(float(self.dist[pos]), 1.0)
        denom = tot + w
        out = ((rem + w) / denom) * prior_1d
        if len(toks):
            out[toks] += vals / denom
        return out

    def apply_targets(self, ctx_keys, valid_mask, y_tok, saliences, prior_p, kappa=None):
        if not len(self.keys) or not len(prior_p):
            return prior_p
        out = prior_p.copy()
        active = np.flatnonzero(valid_mask)
        if not len(active):
            return out
        ak = np.asarray(ctx_keys[active], np.uint64)
        pos = np.minimum(np.searchsorted(self.keys, ak), len(self.keys) - 1)
        hit = self.keys[pos] == ak
        if not np.any(hit):
            return out
        rows = active[hit]
        ci = pos[hit]
        tot = self.tot[ci].astype(np.float64)
        ksum = self.kept_sum()[ci]
        rem = np.maximum(tot - ksum, 0.0)
        g = np.clip(np.asarray(saliences[rows], np.float64), 0.08, 1.0)
        kp = self.kappa if kappa is None else float(kappa)
        w = (kp / (g * g * g)) * np.maximum(self.dist[ci].astype(np.float64), 1.0)
        denom = tot + w
        fi = self.f_idx[ci]
        fv = self.f_val[ci]
        n_y = (fv * (fi == y_tok[rows, None])).sum(axis=1, dtype=np.float64)
        out[rows] = np.maximum((n_y + (rem + w) * prior_p[rows]) / denom, 1e-300)
        return out

    def nparams(self):
        return int(len(self.keys) + (self.f_idx >= 0).sum())

    def to_arrays(self, prefix):
        return {
            f'{prefix}keys': self.keys.view(np.int64),
            f'{prefix}tot': self.tot,
            f'{prefix}dist': self.dist,
            f'{prefix}f_idx': self.f_idx,
            f'{prefix}f_val': self.f_val,
            f'{prefix}meta': np.array([self.max_contexts, self.top_m, self.kappa], np.float64),
        }

    @classmethod
    def from_arrays(cls, data, prefix):
        meta = np.asarray(data[f'{prefix}meta'], np.float64)
        layer = cls(int(meta[0]), int(meta[1]), float(meta[2]))
        layer.keys = np.asarray(data[f'{prefix}keys'], np.int64).copy().view(np.uint64)
        layer.tot = np.asarray(data[f'{prefix}tot'], np.float32).copy()
        layer.dist = np.asarray(data[f'{prefix}dist'], np.uint16).copy()
        layer.f_idx = np.asarray(data[f'{prefix}f_idx'], np.int32).copy()
        layer.f_val = np.asarray(data[f'{prefix}f_val'], np.float32).copy()
        return layer


_HASH_SEED = 0x9E3779B97F4A7C15
_HASH_M1 = 0xBF58476D1CE4E5B9
_HASH_M2 = 0x94D049BB133111EB
_MASK64 = (1 << 64) - 1
MAX_CONTEXT_ORDER = 12
CONTEXT_BUDGET_SHARE = 0.35


def _mix64(z):
    """SplitMix64 finalizer on a uint64 array (wrapping arithmetic)."""
    with np.errstate(over='ignore'):
        z = z ^ (z >> np.uint64(30))
        z = z * np.uint64(_HASH_M1)
        z = z ^ (z >> np.uint64(27))
        z = z * np.uint64(_HASH_M2)
        z = z ^ (z >> np.uint64(31))
    return z


def _mix64_int(z):
    z &= _MASK64
    z ^= z >> 30
    z = (z * _HASH_M1) & _MASK64
    z ^= z >> 27
    z = (z * _HASH_M2) & _MASK64
    z ^= z >> 31
    return z


def _context_hashes(doc, max_order):
    """Exact-span context keys for every prediction position of ``doc``.

    Position i (predicting doc[i+1]) at order n reads the n most recent symbols doc[i-n+1..i]; the key of order
    n extends the key of order n-1 by one SplitMix64 step, so a span of any length is one uint64. Returns
    [(keys_n, valid_n)] for n = 1..max_order (valid when the whole span lies inside the document).
    """
    doc = np.asarray(doc, np.int64)
    T = max(len(doc) - 1, 0)
    out = []
    h = np.full(T, np.uint64(_HASH_SEED), np.uint64)
    pos = np.arange(T)
    for n in range(1, max_order + 1):
        valid = pos >= n - 1
        tok = np.zeros(T, np.uint64)
        if np.any(valid):
            tok[valid] = (doc[pos[valid] - (n - 1)] + 1).astype(np.uint64)
            h = np.where(valid, _mix64(h ^ tok), h)
        out.append((h.copy(), valid))
    return out


def _context_hash_single(history, order):
    """Key of the ``order`` most recent symbols of ``history`` (None when the history is shorter)."""
    if len(history) < order:
        return None
    h = _HASH_SEED
    for n in range(1, order + 1):
        h = _mix64_int(h ^ (int(history[-n]) + 1))
    return h


def _context_hash_at(doc, end, order):
    """Key of ``doc[end-order+1 .. end]`` (None when the span falls before the document start)."""
    if end + 1 < order or end < 0:
        return None
    h = _HASH_SEED
    for k in range(order):
        h = _mix64_int(h ^ (int(doc[end - k]) + 1))
    return h


def _segment_search(toks, lo, hi, y):
    """Vectorized binary search of y[i] inside the sorted segment toks[lo[i]:hi[i]]; index or -1."""
    lo = lo.astype(np.int64).copy()
    hi = hi.astype(np.int64).copy()
    end = hi.copy()
    active = lo < hi
    while np.any(active):
        mid = (lo + hi) >> 1
        mid_c = np.where(active, mid, 0)
        go = active & (toks[mid_c] < y)
        stay = active & ~go
        lo = np.where(go, mid + 1, lo)
        hi = np.where(stay, mid, hi)
        active = lo < hi
    found = lo < end
    lo_c = np.where(found, lo, 0)
    found &= toks[lo_c] == y
    return np.where(found, lo, -1)


class _CountCSR:
    """Immutable exact (context, follower) counts in compressed sparse rows with sorted followers."""

    __slots__ = ('keys', 'offs', 'toks', 'cnts', 'tot', 'n1', 'n2', 'n3')

    def __init__(self, keys, offs, toks, cnts):
        self.keys = keys
        self.offs = offs
        self.toks = toks
        self.cnts = cnts
        n = len(keys)
        if n:
            rows = np.repeat(np.arange(n), np.diff(offs))
            c = cnts.astype(np.int64)
            self.tot = np.bincount(rows, weights=c, minlength=n).astype(np.float64)
            self.n1 = np.bincount(rows, weights=(c == 1), minlength=n).astype(np.float32)
            self.n2 = np.bincount(rows, weights=(c == 2), minlength=n).astype(np.float32)
            self.n3 = np.bincount(rows, weights=(c >= 3), minlength=n).astype(np.float32)
        else:
            self.tot = np.zeros(0, np.float64)
            self.n1 = self.n2 = self.n3 = np.zeros(0, np.float32)

    @classmethod
    def empty(cls, tok_dtype):
        return cls(np.zeros(0, np.uint64), np.zeros(1, np.int64), np.zeros(0, tok_dtype), np.zeros(0, np.int32))

    @classmethod
    def from_pairs(cls, keys, y, tok_dtype):
        if not len(keys):
            return cls.empty(tok_dtype)
        order = np.lexsort((y, keys))
        ks, ys = keys[order], y[order]
        chg = np.empty(len(ks), bool)
        chg[0] = True
        chg[1:] = (ks[1:] != ks[:-1]) | (ys[1:] != ys[:-1])
        p_idx = np.flatnonzero(chg)
        pk, pt = ks[p_idx], ys[p_idx]
        pc = np.diff(np.r_[p_idx, len(ks)]).astype(np.int32)
        kchg = np.empty(len(pk), bool)
        kchg[0] = True
        kchg[1:] = pk[1:] != pk[:-1]
        starts = np.flatnonzero(kchg)
        return cls(pk[starts].copy(), np.r_[starts, len(pk)].astype(np.int64), pt.astype(tok_dtype), pc)

    def nbytes(self):
        return int(self.keys.nbytes + self.offs.nbytes + self.toks.nbytes + self.cnts.nbytes
                   + self.tot.nbytes + self.n1.nbytes + self.n2.nbytes + self.n3.nbytes)

    def count_of_counts(self):
        c = self.cnts
        return [float((c == k).sum()) for k in (1, 2, 3, 4)]

    def merged(self, other, vocabulary):
        """Exact additive sum of two count tables (linear merge of sorted cells)."""
        if not len(other.keys):
            return self
        if not len(self.keys):
            return other
        U = np.union1d(self.keys, other.keys)
        Vb = np.int64(vocabulary + 1)
        rm = np.searchsorted(U, self.keys).astype(np.int64)
        ro = np.searchsorted(U, other.keys).astype(np.int64)
        cells_m = np.repeat(rm, np.diff(self.offs)) * Vb + self.toks.astype(np.int64)
        cells_o = np.repeat(ro, np.diff(other.offs)) * Vb + other.toks.astype(np.int64)
        pos = np.searchsorted(cells_m, cells_o)
        pos_c = np.minimum(pos, len(cells_m) - 1)
        hit = cells_m[pos_c] == cells_o
        cnts = self.cnts.copy()
        np.add.at(cnts, pos_c[hit], other.cnts[hit])
        new = ~hit
        cells = np.insert(cells_m, pos[new], cells_o[new])
        cnts = np.insert(cnts, pos[new], other.cnts[new])
        del cells_m
        rows = cells // Vb
        toks = (cells - rows * Vb).astype(self.toks.dtype)
        del cells
        offs = np.r_[0, np.cumsum(np.bincount(rows, minlength=len(U)))].astype(np.int64)
        return _CountCSR(U, offs, toks, cnts.astype(np.int32))

    def keep_rows(self, mask):
        if mask.all():
            return self
        lens = np.diff(self.offs)
        keep_pairs = np.repeat(mask, lens)
        new_offs = np.r_[0, np.cumsum(lens[mask])].astype(np.int64)
        return _CountCSR(self.keys[mask].copy(), new_offs, self.toks[keep_pairs].copy(), self.cnts[keep_pairs].copy())

    def lookup_rows(self, q):
        if not len(self.keys):
            return np.full(len(q), -1, np.int64)
        pos = np.minimum(np.searchsorted(self.keys, q), len(self.keys) - 1)
        return np.where(self.keys[pos] == q, pos, -1)

    def target_counts(self, rows, y):
        """Count of y[i] after context row rows[i] (0 when the follower was never seen there)."""
        idx = _segment_search(self.toks, self.offs[rows], self.offs[rows + 1], np.asarray(y).astype(self.toks.dtype))
        vals = np.zeros(len(rows), np.float64)
        found = idx >= 0
        vals[found] = self.cnts[idx[found]]
        return vals


class ContextOrderMemory:
    """Exact counts of the symbols that follow every local context span of length ``order``.

    Read by interpolated absolute discounting onto the prediction of the shorter spans (and, below order 1,
    onto the concept hierarchy itself):

        p_n(v | h) = ( max(c(h, v) - D(c), 0) + (D1 N1(h) + D2 N2(h) + D3 N3+(h)) p_{n-1}(v) ) / c(h)

    with D1, D2, D3 estimated in closed form from the count-of-counts of the order (Chen & Goodman). Two tiers
    keep within-step learning continuous: an exact merged table plus the table of the current step, merged
    exactly at the end of every step. Tables are never modified in place, so model copies share their arrays.
    How many orders exist is not fixed: the model starts with none and an order is born, tested on held-out
    text and kept only when it improves the paired prediction by more than one standard error.
    """

    def __init__(self, order, vocabulary, active=False):
        self.order = int(order)
        self.vocabulary = int(vocabulary)
        self.active = bool(active)
        self.tok_dtype = np.uint16 if self.vocabulary <= 65535 else np.int32
        self.main = _CountCSR.empty(self.tok_dtype)
        self.delta = _CountCSR.empty(self.tok_dtype)
        self.pending: list = []
        self.discounts = (0.5, 1.0, 1.5)
        self.born_tokens = 0
        self.tests = 0

    def clone(self):
        other = ContextOrderMemory.__new__(ContextOrderMemory)
        other.__dict__.update(self.__dict__)
        other.pending = list(self.pending)
        return other

    def observe(self, keys, y):
        if len(keys):
            self.pending.append((np.asarray(keys, np.uint64), np.asarray(y, np.int64)))
            k_all = np.concatenate([p[0] for p in self.pending])
            y_all = np.concatenate([p[1] for p in self.pending])
            self.delta = _CountCSR.from_pairs(k_all, y_all, self.tok_dtype)
            if not len(self.main.keys):
                self._estimate_discounts(self.delta)

    def _estimate_discounts(self, table):
        n1, n2, n3, n4 = table.count_of_counts()
        if n1 <= 0 or n2 <= 0:
            self.discounts = (0.5, 1.0, 1.5)
            return
        Y = n1 / (n1 + 2.0 * n2)
        d1 = 1.0 - 2.0 * Y * n2 / n1
        d2 = 2.0 - 3.0 * Y * n3 / n2
        d3 = 3.0 - 4.0 * Y * n4 / n3 if n3 > 0 else 1.5
        self.discounts = (float(np.clip(d1, 0.05, 0.98)), float(np.clip(d2, 0.05, 1.98)), float(np.clip(d3, 0.05, 2.98)))

    def commit(self):
        """Merge the step table into the exact table and refresh the closed-form discounts."""
        if self.pending:
            self.main = self.main.merged(self.delta, self.vocabulary)
            self.delta = _CountCSR.empty(self.tok_dtype)
            self.pending = []
            self._estimate_discounts(self.main)

    def prune_to(self, max_bytes):
        """Drop the least supported contexts (smallest totals) until the order fits ``max_bytes``."""
        self.commit()
        if self.main.nbytes() <= max_bytes or not len(self.main.keys):
            return False
        tot = self.main.tot
        lens = np.diff(self.main.offs)
        per_row = 8 + 8 + 8 + 12 + lens * (self.main.toks.itemsize + 4)
        order = np.argsort(-tot, kind='stable')
        cum = np.cumsum(per_row[order])
        n_keep = int(np.searchsorted(cum, max_bytes, side='right'))
        mask = np.zeros(len(tot), bool)
        mask[order[:n_keep]] = True
        self.main = self.main.keep_rows(mask)
        self._estimate_discounts(self.main)
        return True

    def n_contexts(self):
        return int(len(self.main.keys) + len(self.delta.keys))

    def nparams(self):
        return int(len(self.main.keys) + len(self.main.toks) + len(self.delta.keys) + len(self.delta.toks))

    def nbytes(self):
        return int(self.main.nbytes() + self.delta.nbytes())

    def _discount_of(self, c):
        d1, d2, d3 = self.discounts
        return np.where(c >= 3, d3, np.where(c >= 2, d2, np.where(c >= 1, d1, 0.0)))

    def apply_targets(self, keys, valid, y, prior_p):
        """p_n of the observed next symbols given p_{n-1} of the same symbols (bulk evaluation)."""
        out = prior_p.copy()
        idx = np.flatnonzero(valid)
        if not len(idx):
            return out
        q = keys[idx]
        yy = np.asarray(y, np.int64)[idx]
        c = np.zeros(len(idx))
        tot = np.zeros(len(idx))
        gnum = np.zeros(len(idx))
        d1, d2, d3 = self.discounts
        for tab in (self.main, self.delta):
            if not len(tab.keys):
                continue
            rows = tab.lookup_rows(q)
            hit = rows >= 0
            if not np.any(hit):
                continue
            rh = rows[hit]
            c[hit] += tab.target_counts(rh, yy[hit])
            tot[hit] += tab.tot[rh]
            gnum[hit] += d1 * tab.n1[rh] + d2 * tab.n2[rh] + d3 * tab.n3[rh]
        seen = tot > 0
        if not np.any(seen):
            return out
        cs = c[seen]
        disc = np.maximum(cs - self._discount_of(cs), 0.0)
        gnum_s = np.minimum(gnum[seen], tot[seen])
        out[idx[seen]] = np.maximum((disc + gnum_s * prior_p[idx[seen]]) / tot[seen], 1e-300)
        return out

    def apply_single(self, key, prior_1d):
        """Full next-symbol distribution p_n given the full p_{n-1} (streaming cursor)."""
        if key is None:
            return prior_1d
        q = np.array([key], np.uint64)
        parts = []
        tot = 0.0
        gnum = 0.0
        d1, d2, d3 = self.discounts
        for tab in (self.main, self.delta):
            if not len(tab.keys):
                continue
            r = int(tab.lookup_rows(q)[0])
            if r < 0:
                continue
            lo, hi = int(tab.offs[r]), int(tab.offs[r + 1])
            parts.append((tab.toks[lo:hi].astype(np.int64), tab.cnts[lo:hi].astype(np.float64)))
            tot += float(tab.tot[r])
            gnum += d1 * float(tab.n1[r]) + d2 * float(tab.n2[r]) + d3 * float(tab.n3[r])
        if tot <= 0.0:
            return prior_1d
        if len(parts) == 1:
            toks, cnts = parts[0]
        else:
            toks_all = np.concatenate([p[0] for p in parts])
            cnts_all = np.concatenate([p[1] for p in parts])
            toks, inv = np.unique(toks_all, return_inverse=True)
            cnts = np.bincount(inv, weights=cnts_all, minlength=len(toks))
        gnum = min(gnum, tot)
        out = (gnum / tot) * prior_1d
        out[toks] += np.maximum(cnts - self._discount_of(cnts), 0.0) / tot
        return out

    def to_arrays(self, prefix):
        self.commit()
        m = self.main
        return {
            f'{prefix}keys': m.keys.view(np.int64),
            f'{prefix}offs': m.offs,
            f'{prefix}toks': m.toks.astype(np.int32),
            f'{prefix}cnts': m.cnts,
            f'{prefix}meta': np.array([self.order, float(self.active), self.discounts[0], self.discounts[1],
                                       self.discounts[2], float(self.born_tokens), float(self.tests)], np.float64),
        }

    @classmethod
    def from_arrays(cls, data, prefix, vocabulary):
        meta = np.asarray(data[f'{prefix}meta'], np.float64)
        mem = cls(int(meta[0]), vocabulary, active=bool(meta[1] > 0.5))
        keys = np.asarray(data[f'{prefix}keys'], np.int64).copy().view(np.uint64)
        offs = np.asarray(data[f'{prefix}offs'], np.int64).copy()
        toks = np.asarray(data[f'{prefix}toks']).astype(mem.tok_dtype)
        cnts = np.asarray(data[f'{prefix}cnts'], np.int32).copy()
        mem.main = _CountCSR(keys, offs, toks, cnts)
        mem.discounts = (float(meta[2]), float(meta[3]), float(meta[4]))
        mem.born_tokens = int(meta[5]) if len(meta) > 5 else 0
        mem.tests = int(meta[6]) if len(meta) > 6 else 0
        return mem


class ConceptLevel:
    """One hierarchical level of target-weighted Gaussian + categorical concepts."""

    def __init__(self, dim_x, dim_y, n_groups, vocabulary, kappa=1.0, group_kappa=1.0,
                 token_kappa=1.0, target_weight=1.0, exact_token_table=True, inv_scale=1.0, level_mix=1.0):
        self.dim_x = int(dim_x)
        self.dim_y = int(dim_y)
        self.n_groups = int(n_groups)
        self.vocabulary = int(vocabulary)
        self.kappa = float(kappa)
        self.group_kappa = float(group_kappa)
        self.token_kappa = float(token_kappa)
        self.target_weight = float(target_weight)
        self.exact_token_table = bool(exact_token_table and vocabulary <= 4096)
        self.inv_scale = float(inv_scale)
        self.level_mix = float(level_mix)
        # Scale Gaussian log-likelihood by 1 / sqrt(n_views): accounts for cross-view correlation without blurring routing.
        n_views = max(float(self.dim_x) / max(float(self.dim_y), 1.0), 1.0)
        self.view_scale = 1.0 / math.sqrt(n_views)

        self.C = np.zeros(0, np.float64)
        self.Ux = np.zeros((0, self.dim_x), np.float64)
        self.Qx = np.zeros((0, self.dim_x), np.float64)
        self.Uy = np.zeros((0, self.dim_y), np.float64)
        self.Qy = np.zeros((0, self.dim_y), np.float64)
        self.Ng = np.zeros((0, self.n_groups), np.float64)
        self.Nv = np.zeros((0, self.vocabulary), np.float64) if self.exact_token_table else None
        # Compact sparse top-B follower table for large vocabularies (V > 4096): O(K * B) memory (~12 KB / concept).
        self.sparse_cap = 1024
        self.Sv_idx = np.full((0, self.sparse_cap), -1, np.int32)
        self.Sv_val = np.zeros((0, self.sparse_cap), np.float64)
        self.Sv_tot = np.zeros(0, np.float64)
        self.Sv_dist = np.zeros(0, np.float64)
        self.root_vx = np.ones(self.dim_x, np.float64)
        self.root_vy = np.ones(self.dim_y, np.float64)
        self.loss_sum = np.zeros(0, np.float64)
        self.loss_mass = np.zeros(0, np.float64)
        self.split_cooldown = 0
        self._cache_params = None
        self._cache_ctx_route = None
        self._cache_sv_sum = None

    @property
    def k(self):
        return int(len(self.C))

    def _invalidate(self):
        self._cache_params = None
        self._cache_ctx_route = None
        self._cache_sv_sum = None

    def _sv_kept_sum(self):
        if self._cache_sv_sum is None:
            self._cache_sv_sum = np.where(self.Sv_idx >= 0, self.Sv_val, 0.0).sum(axis=1, dtype=np.float64)
        return self._cache_sv_sum

    def parameters(self):
        if self._cache_params is not None:
            return self._cache_params
        c_col = self.C[:, None]
        gx, vx = centre_variance(c_col, self.Ux, self.Qx, self.root_vx[None, :], self.kappa, np)
        gy, vy = centre_variance(c_col, self.Uy, self.Qy, self.root_vy[None, :], self.kappa, np)
        vx = np.maximum(vx, 0.015)
        vy = np.maximum(vy, 0.015)
        pi = np.maximum(self.C, 1e-30) / max(float(self.C.sum()), 1e-30)
        self._cache_params = (np.log(pi), gx, vx, gy, vy)
        return self._cache_params

    def _ctx_route_factors(self):
        if self._cache_ctx_route is None:
            log_pi, gx, vx, _, _ = self.parameters()
            inv_vx = 1.0 / vx
            gx_inv_vx = gx * inv_vx
            const_x = log_pi - 0.5 * self.view_scale * ((gx * gx_inv_vx).sum(axis=-1) + np.log(vx).sum(axis=-1))
            self._cache_ctx_route = (inv_vx, gx_inv_vx, const_x)
        return self._cache_ctx_route

    def _joint_route_factors(self, group_prior, unigram=None):
        log_pi, gx, vx, gy, vy = self.parameters()
        inv_vx = 1.0 / vx
        gx_inv_vx = gx * inv_vx
        const_x = -0.5 * self.view_scale * ((gx * gx_inv_vx).sum(-1) + np.log(vx).sum(-1))
        inv_vy = 1.0 / vy
        gy_inv_vy = gy * inv_vy
        const_y = -0.5 * ((gy * gy_inv_vy).sum(-1) + np.log(vy).sum(-1))
        use_exact = bool(self.exact_token_table and self.Nv is not None and unigram is not None)
        if use_exact:
            dist_v = (self.Nv > 1e-6).sum(axis=1, keepdims=True)
            p_cat = categorical_reading(self.Nv, self.Nv.sum(axis=1, keepdims=True), dist_v, unigram[None, :], self.token_kappa, np)
        else:
            dist_g = (self.Ng > 1e-6).sum(axis=1, keepdims=True)
            p_cat = categorical_reading(self.Ng, self.Ng.sum(axis=1, keepdims=True), dist_g, group_prior[None, :], self.group_kappa, np)
        log_cat = np.log(np.maximum(p_cat, 1e-30))
        wy = self.target_weight * (self.view_scale * self.dim_x / max(self.dim_y, 1))
        base_const = log_pi + const_x + (wy * 0.5 / max(self.dim_y, 1)) * const_y
        return inv_vx, gx_inv_vx, inv_vy, gy_inv_vy, log_cat, use_exact, wy, base_const

    def _route_joint_with_factors(self, xb, yb, gb, tb, factors):
        inv_vx, gx_inv_vx, inv_vy, gy_inv_vy, log_cat, use_exact, wy, base_const = factors
        x64 = np.asarray(xb, np.float64)
        y64 = np.asarray(yb, np.float64)
        quad_x = (x64 * x64) @ inv_vx.T - 2.0 * (x64 @ gx_inv_vx.T)
        quad_y = (y64 * y64) @ inv_vy.T - 2.0 * (y64 @ gy_inv_vy.T)
        cat_idx = tb if (use_exact and tb is not None) else gb
        ll_cat = log_cat[:, cat_idx].T
        wy_y = wy * 0.5 / max(self.dim_y, 1)
        scores = base_const[None, :] - (0.5 * self.view_scale) * quad_x - (0.5 * wy_y) * quad_y + wy * ll_cat
        return _softmax(scores, axis=-1), x64, y64

    def initialize(self, x, y_emb, y_grp, y_tok, k_init, rng):
        n = len(x)
        k_init = max(1, min(int(k_init), n))
        self.root_vx = np.maximum(x.var(axis=0), 0.015).astype(np.float64)
        self.root_vy = np.maximum(y_emb.var(axis=0), 0.015).astype(np.float64)
        pool_idx = rng.choice(n, min(n, 4096), replace=False) if n > 4096 else np.arange(n)
        xp = x[pool_idx] * math.sqrt(self.view_scale)
        yp = y_emb[pool_idx] * math.sqrt(max(self.target_weight, 0.5))
        idx = [int(rng.integers(0, len(xp)))]
        if k_init > 1:
            joint = np.concatenate([xp, yp], axis=1)
            d2 = ((joint - joint[idx[0]]) ** 2).sum(axis=1)
            for _ in range(1, k_init):
                total = float(d2.sum())
                pick = int(rng.integers(0, len(xp))) if total <= 1e-12 else int(rng.choice(len(xp), p=d2 / total))
                idx.append(pick)
                d2 = np.minimum(d2, ((joint - joint[pick]) ** 2).sum(axis=1))
        chosen = pool_idx[np.asarray(idx, np.int64)]
        centers_x = x[chosen]
        centers_y = y_emb[chosen]
        inv_vx = self.view_scale / self.root_vx
        inv_vy = 1.0 / self.root_vy
        bc = np.zeros(k_init, np.float64)
        bux = np.zeros((k_init, self.dim_x), np.float64)
        bqx = np.zeros((k_init, self.dim_x), np.float64)
        buy = np.zeros((k_init, self.dim_y), np.float64)
        bqy = np.zeros((k_init, self.dim_y), np.float64)
        bng = np.zeros((k_init, self.n_groups), np.float64)
        bnv = np.zeros((k_init, self.vocabulary), np.float64) if self.exact_token_table else None
        cx2 = (centers_x * centers_x * inv_vx).sum(-1)
        cy2 = (centers_y * centers_y * inv_vy).sum(-1)
        block = 4096
        for start in range(0, n, block):
            xb = np.asarray(x[start:start + block], np.float64)
            yb = np.asarray(y_emb[start:start + block], np.float64)
            dx = (xb * xb) @ inv_vx[:, None] - 2.0 * xb @ (centers_x * inv_vx).T + cx2[None, :]
            dy = (yb * yb) @ inv_vy[:, None] - 2.0 * yb @ (centers_y * inv_vy).T + cy2[None, :]
            assign = (dx + self.target_weight * dy).argmin(axis=1)
            m_b = len(xb)
            t = np.zeros((m_b, k_init), np.float64)
            t[np.arange(m_b), assign] = 1.0
            bc += t.sum(0)
            bux += t.T @ xb
            bqx += t.T @ (xb * xb)
            buy += t.T @ yb
            bqy += t.T @ (yb * yb)
            gb = y_grp[start:start + block]
            oh_g = np.zeros((m_b, self.n_groups), np.float64)
            oh_g[np.arange(m_b), gb] = 1.0
            bng += t.T @ oh_g
            if self.exact_token_table:
                np.add.at(bnv, (assign, y_tok[start:start + block]), 1.0)
        empty = np.flatnonzero(bc < 1.0)
        for e_k in empty:
            c_idx = int(chosen[e_k])
            bc[e_k] = 1.0
            bux[e_k] = x[c_idx]
            bqx[e_k] = x[c_idx] * x[c_idx]
            buy[e_k] = y_emb[c_idx]
            bqy[e_k] = y_emb[c_idx] * y_emb[c_idx]
            bng[e_k, y_grp[c_idx]] = 1.0
            if self.exact_token_table:
                bnv[e_k, y_tok[c_idx]] = 1.0
        self.C, self.Ux, self.Qx, self.Uy, self.Qy, self.Ng, self.Nv = bc, bux, bqx, buy, bqy, bng, bnv
        self.Sv_idx = np.full((k_init, self.sparse_cap), -1, np.int32)
        self.Sv_val = np.zeros((k_init, self.sparse_cap), np.float64)
        self.Sv_tot = np.zeros(k_init, np.float64)
        self.Sv_dist = np.zeros(k_init, np.float64)
        self.loss_sum = np.zeros(k_init, np.float64)
        self.loss_mass = np.zeros(k_init, np.float64)
        self.split_cooldown = 0
        self._invalidate()

    def _batch_stats_chunked(self, x, y_emb, y_grp, y_tok, group_prior, unigram=None, block=4096, collect_sparse=False):
        k = self.k
        bc = np.zeros(k, np.float64)
        bux = np.zeros((k, self.dim_x), np.float64)
        bqx = np.zeros((k, self.dim_x), np.float64)
        buy = np.zeros((k, self.dim_y), np.float64)
        bqy = np.zeros((k, self.dim_y), np.float64)
        bng = np.zeros((k, self.n_groups), np.float64)
        bnv = np.zeros((k, self.vocabulary), np.float64) if self.exact_token_table else None
        factors = self._joint_route_factors(group_prior, unigram=unigram)
        do_sparse = bool(collect_sparse and not self.exact_token_table)
        c_parts, w_parts, y_parts = ([], [], []) if do_sparse else (None, None, None)
        top_r = min(3, k)

        for start in range(0, len(x), block):
            end = start + block
            gb = y_grp[start:end]
            tb = y_tok[start:end]
            t, xb, yb = self._route_joint_with_factors(x[start:end], y_emb[start:end], gb, tb, factors)
            m_b = len(xb)
            bc += t.sum(0)
            bux += t.T @ xb
            bqx += t.T @ (xb * xb)
            buy += t.T @ yb
            bqy += t.T @ (yb * yb)
            oh_g = np.zeros((m_b, self.n_groups), np.float64)
            oh_g[np.arange(m_b), gb] = 1.0
            bng += t.T @ oh_g
            if self.exact_token_table:
                if self.vocabulary <= 512:
                    oh_v = np.zeros((m_b, self.vocabulary), np.float64)
                    oh_v[np.arange(m_b), tb] = 1.0
                    bnv += t.T @ oh_v
                else:
                    np.add.at(bnv, (slice(None), tb), t.T)
            elif do_sparse:
                if k > top_r:
                    top_idx = np.argpartition(-t, top_r - 1, axis=1)[:, :top_r]
                    w_sub = t[np.arange(m_b)[:, None], top_idx]
                    cf = top_idx.reshape(-1)
                    wf = w_sub.reshape(-1)
                    yf = np.repeat(tb, top_r)
                else:
                    cols_grid = np.broadcast_to(np.arange(k)[None, :], (m_b, k))
                    cf = cols_grid.reshape(-1)
                    wf = t.reshape(-1)
                    yf = np.repeat(tb, k)
                alive = wf >= 0.03
                if np.any(alive):
                    c_parts.append(cf[alive])
                    w_parts.append(wf[alive])
                    y_parts.append(yf[alive])

        stats = (bc, bux, bqx, buy, bqy, bng, bnv)
        if do_sparse:
            return stats, (bc.copy(), c_parts, w_parts, y_parts)
        return stats

    def _apply_stats(self, bc, bux, bqx, buy, bqy, bng, bnv, step, accumulate=False):
        if accumulate and self.k == len(bc) and float(self.C.sum()) > 0.0 and float(bc.sum()) > 0.0:
            old_tot = float(self.C.sum())
            b_tot = float(bc.sum())
            new_tot = old_tot + b_tot
            rho = b_tot / new_tot
            so = new_tot / old_tot
            sb = new_tot / b_tot
            old_c = self.C * so
            self.C, self.Ux, self.Qx = natural_em_step(old_c, self.Ux * so, self.Qx * so, bc * sb, bux * sb, bqx * sb, rho, np)
            _, self.Uy, self.Qy = natural_em_step(old_c, self.Uy * so, self.Qy * so, bc * sb, buy * sb, bqy * sb, rho, np)
            self.Ng = self.Ng + bng
            if self.exact_token_table and bnv is not None:
                self.Nv = self.Nv + bnv
        elif self.k != len(bc) or step >= 1.0:
            self.C, self.Ux, self.Qx = bc, bux, bqx
            self.Uy, self.Qy = buy, bqy
            self.Ng = bng
            self.Nv = bnv
        else:
            old_c = self.C.copy()
            self.C, self.Ux, self.Qx = natural_em_step(old_c, self.Ux, self.Qx, bc, bux, bqx, step, np)
            _, self.Uy, self.Qy = natural_em_step(old_c, self.Uy, self.Qy, bc, buy, bqy, step, np)
            keep = 1.0 - step
            self.Ng = keep * self.Ng + step * bng
            if self.exact_token_table and bnv is not None:
                self.Nv = keep * self.Nv + step * bnv
        if len(self.loss_sum) != self.k:
            self.loss_sum = np.zeros(self.k, np.float64)
            self.loss_mass = np.zeros(self.k, np.float64)
        self._invalidate()

    def route_context(self, x):
        """Posterior membership T(z = k | x) using ONLY observed context x (marginalizing y)."""
        inv_vx, gx_inv_vx, const_x = self._ctx_route_factors()
        n = len(x)
        scale = 0.5 * self.view_scale
        if n <= 8192:
            x64 = np.asarray(x, np.float64)
            quad = (x64 * x64) @ inv_vx.T - 2.0 * (x64 @ gx_inv_vx.T)
            return _softmax(const_x[None, :] - scale * quad, axis=-1)
        out = np.empty((n, self.k), np.float64)
        for start in range(0, n, 8192):
            end = min(start + 8192, n)
            x64 = np.asarray(x[start:end], np.float64)
            quad = (x64 * x64) @ inv_vx.T - 2.0 * (x64 @ gx_inv_vx.T)
            out[start:end] = _softmax(const_x[None, :] - scale * quad, axis=-1)
        return out

    def route_joint(self, x, y_emb, y_grp, group_prior, y_tok=None, unigram=None):
        """Target-weighted posterior membership T(z = k | x, y) during training."""
        factors = self._joint_route_factors(group_prior, unigram=unigram)
        t, _, _ = self._route_joint_with_factors(x, y_emb, y_grp, y_tok, factors)
        return t

    def _commit_sparse_pairs(self, batch_tot, c_parts, w_parts, y_parts, step, unigram=None, accumulate=False):
        if self.exact_token_table:
            return
        k = self.k
        B = self.sparse_cap
        c_flat = np.concatenate(c_parts) if c_parts else np.zeros(0, np.int64)
        w_flat = np.concatenate(w_parts) if w_parts else np.zeros(0, np.float64)
        y_flat = np.concatenate(y_parts) if y_parts else np.zeros(0, np.int64)
        order = np.argsort(c_flat, kind='stable')
        c_sorted, w_sorted, y_sorted = c_flat[order], w_flat[order], y_flat[order]
        cuts = np.searchsorted(c_sorted, np.arange(k + 1))

        new_idx = np.full((k, B), -1, np.int32)
        new_val = np.zeros((k, B), np.float64)
        new_tot = np.zeros(k, np.float64)
        new_dist = np.zeros(k, np.float64)
        has_prev = len(self.Sv_tot) == k
        if accumulate and has_prev:
            keep_s, batch_s = 1.0, 1.0
        elif not has_prev or step >= 1.0:
            keep_s, batch_s = 0.0, 1.0
        else:
            keep_s, batch_s = 1.0 - step, step

        for ci in range(k):
            a, b = int(cuts[ci]), int(cuts[ci + 1])
            tot_ci = (keep_s * float(self.Sv_tot[ci]) if has_prev else 0.0) + batch_s * float(batch_tot[ci])
            if b <= a and has_prev and keep_s > 0.0:
                new_idx[ci] = self.Sv_idx[ci]
                new_val[ci] = self.Sv_val[ci] * keep_s
                new_tot[ci] = max(tot_ci, float(new_val[ci, new_idx[ci] >= 0].sum()))
                new_dist[ci] = float(self.Sv_dist[ci])
                continue
            tok_parts, val_parts = [], []
            if keep_s > 0.0 and has_prev:
                valid = self.Sv_idx[ci] >= 0
                if np.any(valid):
                    tok_parts.append(self.Sv_idx[ci, valid].astype(np.int64))
                    val_parts.append(self.Sv_val[ci, valid] * keep_s)
            if b > a:
                utoks, inv = np.unique(y_sorted[a:b], return_inverse=True)
                ws = np.bincount(inv, weights=w_sorted[a:b]) * batch_s
                tok_parts.append(utoks.astype(np.int64))
                val_parts.append(ws)
            if tok_parts:
                all_t = np.concatenate(tok_parts)
                all_v = np.concatenate(val_parts)
                ut, inv = np.unique(all_t, return_inverse=True)
                merged_v = np.bincount(inv, weights=all_v)
                full_dist = max(float(len(ut)), keep_s * float(self.Sv_dist[ci]) if has_prev else 0.0)
                if len(ut) > B:
                    if unigram is not None and tot_ci > 0.0:
                        pk = np.maximum(merged_v / tot_ci, 1e-12)
                        pu = np.maximum(unigram[ut], 1e-12)
                        score = merged_v * (np.abs(np.log(pk / pu)) + 0.25)
                    else:
                        score = merged_v
                    top_b = np.argpartition(-score, B - 1)[:B]
                    ut, merged_v = ut[top_b], merged_v[top_b]
                    ord_k = np.argsort(ut)
                    ut, merged_v = ut[ord_k], merged_v[ord_k]
                m_len = len(ut)
                new_idx[ci, :m_len] = ut.astype(np.int32)
                new_val[ci, :m_len] = merged_v
                new_tot[ci] = max(tot_ci, float(merged_v.sum()))
                new_dist[ci] = max(full_dist, float(m_len))
        self.Sv_idx, self.Sv_val, self.Sv_tot, self.Sv_dist = new_idx, new_val, new_tot, new_dist
        self._invalidate()

    def _sparse_lookup_targets(self, y_tok):
        """Return N_k(y_tok[n]) matrix of shape (N, K) from compact sparse follower table."""
        N = len(y_tok)
        k = self.k
        out = np.zeros((N, k), np.float64)
        for ci in range(k):
            valid = self.Sv_idx[ci] >= 0
            if not np.any(valid):
                continue
            keys_s = self.Sv_idx[ci, valid]
            vals_s = self.Sv_val[ci, valid]
            m_len = len(keys_s)
            if m_len > 1 and keys_s[0] > keys_s[-1]:
                order = np.argsort(keys_s)
                keys_s, vals_s = keys_s[order], vals_s[order]
            pos = np.searchsorted(keys_s, y_tok)
            pos_c = np.minimum(pos, m_len - 1)
            hit = keys_s[pos_c] == y_tok
            out[hit, ci] = vals_s[pos_c[hit]]
        return out

    def em_update(self, x, y_emb, y_grp, y_tok, group_prior, step=1.0, iters=1, unigram=None, accumulate=False):
        """Run single-pass target-weighted Natural-EM iterations (or exact online accumulation across pieces)."""
        want_sparse = not self.exact_token_table
        if accumulate:
            if want_sparse:
                stats, sp_data = self._batch_stats_chunked(x, y_emb, y_grp, y_tok, group_prior, unigram=unigram, collect_sparse=True)
                self._apply_stats(*stats, step=step, accumulate=True)
                self._commit_sparse_pairs(*sp_data, step=step, unigram=unigram, accumulate=True)
            else:
                stats = self._batch_stats_chunked(x, y_emb, y_grp, y_tok, group_prior, unigram=unigram)
                self._apply_stats(*stats, step=step, accumulate=True)
            return
        n_it = max(1, int(iters))
        for it in range(n_it):
            last_it = (it == n_it - 1)
            if want_sparse and last_it:
                stats, sp_data = self._batch_stats_chunked(x, y_emb, y_grp, y_tok, group_prior, unigram=unigram, collect_sparse=True)
                self._apply_stats(*stats, step=step)
                self._commit_sparse_pairs(*sp_data, step=step, unigram=unigram, accumulate=False)
            else:
                stats = self._batch_stats_chunked(x, y_emb, y_grp, y_tok, group_prior, unigram=unigram)
                self._apply_stats(*stats, step=step)

    def residual_only(self, x):
        """L3-cache-friendly standardized residual without materializing the full (N, K) float64 responsibility matrix."""
        _, gx, vx, _, _ = self.parameters()
        inv_vx, gx_inv_vx, const_x = self._ctx_route_factors()
        n = len(x)
        scale = 0.5 * self.view_scale
        out = np.empty((n, self.dim_x), np.float32)
        for start in range(0, n, 8192):
            end = min(start + 8192, n)
            x64 = np.asarray(x[start:end], np.float64)
            quad = (x64 * x64) @ inv_vx.T - 2.0 * (x64 @ gx_inv_vx.T)
            tb = _softmax(const_x[None, :] - scale * quad, axis=-1)
            out[start:end] = ((x64 - tb @ gx) / np.sqrt(tb @ vx + 1e-4)).astype(np.float32)
        return out

    def residual(self, x, t=None):
        """Standardized context residual (x - g_bar) / s_bar passed to the next level."""
        if t is None:
            t = self.route_context(x)
        _, gx, vx, _, _ = self.parameters()
        n = len(x)
        if n <= 8192:
            g_bar = t @ gx
            s_bar = np.sqrt(t @ vx + 1e-4)
            return ((x - g_bar) / s_bar).astype(np.float32), t
        out = np.empty((n, self.dim_x), np.float32)
        for start in range(0, n, 8192):
            end = min(start + 8192, n)
            tb = t[start:end]
            out[start:end] = ((x[start:end] - tb @ gx) / np.sqrt(tb @ vx + 1e-4)).astype(np.float32)
        return out, t

    def group_probs(self, t, prior_g):
        dist_g = (self.Ng > 1e-6).sum(axis=1, keepdims=True)
        c_g = self.Ng.sum(axis=1, keepdims=True)
        if prior_g.ndim == 1:
            p_kg = categorical_reading(self.Ng, c_g, dist_g, prior_g[None, :], self.group_kappa, np)
            return t @ p_kg
        w_k = self.group_kappa * np.maximum(dist_g[:, 0], 1.0)
        denom = c_g[:, 0] + w_k
        return t @ (self.Ng / denom[:, None]) + (t @ (w_k / denom))[:, None] * prior_g

    def token_probs_full(self, t, prior_v, prior_g, unit_embeddings, members_by_group, unigram,
                         groups=None, group_log_pu=None, group_pu=None,
                         grp_order=None, grp_cuts=None, grp_nonempty=None):
        N = len(t)
        V = self.vocabulary
        if self.exact_token_table and self.Nv is not None:
            dist_v = (self.Nv > 1e-6).sum(axis=1, keepdims=True)
            c_v = self.Nv.sum(axis=1, keepdims=True)
            w_k = self.token_kappa * np.maximum(dist_v[:, 0], 1.0)
            denom = c_v[:, 0] + w_k
            out = t @ (self.Nv / denom[:, None]) + (t @ (w_k / denom))[:, None] * prior_v
            return out, prior_g

        pg = self.group_probs(t, prior_g)
        eta = self.level_mix
        if eta > 0.0:
            _, _, _, gy, _ = self.parameters()
            y_hat = t @ gy
            scale = self.inv_scale
            if groups is not None and scale == 0.0 and (group_pu is not None or group_log_pu is not None):
                pu_vec = group_pu if group_pu is not None else np.exp(group_log_pu)
                p_cont = pg[:, groups] * pu_vec[None, :]
            elif groups is not None and group_log_pu is not None and N == 1:
                logits_1d = (y_hat[0] @ unit_embeddings.T) * scale + group_log_pu
                if grp_order is not None and grp_cuts is not None and grp_nonempty is not None and len(grp_cuts):
                    ls = logits_1d[grp_order]
                    g_max = np.full(self.n_groups, -np.inf, np.float64)
                    g_max[grp_nonempty] = np.maximum.reduceat(ls, grp_cuts)
                    e = np.exp(logits_1d - g_max[groups])
                    g_sum = np.zeros(self.n_groups, np.float64)
                    g_sum[grp_nonempty] = np.add.reduceat(e[grp_order], grp_cuts)
                else:
                    g_max = np.full(self.n_groups, -np.inf, np.float64)
                    np.maximum.at(g_max, groups, logits_1d)
                    e = np.exp(logits_1d - g_max[groups])
                    g_sum = np.bincount(groups, weights=e, minlength=self.n_groups)
                p_cont = (pg[0, groups] * (e / np.maximum(g_sum[groups], 1e-300)))[None, :]
            else:
                p_cont = np.empty((N, V), np.float64)
                for gid, mem in enumerate(members_by_group):
                    pu = unigram[mem]
                    pu = pu / max(float(pu.sum()), 1e-30)
                    if scale != 0.0:
                        logits = (y_hat @ unit_embeddings[mem].T) * scale + np.log(np.maximum(pu, 1e-30))[None, :]
                        p_cont[:, mem] = pg[:, gid:gid + 1] * _softmax(logits, axis=1)
                    else:
                        p_cont[:, mem] = pg[:, gid:gid + 1] * pu[None, :]
            out = p_cont if eta >= 1.0 else ((1.0 - eta) * prior_v + eta * p_cont)
        else:
            out = prior_v.copy()

        if len(self.Sv_tot) == self.k and float(self.Sv_tot.sum()) > 0.0:
            rem_k = np.maximum(self.Sv_tot - self._sv_kept_sum(), 0.0)
            w_k = self.token_kappa * np.maximum(self.Sv_dist, 1.0)
            denom = self.Sv_tot + w_k
            carry = (t @ ((rem_k + w_k) / denom))[:, None]
            out = carry * out
            active_c = np.flatnonzero(t.max(axis=0) > 1e-12)
            for ci in active_c:
                valid = self.Sv_idx[ci] >= 0
                if not np.any(valid):
                    continue
                toks = self.Sv_idx[ci, valid]
                vals = self.Sv_val[ci, valid] / denom[ci]
                if N == 1:
                    out[0, toks] += float(t[0, ci]) * vals
                else:
                    out[:, toks] += t[:, ci:ci + 1] * vals[None, :]
        return out, pg

    def target_probs(self, t, y_tok, y_grp, prior_tok, prior_grp, unit_embeddings, members_by_group, unigram):
        if self.exact_token_table and self.Nv is not None:
            dist_v = (self.Nv > 1e-6).sum(axis=1)
            c_v = self.Nv.sum(axis=1)
            w_k = self.token_kappa * np.maximum(dist_v, 1.0)
            denom = c_v + w_k
            own = (t * (self.Nv[:, y_tok].T / denom[None, :])).sum(axis=1)
            return np.maximum(own + (t @ (w_k / denom)) * prior_tok, 1e-300), prior_grp

        dist_g = (self.Ng > 1e-6).sum(axis=1)
        c_g = self.Ng.sum(axis=1)
        w_k = self.group_kappa * np.maximum(dist_g, 1.0)
        denom_g = c_g + w_k
        p_g = (t * (self.Ng[:, y_grp].T / denom_g[None, :])).sum(axis=1) + (t @ (w_k / denom_g)) * prior_grp

        eta = self.level_mix
        if eta > 0.0:
            _, _, _, gy, _ = self.parameters()
            y_hat = t @ gy
            p_in = np.empty(len(y_tok), np.float64)
            scale = self.inv_scale
            for gid in np.unique(y_grp):
                rows = np.flatnonzero(y_grp == gid)
                mem = members_by_group[int(gid)]
                pu = unigram[mem]
                pu = pu / max(float(pu.sum()), 1e-30)
                pos = np.searchsorted(mem, y_tok[rows])
                if scale != 0.0:
                    logits = (y_hat[rows] @ unit_embeddings[mem].T) * scale + np.log(np.maximum(pu, 1e-30))[None, :]
                    probs = _softmax(logits, axis=1)
                    p_in[rows] = probs[np.arange(len(rows)), pos]
                else:
                    p_in[rows] = pu[pos]
            p_cont = p_g * p_in
            base_p = p_cont if eta >= 1.0 else ((1.0 - eta) * prior_tok + eta * p_cont)
        else:
            base_p = prior_tok

        base_p = np.maximum(base_p, 1e-300)
        if len(self.Sv_tot) == self.k and float(self.Sv_tot.sum()) > 0.0:
            rem_v = np.maximum(self.Sv_tot - self._sv_kept_sum(), 0.0)
            w_v = self.token_kappa * np.maximum(self.Sv_dist, 1.0)
            denom_v = self.Sv_tot + w_v
            n_hit = self._sparse_lookup_targets(y_tok)
            own = (t * (n_hit / denom_v[None, :])).sum(axis=1)
            return np.maximum(own + (t @ ((rem_v + w_v) / denom_v)) * base_p, 1e-300), p_g
        return base_p, p_g

    def record_losses(self, t, nll):
        self.loss_sum += t.T @ nll
        self.loss_mass += t.sum(axis=0)

    def concept_usage(self):
        if self.k == 0:
            return 0.0, 0.0, np.zeros(0)
        share = self.C / max(float(self.C.sum()), 1e-30)
        ent = -(share[share > 0] * np.log(share[share > 0])).sum()
        eff_k = float(np.exp(ent))
        _, gx, _, _, _ = self.parameters()
        if self.k <= 1:
            return eff_k, 0.0, share
        gn = gx / np.maximum(np.linalg.norm(gx, axis=1, keepdims=True), 1e-12)
        cos = gn @ gn.T
        np.fill_diagonal(cos, -1.0)
        return eff_k, float(cos.max(axis=1).mean()), share

    def clone(self):
        other = ConceptLevel(
            self.dim_x, self.dim_y, self.n_groups, self.vocabulary,
            kappa=self.kappa, group_kappa=self.group_kappa, token_kappa=self.token_kappa,
            target_weight=self.target_weight, exact_token_table=self.exact_token_table,
            inv_scale=self.inv_scale, level_mix=self.level_mix,
        )
        other.sparse_cap = self.sparse_cap
        other.split_cooldown = self.split_cooldown
        other.C = self.C.copy()
        other.Ux = self.Ux.copy()
        other.Qx = self.Qx.copy()
        other.Uy = self.Uy.copy()
        other.Qy = self.Qy.copy()
        other.Ng = self.Ng.copy()
        other.Nv = None if self.Nv is None else self.Nv.copy()
        other.root_vx = self.root_vx.copy()
        other.root_vy = self.root_vy.copy()
        other.Sv_idx = self.Sv_idx.copy()
        other.Sv_val = self.Sv_val.copy()
        other.Sv_tot = self.Sv_tot.copy()
        other.Sv_dist = self.Sv_dist.copy()
        other.loss_sum = self.loss_sum.copy()
        other.loss_mass = self.loss_mass.copy()
        return other

    def split_indices(self, indices, x, y_emb, y_grp, y_tok, group_prior, unigram=None):
        """Selectively split ONLY the listed concepts via local responsibility-partitioning EM while conserving
        100% of multi-step historical corpus moments, group counts, and sparse follower counts across the two children."""
        indices = [int(i) for i in indices if 0 <= int(i) < self.k]
        if not indices:
            return 0
        if len(x) > 65536:
            stride = max(1, len(x) // 65536)
            x, y_emb, y_grp, y_tok = x[::stride], y_emb[::stride], y_grp[::stride], y_tok[::stride]
        t_cols = []
        block = 4096
        idx_arr = np.asarray(indices, np.int64)
        factors = self._joint_route_factors(group_prior, unigram=unigram)
        for start in range(0, len(x), block):
            end = start + block
            tb, _, _ = self._route_joint_with_factors(x[start:end], y_emb[start:end], y_grp[start:end], y_tok[start:end], factors)
            t_cols.append(tb[:, idx_arr])
        t_sub = np.concatenate(t_cols, axis=0) if t_cols else np.zeros((0, len(indices)), np.float64)
        _, gx, vx, gy, vy = self.parameters()
        keep_mask = np.ones(self.k, dtype=bool)
        new_C, new_Ux, new_Qx, new_Uy, new_Qy, new_Ng = [], [], [], [], [], []
        new_Nv = [] if self.exact_token_table else None
        new_Sv_idx, new_Sv_val, new_Sv_tot, new_Sv_dist = [], [], [], []
        sx = math.sqrt(self.view_scale)
        sy = math.sqrt(max(self.target_weight, 0.5))
        has_sv = (not self.exact_token_table) and (len(self.Sv_tot) == self.k)

        for pos_i, idx in enumerate(indices):
            w = t_sub[:, pos_i]
            thresh = min(0.04, 0.25 / max(self.k, 1))
            sel = np.flatnonzero(w > thresh)
            if len(sel) < 8:
                continue
            xb_s = np.asarray(x[sel], np.float64)
            yb_s = np.asarray(y_emb[sel], np.float64)
            gb_s = y_grp[sel]
            tb_s = y_tok[sel]
            ws = w[sel]
            xs = (xb_s - gx[idx]) * sx
            ys = (yb_s - gy[idx]) * sy
            joint = np.concatenate([xs, ys], axis=1)
            cov = (joint * ws[:, None]).T @ joint / max(float(ws.sum()), 1e-9)
            _, eigvecs = np.linalg.eigh(cov)
            axis = _canonical_columns(eigvecs[:, -1:])[:, 0]
            proj = joint @ axis
            med = float(np.median(proj))
            r_right = np.where(proj > med, 0.9, 0.1)

            # Local 2-child EM within parent responsibility ws: refines the split without perturbing unsplit concepts.
            for _ in range(2):
                w0 = ws * (1.0 - r_right)
                w1 = ws * r_right
                c0, c1 = max(float(w0.sum()), 1e-9), max(float(w1.sum()), 1e-9)
                gx0, vx0 = centre_variance(np.array([c0]), (w0 @ xb_s)[None, :], (w0 @ (xb_s * xb_s))[None, :], self.root_vx[None, :], self.kappa, np)
                gx1, vx1 = centre_variance(np.array([c1]), (w1 @ xb_s)[None, :], (w1 @ (xb_s * xb_s))[None, :], self.root_vx[None, :], self.kappa, np)
                gy0, vy0 = centre_variance(np.array([c0]), (w0 @ yb_s)[None, :], (w0 @ (yb_s * yb_s))[None, :], self.root_vy[None, :], self.kappa, np)
                gy1, vy1 = centre_variance(np.array([c1]), (w1 @ yb_s)[None, :], (w1 @ (yb_s * yb_s))[None, :], self.root_vy[None, :], self.kappa, np)
                vx0, vx1 = np.maximum(vx0[0], 0.015), np.maximum(vx1[0], 0.015)
                vy0, vy1 = np.maximum(vy0[0], 0.015), np.maximum(vy1[0], 0.015)
                ll0 = (math.log(c0) - 0.5 * self.view_scale * (((xb_s - gx0[0]) ** 2 / vx0).sum(1) + np.log(vx0).sum())
                       - 0.5 * self.target_weight * (((yb_s - gy0[0]) ** 2 / vy0).sum(1) + np.log(vy0).sum()))
                ll1 = (math.log(c1) - 0.5 * self.view_scale * (((xb_s - gx1[0]) ** 2 / vx1).sum(1) + np.log(vx1).sum())
                       - 0.5 * self.target_weight * (((yb_s - gy1[0]) ** 2 / vy1).sum(1) + np.log(vy1).sum()))
                r_right = 1.0 / (1.0 + np.exp(-np.clip(ll1 - ll0, -40.0, 40.0)))

            w0 = ws * (1.0 - r_right)
            w1 = ws * r_right
            w0_sum, w1_sum = float(w0.sum()), float(w1.sum())
            if min(w0_sum, w1_sum) < 2.0:
                continue
            w_tot = max(w0_sum + w1_sum, 1e-9)
            f0, f1 = w0_sum / w_tot, w1_sum / w_tot
            parent_c = max(float(self.C[idx]), w_tot)
            has_hist = parent_c > 1.25 * w_tot
            keep_mask[idx] = False

            # Sample moments and historical barycenter anchoring (f0 * mu0 + f1 * mu1 == mu_parent)
            mx_bar = ((w0 + w1) @ xb_s) / w_tot
            my_bar = ((w0 + w1) @ yb_s) / w_tot
            ng0 = np.bincount(gb_s, weights=w0, minlength=self.n_groups)
            ng1 = np.bincount(gb_s, weights=w1, minlength=self.n_groups)
            tau = 2.0
            r0_g = (ng0 + tau * f0) / (ng0 + ng1 + tau)
            r_g_pair = (r0_g, 1.0 - r0_g)

            if self.exact_token_table:
                nv0 = np.bincount(tb_s, weights=w0, minlength=self.vocabulary)
                nv1 = np.bincount(tb_s, weights=w1, minlength=self.vocabulary)
                r0_v = (nv0 + tau * f0) / (nv0 + nv1 + tau)
                r_v_pair = (r0_v, 1.0 - r0_v)
                nv_emp_pair = (nv0, nv1)
            else:
                ut_s, inv_s = np.unique(tb_s, return_inverse=True)
                sv0_emp = np.bincount(inv_s, weights=w0)
                sv1_emp = np.bincount(inv_s, weights=w1)
                if has_sv and has_hist:
                    p_valid = self.Sv_idx[idx] >= 0
                    p_toks = self.Sv_idx[idx, p_valid].astype(np.int64)
                    p_vals = self.Sv_val[idx, p_valid]
                    union_t = np.unique(np.concatenate([ut_s.astype(np.int64), p_toks])) if len(p_toks) else ut_s.astype(np.int64)
                    emp0_u = np.zeros(len(union_t), np.float64)
                    emp1_u = np.zeros(len(union_t), np.float64)
                    pos_e = np.searchsorted(union_t, ut_s)
                    emp0_u[pos_e] = sv0_emp
                    emp1_u[pos_e] = sv1_emp
                    hist_u = np.zeros(len(union_t), np.float64)
                    if len(p_toks):
                        pos_p = np.searchsorted(union_t, p_toks)
                        hist_u[pos_p] = p_vals
                    r0_u = (emp0_u + tau * f0) / (emp0_u + emp1_u + tau)
                    sv_hist_sum = float(self.Sv_tot[idx])
                    # Partition the parent follower counts with the child responsibilities (sum = parent).
                    sv_u_pair = (r0_u * hist_u, (1.0 - r0_u) * hist_u)
                    sv_tot_pair = (sv_hist_sum * f0, sv_hist_sum * f1)
                    sv_dist_base = max(float(len(union_t)), float(self.Sv_dist[idx]))
                else:
                    union_t = ut_s.astype(np.int64)
                    scale_0 = (parent_c * f0) / max(w0_sum, 1e-9)
                    scale_1 = (parent_c * f1) / max(w1_sum, 1e-9)
                    sv_u_pair = (sv0_emp * scale_0, sv1_emp * scale_1)
                    sv_tot_pair = (parent_c * f0, parent_c * f1)
                    sv_dist_base = float(len(union_t))

            for child_i, (wp, wp_sum, frac) in enumerate(((w0, w0_sum, f0), (w1, w1_sum, f1))):
                c_child = parent_c * frac
                new_C.append(c_child)
                mx_s = (wp @ xb_s) / wp_sum
                my_s = (wp @ yb_s) / wp_sum
                vx_s = np.maximum((wp @ (xb_s * xb_s)) / wp_sum - mx_s * mx_s, 0.015)
                vy_s = np.maximum((wp @ (yb_s * yb_s)) / wp_sum - my_s * my_s, 0.015)
                if has_hist:
                    mx_c = gx[idx] + (mx_s - mx_bar)
                    my_c = gy[idx] + (my_s - my_bar)
                    vx_c = 0.5 * vx_s + 0.5 * vx[idx]
                    vy_c = 0.5 * vy_s + 0.5 * vy[idx]
                else:
                    mx_c, my_c, vx_c, vy_c = mx_s, my_s, vx_s, vy_s
                new_Ux.append(c_child * mx_c)
                new_Qx.append(c_child * (vx_c + mx_c * mx_c))
                new_Uy.append(c_child * my_c)
                new_Qy.append(c_child * (vy_c + my_c * my_c))

                ng_emp = ng0 if child_i == 0 else ng1
                hist_ng = self.Ng[idx]
                # Partition the parent's historical group counts with the child responsibilities: the two
                # children sum back to the parent row exactly, per group. The current sample only shapes the
                # split; its mass is already part of the parent (adding it again shifts the group totals).
                ng_child = (hist_ng * r_g_pair[child_i] if float(hist_ng.sum()) > 1e-12
                            else ng_emp * (c_child / wp_sum))
                new_Ng.append(ng_child)

                if self.exact_token_table:
                    nv_emp = nv_emp_pair[child_i]
                    if self.Nv is not None:
                        hist_nv = self.Nv[idx]
                        nv_child = (hist_nv * r_v_pair[child_i] if float(hist_nv.sum()) > 1e-12
                                    else nv_emp * (c_child / wp_sum))
                    else:
                        nv_child = nv_emp * (c_child / wp_sum)
                    new_Nv.append(nv_child)
                else:
                    s_idx = np.full(self.sparse_cap, -1, np.int32)
                    s_val = np.zeros(self.sparse_cap, np.float64)
                    utoks = union_t
                    uvals = sv_u_pair[child_i]
                    pos_nz = uvals > 1e-9
                    utoks, uvals = utoks[pos_nz], uvals[pos_nz]
                    if len(utoks) > self.sparse_cap:
                        ord_u = np.argpartition(-uvals, self.sparse_cap - 1)[:self.sparse_cap]
                        utoks, uvals = utoks[ord_u], uvals[ord_u]
                        ord_k = np.argsort(utoks)
                        utoks, uvals = utoks[ord_k], uvals[ord_k]
                    m_len = len(utoks)
                    s_idx[:m_len] = utoks.astype(np.int32)
                    s_val[:m_len] = uvals
                    new_Sv_idx.append(s_idx)
                    new_Sv_val.append(s_val)
                    # The stored total is the parent's total split by the child fraction: the two children
                    # sum back to the parent exactly, even when the follower list is truncated to the top-B.
                    new_Sv_tot.append(max(float(sv_tot_pair[child_i]), 1e-12))
                    new_Sv_dist.append(max(sv_dist_base * frac, float(m_len)))

        if not new_C:
            return 0
        self.C = np.concatenate([self.C[keep_mask], np.asarray(new_C, np.float64)], axis=0)
        self.Ux = np.concatenate([self.Ux[keep_mask], np.asarray(new_Ux, np.float64)], axis=0)
        self.Qx = np.concatenate([self.Qx[keep_mask], np.asarray(new_Qx, np.float64)], axis=0)
        self.Uy = np.concatenate([self.Uy[keep_mask], np.asarray(new_Uy, np.float64)], axis=0)
        self.Qy = np.concatenate([self.Qy[keep_mask], np.asarray(new_Qy, np.float64)], axis=0)
        self.Ng = np.concatenate([self.Ng[keep_mask], np.asarray(new_Ng, np.float64)], axis=0)
        if self.exact_token_table:
            self.Nv = np.concatenate([self.Nv[keep_mask], np.asarray(new_Nv, np.float64)], axis=0)
        else:
            kept_n = int(keep_mask.sum())
            base_idx = self.Sv_idx[keep_mask] if has_sv else np.full((kept_n, self.sparse_cap), -1, np.int32)
            base_val = self.Sv_val[keep_mask] if has_sv else np.zeros((kept_n, self.sparse_cap), np.float64)
            base_tot = self.Sv_tot[keep_mask] if has_sv else np.zeros(kept_n, np.float64)
            base_dst = self.Sv_dist[keep_mask] if has_sv else np.zeros(kept_n, np.float64)
            self.Sv_idx = np.concatenate([base_idx, np.asarray(new_Sv_idx, np.int32)], axis=0)
            self.Sv_val = np.concatenate([base_val, np.asarray(new_Sv_val, np.float64)], axis=0)
            self.Sv_tot = np.concatenate([base_tot, np.asarray(new_Sv_tot, np.float64)], axis=0)
            self.Sv_dist = np.concatenate([base_dst, np.asarray(new_Sv_dist, np.float64)], axis=0)
        self.loss_sum = np.zeros(self.k, np.float64)
        self.loss_mass = np.zeros(self.k, np.float64)
        self._invalidate()
        return len(new_C) // 2

    def merge_redundant(self, cos_threshold=0.92, js_threshold=0.05, min_mass_share=1e-4):
        """Merge dead or redundant concepts by exact sufficient-statistic summation."""
        if self.k <= 2:
            return 0
        _, gx, _, _, _ = self.parameters()
        total_c = max(float(self.C.sum()), 1e-30)
        gn = gx / np.maximum(np.linalg.norm(gx, axis=1, keepdims=True), 1e-12)
        cos = gn @ gn.T
        np.fill_diagonal(cos, -2.0)

        if self.exact_token_table and self.Nv is not None:
            pg = (self.Nv + 1e-6) / np.maximum(self.Nv.sum(axis=1, keepdims=True) + 1e-6 * self.vocabulary, 1e-30)
        else:
            pg = (self.Ng + 1e-6) / np.maximum(self.Ng.sum(axis=1, keepdims=True) + 1e-6 * self.n_groups, 1e-30)

        used = np.zeros(self.k, dtype=bool)
        pairs = []
        dead = np.flatnonzero(self.C / total_c < min_mass_share)
        for i in dead:
            if used[i]:
                continue
            j = int(np.argmax(cos[i]))
            if j != i and not used[j]:
                used[i] = used[j] = True
                pairs.append((j, i))
        tri_i, tri_j = np.triu_indices(self.k, 1)
        high = np.flatnonzero(cos[tri_i, tri_j] >= cos_threshold)
        if len(high):
            order = high[np.argsort(-cos[tri_i[high], tri_j[high]])]
            for pos in order:
                i, j = int(tri_i[pos]), int(tri_j[pos])
                if used[i] or used[j]:
                    continue
                m = 0.5 * (pg[i] + pg[j])
                js = 0.5 * ((pg[i] * np.log(pg[i] / m)).sum() + (pg[j] * np.log(pg[j] / m)).sum())
                if js <= js_threshold:
                    used[i] = used[j] = True
                    pairs.append((i, j))

        if not pairs:
            return 0
        keep = np.ones(self.k, dtype=bool)
        for dst, src in pairs:
            self.C[dst] += self.C[src]
            self.Ux[dst] += self.Ux[src]
            self.Qx[dst] += self.Qx[src]
            self.Uy[dst] += self.Uy[src]
            self.Qy[dst] += self.Qy[src]
            self.Ng[dst] += self.Ng[src]
            if self.exact_token_table and self.Nv is not None:
                self.Nv[dst] += self.Nv[src]
            keep[src] = False
        self.C = self.C[keep]
        self.Ux = self.Ux[keep]
        self.Qx = self.Qx[keep]
        self.Uy = self.Uy[keep]
        self.Qy = self.Qy[keep]
        self.Ng = self.Ng[keep]
        if self.exact_token_table and self.Nv is not None:
            self.Nv = self.Nv[keep]
        elif len(self.Sv_tot) == len(keep):
            for dst, src_i in pairs:
                merged_map = {}
                for r_i in (dst, src_i):
                    v_m = self.Sv_idx[r_i] >= 0
                    for ti, vi in zip(self.Sv_idx[r_i, v_m], self.Sv_val[r_i, v_m]):
                        merged_map[int(ti)] = merged_map.get(int(ti), 0.0) + float(vi)
                self.Sv_idx[dst].fill(-1)
                self.Sv_val[dst].fill(0.0)
                kept_items = sorted(sorted(merged_map.items(), key=lambda kv: -kv[1])[:self.sparse_cap], key=lambda kv: kv[0])
                for slot, (ti, vi) in enumerate(kept_items):
                    self.Sv_idx[dst, slot] = ti
                    self.Sv_val[dst, slot] = vi
                self.Sv_tot[dst] = float(self.Sv_val[dst, :len(kept_items)].astype(np.float64).sum())
                self.Sv_dist[dst] = float(len(kept_items))
            self.Sv_idx = self.Sv_idx[keep]
            self.Sv_val = self.Sv_val[keep]
            self.Sv_tot = self.Sv_tot[keep]
            self.Sv_dist = self.Sv_dist[keep]
        self.loss_sum = np.zeros(self.k, np.float64)
        self.loss_mass = np.zeros(self.k, np.float64)
        self._invalidate()
        return len(pairs)

    def _sync_dim_x(self):
        self.dim_x = int(self.Ux.shape[1])
        n_views = max(float(self.dim_x) / max(float(self.dim_y), 1.0), 1.0)
        self.view_scale = 1.0 / math.sqrt(n_views)
        self._invalidate()

    def _fit_channel_moments(self, col_tr, t_tr, prior_tau=4.0):
        col64 = np.asarray(col_tr, np.float64)
        b_k = t_tr.sum(axis=0, keepdims=True).T
        u_k = t_tr.T @ col64
        q_k = t_tr.T @ (col64 * col64)
        denom = b_k + float(prior_tau)
        mu_hat = u_k / denom
        m2_hat = (q_k + float(prior_tau) * 1.0) / denom
        v_hat = np.maximum(m2_hat - mu_hat * mu_hat, 0.015)
        c_col = self.C[:, None]
        ux_new = c_col * mu_hat
        qx_new = c_col * (v_hat + mu_hat * mu_hat)
        res_next = ((col64 - t_tr @ mu_hat) / np.sqrt(t_tr @ v_hat + 1e-4)).astype(np.float32)
        return ux_new, qx_new, res_next

    def insert_channel(self, ch_pos, col_tr, t_tr, prior_tau=4.0):
        d_e = int(col_tr.shape[1])
        off = int(ch_pos) * d_e
        ux_new, qx_new, res_next = self._fit_channel_moments(col_tr, t_tr, prior_tau=prior_tau)
        self.Ux = np.hstack([self.Ux[:, :off], ux_new, self.Ux[:, off:]])
        self.Qx = np.hstack([self.Qx[:, :off], qx_new, self.Qx[:, off:]])
        self.root_vx = np.r_[self.root_vx[:off], np.ones(d_e, np.float64), self.root_vx[off:]]
        self._sync_dim_x()
        return res_next

    def replace_channel(self, ch_pos, col_tr, t_tr, prior_tau=4.0):
        d_e = int(col_tr.shape[1])
        a, b = int(ch_pos) * d_e, (int(ch_pos) + 1) * d_e
        ux_new, qx_new, res_next = self._fit_channel_moments(col_tr, t_tr, prior_tau=prior_tau)
        self.Ux[:, a:b] = ux_new
        self.Qx[:, a:b] = qx_new
        self.root_vx[a:b] = 1.0
        self._invalidate()
        return res_next

    def drop_channel(self, ch_pos, d_e):
        d_e = int(d_e)
        a, b = int(ch_pos) * d_e, (int(ch_pos) + 1) * d_e
        self.Ux = np.hstack([self.Ux[:, :a], self.Ux[:, b:]])
        self.Qx = np.hstack([self.Qx[:, :a], self.Qx[:, b:]])
        self.root_vx = np.r_[self.root_vx[:a], self.root_vx[b:]]
        self._sync_dim_x()

    def channel_discriminative_scores(self, n_channels, d_e):
        if self.k == 0 or n_channels <= 0:
            return np.zeros(max(n_channels, 0), np.float64)
        _, gx, vx, _, _ = self.parameters()
        pi = np.maximum(self.C, 1e-30) / max(float(self.C.sum()), 1e-30)
        snr = (gx * gx) / np.maximum(vx, 0.015)
        scores = np.zeros(n_channels, np.float64)
        for ch in range(n_channels):
            a, b = ch * d_e, (ch + 1) * d_e
            scores[ch] = float((pi * snr[:, a:b].mean(axis=1)).sum())
        return scores

    def nparams(self):
        total = self.C.size + self.Ux.size + self.Qx.size + self.Uy.size + self.Qy.size + self.Ng.size
        if self.exact_token_table and self.Nv is not None:
            total += self.Nv.size
        elif len(self.Sv_tot) == self.k:
            total += int((self.Sv_idx >= 0).sum())
        return int(total)

    def to_arrays(self, prefix):
        out = {
            f'{prefix}C': self.C,
            f'{prefix}Ux': self.Ux,
            f'{prefix}Qx': self.Qx,
            f'{prefix}Uy': self.Uy,
            f'{prefix}Qy': self.Qy,
            f'{prefix}Ng': self.Ng,
            f'{prefix}root_vx': self.root_vx,
            f'{prefix}root_vy': self.root_vy,
            f'{prefix}meta': np.array([
                self.kappa, self.group_kappa, self.token_kappa, self.target_weight,
                float(self.exact_token_table), self.inv_scale, self.level_mix,
            ], np.float64),
        }
        if self.exact_token_table and self.Nv is not None:
            out[f'{prefix}Nv'] = self.Nv
        elif len(self.Sv_tot) == self.k:
            out[f'{prefix}Sv_idx'] = self.Sv_idx
            out[f'{prefix}Sv_val'] = self.Sv_val
            out[f'{prefix}Sv_tot'] = self.Sv_tot
            out[f'{prefix}Sv_dist'] = self.Sv_dist
        return out

    @classmethod
    def from_arrays(cls, data, prefix, dim_x, dim_y, n_groups, vocabulary, fallback_inv_scale=0.0):
        meta = np.asarray(data[f'{prefix}meta'], np.float64)
        exact = bool(round(float(meta[4])))
        inv_scale = float(meta[5]) if len(meta) >= 6 else float(fallback_inv_scale)
        level_mix = float(meta[6]) if len(meta) >= 7 else 1.0
        lvl = cls(dim_x, dim_y, n_groups, vocabulary, kappa=float(meta[0]),
                  group_kappa=float(meta[1]), token_kappa=float(meta[2]),
                  target_weight=float(meta[3]), exact_token_table=exact,
                  inv_scale=inv_scale, level_mix=level_mix)
        lvl.C = np.asarray(data[f'{prefix}C'], np.float64).copy()
        lvl.Ux = np.asarray(data[f'{prefix}Ux'], np.float64).copy()
        lvl.Qx = np.asarray(data[f'{prefix}Qx'], np.float64).copy()
        lvl.Uy = np.asarray(data[f'{prefix}Uy'], np.float64).copy()
        lvl.Qy = np.asarray(data[f'{prefix}Qy'], np.float64).copy()
        lvl.Ng = np.asarray(data[f'{prefix}Ng'], np.float64).copy()
        lvl.root_vx = np.asarray(data[f'{prefix}root_vx'], np.float64).copy()
        lvl.root_vy = np.asarray(data[f'{prefix}root_vy'], np.float64).copy()
        if exact and f'{prefix}Nv' in data:
            lvl.Nv = np.asarray(data[f'{prefix}Nv'], np.float64).copy()
        elif f'{prefix}Sv_idx' in data:
            sv_idx = np.asarray(data[f'{prefix}Sv_idx'], np.int32).copy()
            sv_val = np.asarray(data[f'{prefix}Sv_val'], np.float64).copy()
            lvl.sparse_cap = int(sv_idx.shape[1]) if sv_idx.ndim == 2 else lvl.sparse_cap
            sv_dist = np.zeros(len(sv_idx), np.float64)
            for ci in range(len(sv_idx)):
                valid = sv_idx[ci] >= 0
                if np.any(valid):
                    k_ci, v_ci = sv_idx[ci, valid], sv_val[ci, valid]
                    ord_k = np.argsort(k_ci)
                    m_len = len(k_ci)
                    sv_idx[ci].fill(-1)
                    sv_val[ci].fill(0.0)
                    sv_idx[ci, :m_len] = k_ci[ord_k]
                    sv_val[ci, :m_len] = v_ci[ord_k]
                    sv_dist[ci] = float(m_len)
            lvl.Sv_idx = sv_idx
            lvl.Sv_val = sv_val
            lvl.Sv_tot = np.asarray(data[f'{prefix}Sv_tot'], np.float64).copy()
            lvl.Sv_dist = sv_dist
        lvl.loss_sum = np.zeros(lvl.k, np.float64)
        lvl.loss_mass = np.zeros(lvl.k, np.float64)
        return lvl


class UnifiedCursor:
    """Streaming token-by-token cursor with exact parity against bulk evaluation.

    Maintains two strictly distinct memories:
    1. Causal context state (``enc_state``): adaptive local lags + learned EMA summary traces for concept routing.
    2. Associative episodic state (``ep_cues``): EMA-free, distance-invariant, exact per-document table from local
       cue spans to the symbols that followed them, so a remote event is recalled verbatim when its cue recurs.
    """

    def __init__(self, model, ids=()):
        self.model = model
        self.enc_state = model.encoder.initial_state()
        self.state_x = None
        self.prev1 = -1
        self.prev2 = -1
        self.prev3 = -1
        self.hist = []          # most recent symbols of the document: the variable-order local context spans
        self.keys = []          # legacy_ctx mode only (VERSION <= 3 checkpoints)
        self.after = []
        self.ep_tokens = []     # every symbol observed in the current document (cue positions refer to this list)
        self.ep_cues = {}       # (order, hash) -> {follower: [positions of the last cue symbol]}
        self.feature_state = (model.feature_encoder.initial_state()
                              if getattr(model, 'feature_encoder', None) is not None else None)
        self.observe(model.eos, remember=False)
        for tok in ids:
            self.observe(int(tok), remember=True)

    def copy(self):
        other = UnifiedCursor.__new__(UnifiedCursor)
        other.model = self.model
        other.enc_state = ([v.copy() for v in self.enc_state[0]], [v.copy() for v in self.enc_state[1]])
        other.state_x = None if self.state_x is None else self.state_x.copy()
        other.prev1 = self.prev1
        other.prev2 = self.prev2
        other.prev3 = self.prev3
        other.hist = list(self.hist)
        other.keys = [k.copy() for k in self.keys]
        other.after = list(self.after)
        other.ep_tokens = list(self.ep_tokens)
        other.ep_cues = {key: {tok: list(pos) for tok, pos in rec.items()} for key, rec in self.ep_cues.items()}
        from copy import deepcopy
        other.feature_state = deepcopy(self.feature_state)
        return other

    def _episodic_record(self, token):
        """Index the event ``cue (last 1..3 symbols) -> token`` before ``token`` joins the history."""
        if token == self.model.eos or not self.hist:
            return
        for order in EPISODIC_ORDERS:
            if len(self.hist) < order:
                break
            key = (order, _context_hash_single(self.hist, order))
            rec = self.ep_cues.get(key)
            if rec is None:
                rec = {}
                self.ep_cues[key] = rec
            rec.setdefault(token, []).append(len(self.ep_tokens) - 1)

    def observe(self, token, remember=True):
        token = int(token)
        legacy_ep = getattr(self.model, '_episodic_mode', 'associative') == 'legacy_ctx'
        if legacy_ep:
            if remember and self.model.use_cache and self.state_x is not None and self.model._pair_cacheable(self.prev1, token):
                norm = max(float(np.linalg.norm(self.state_x)), 1e-12)
                self.keys.append((self.state_x / norm).astype(np.float32))
                self.after.append(token)
        elif remember and self.model.use_cache:
            self._episodic_record(token)

        self.prev3 = self.prev2
        self.prev2 = self.prev1
        self.prev1 = token
        self.hist.append(token)
        if len(self.hist) > MAX_CONTEXT_ORDER + 1:
            del self.hist[:-(MAX_CONTEXT_ORDER + 1)]
        self.ep_tokens.append(token)
        local_x, self.enc_state = self.model.encoder.step(token, self.enc_state)
        if getattr(self.model, 'feature_encoder', None) is not None:
            row, self.feature_state = self.model.feature_encoder.step(self.feature_state, token)
            self.state_x = np.concatenate([local_x, row])
        else:
            self.state_x = local_x

    def distribution(self):
        if self.state_x is None:
            return self.model.unigram.copy()
        p = self.model.probabilities_from_context(self.state_x[None, :])[0]
        p = self.model._apply_lexical_single(p, self.prev3, self.prev2, self.prev1, history=self.hist)
        if self.model.use_cache:
            if getattr(self.model, '_episodic_mode', 'associative') == 'legacy_ctx':
                if self.keys:
                    p = self.model._apply_cache_single(p, self.state_x, self.keys, self.after)
            elif self.model.cache_mix > 0.0:
                p = self.model._apply_episodic_single(p, self.ep_cues, self.hist)
        return p


class UnifiedConceptLM:
    """Pure-NumPy unified concept language model with autonomous receptive & structural morphogenesis."""

    @staticmethod
    def _clean_limits(limits):
        raw = limits or {}
        return {k: max(0, int(raw.get(k) or 0)) for k in ('max_dim', 'max_layers', 'max_heads', 'max_concepts')}

    def __init__(self, vocabulary, eos=0, embed_dim=16, lags=None, decays=None,
                 start_concepts=4, max_concepts=0, max_levels=0, target_weight=2.0,
                 use_cache=True, seed=0, budget_bytes=0, max_context=512, growth=True, limits=None,
                 lag_offsets=None, receptive_growth=None, context_features=False,
                 feature_tokens=128, feature_ngrams=64, feature_segments=16):
        self.vocabulary = int(vocabulary)
        self.eos = int(eos)
        self.embed_dim = int(embed_dim)
        self.growth = bool(growth)
        if lag_offsets is not None:
            offs = sorted({max(0, int(d)) for d in lag_offsets})
            self.lag_offsets = tuple(offs) if offs else (0,)
        elif lags is not None:
            self.lag_offsets = tuple(range(max(1, int(lags))))
        else:
            # Start strictly minimal when adaptive: 0 past lags (only current symbol w_t at offset 0).
            self.lag_offsets = (0,) if self.growth else (0, 1)
        if 0 not in self.lag_offsets:
            self.lag_offsets = (0,) + self.lag_offsets

        if decays is not None:
            self.decays = tuple(sorted(float(d) for d in decays))
        else:
            # Start from 0 EMA temporal scales when adaptive: temporal scales emerge purely by morphogenesis.
            self.decays = () if self.growth else (0.85,)

        # Autonomous receptive discovery (lags + temporal EMA scales) runs only when the architecture did not pin
        # its receptive fields: explicit lags/decays/lag_offsets stay exactly as requested, while data-driven
        # queues (``for_queue``) start from the minimal encoder and let morphogenesis decide.
        pinned_receptive = lags is not None or decays is not None or lag_offsets is not None
        self.receptive_growth = ((bool(self.growth) and not pinned_receptive) if receptive_growth is None
                                 else bool(receptive_growth))
        self._episodic_mode = 'associative'
        self.start_concepts = max(2, int(start_concepts))
        self.max_concepts = max(0, int(max_concepts))   # 0 = data-driven (bounded only by budget_bytes & 1-SE)
        self.max_levels = max(0, int(max_levels))       # 0 = data-driven (bounded only by budget_bytes & 1-SE)
        self.target_weight = float(target_weight)
        self.use_cache = bool(use_cache)
        self.seed = int(seed)
        self.context_features = bool(context_features)
        self.feature_tokens = max(0, int(feature_tokens))
        self.feature_ngrams = max(0, int(feature_ngrams))
        self.feature_segments = max(1, int(feature_segments))
        self.feature_spec = None
        self.feature_encoder = None
        self.feature_dim = 0

        # Queue / app compatibility attributes
        self.budget_bytes = int(budget_bytes or 0)
        self.max_context = int(max_context)
        self.limits = self._clean_limits(limits)
        self.kinds_allowed = None
        self.split_usage = 0
        self.layer_usage = 0
        self.device = 'cpu'
        self.tokens = 0
        self.read = 0
        self.piece = 0
        self.tail = np.empty(0, np.int64)
        self.trace: list = []
        self.races: list = []
        self.watch = None
        self.decide_on = None
        self.report = None
        self.network_done = False

        self.encoder: ContextEncoder | None = None
        self.unigram = np.full(self.vocabulary, 1.0 / self.vocabulary, np.float64)
        self.unigram_mass = 0.0
        self.groups = np.zeros(self.vocabulary, np.int64)
        self.members_by_group = [np.arange(self.vocabulary, dtype=np.int64)]
        self.group_prior = np.ones(1, np.float64)
        self.levels: list[ConceptLevel] = []
        self.lex_layers: list[LexicalConceptLayer] = []
        self.ctx_orders: list[ContextOrderMemory] = []
        self.lex_mix = 0.0
        self.cache_temp = 8.0
        self.cache_sentinel = 1e6
        self.cache_mix = 0.0
        self.inv_scale = 1.0
        self.tokens_trained = 0
        self._calibrated_tokens = -1
        self._layer_cooldown = 0
        self._receptive_cooldown = 0
        self._pruned_lags: set = set()
        self._pruned_emas: set = set()
        self.growth_history: list[dict] = []
        self.model = None  # populated with SimpleNamespace(net=self, tables={}) once initialized

    @property
    def lags(self):
        return len(self.encoder.lag_offsets) if self.encoder is not None else len(self.lag_offsets)

    def _sync_receptive_attrs(self):
        if self.encoder is not None:
            self.lag_offsets = tuple(self.encoder.lag_offsets)
            self.decays = tuple(self.encoder.decays)

    def __copy__(self):
        other = UnifiedConceptLM.__new__(UnifiedConceptLM)
        other.__dict__.update(self.__dict__)
        other.limits = dict(self.limits)
        other.tail = self.tail.copy()
        other.trace = list(self.trace)
        other.races = list(self.races)
        other.growth_history = list(self.growth_history)
        other._pruned_lags = set(self._pruned_lags)
        other._pruned_emas = set(self._pruned_emas)
        other.unigram = self.unigram.copy()
        other.group_prior = self.group_prior.copy()
        if self.encoder is not None:
            other.encoder = self.encoder.clone()
        if hasattr(self, 'group_log_pu'):
            other.group_log_pu = self.group_log_pu.copy()
        for attr in ('group_pu', '_grp_order', '_grp_cuts', '_grp_nonempty', 'cache_mask'):
            if hasattr(self, attr):
                setattr(other, attr, getattr(self, attr).copy())
        other.levels = [lvl.clone() for lvl in self.levels]
        other.lex_layers = [lx.clone() for lx in self.lex_layers]
        other.ctx_orders = [m.clone() for m in self.ctx_orders]
        if self.model is not None:
            other.model = SimpleNamespace(net=other, tables=dict(getattr(self.model, 'tables', {})))
        return other

    @classmethod
    def for_queue(cls, vocabulary, eos, budget, max_context=512, growth=True, limits=None, start=None, seed=0,
                  context_features=False, feature_tokens=128, feature_ngrams=64, feature_segments=16):
        """Factory matching ``concept_trainer.run_training``: starts from 0 EMA scales & minimal local context."""
        clean = cls._clean_limits(limits)
        start = dict(start or {})
        embed_dim = int(start.get('dim') or 0) or (clean['max_dim'] if 0 < clean['max_dim'] <= 32 else 16)
        embed_dim = max(4, min(embed_dim, 32))
        default_k = 16 if (growth and vocabulary >= 2048) else 4
        start_k = int(start.get('concepts') or 0) or default_k
        max_k = clean['max_concepts']   # 0 = unlimited, data-driven
        max_l = clean['max_layers']     # 0 = unlimited, data-driven
        if not growth:
            start_k = max_k if max_k > 0 else max(start_k, 16)
            max_k = start_k
            max_l = int(start.get('layers') or 0) or (max_l if max_l > 0 else 1)
        return cls(
            vocabulary=vocabulary, eos=eos, embed_dim=embed_dim, lags=None, decays=None,
            start_concepts=start_k, max_concepts=max_k, max_levels=max_l, target_weight=2.0,
            use_cache=True, seed=seed, budget_bytes=budget, max_context=max_context, growth=growth, limits=clean,
            context_features=context_features, feature_tokens=feature_tokens,
            feature_ngrams=feature_ngrams, feature_segments=feature_segments,
        )

    @property
    def config(self):
        return dict(
            architecture='unified-concepts',
            dim=((self.encoder.dim if self.encoder is not None else (self.lags + len(self.decays)) * self.embed_dim)
                 + self.feature_dim),
            embed_dim=self.embed_dim,
            lags=self.lags,
            decays=list(self.decays),
            layers=len(self.levels),
            heads=1,
            concepts=[lvl.k for lvl in self.levels],
            vocabulary=self.vocabulary,
            grouped=True,
            sentinel=self.use_cache,
            context_orders=[m.order for m in self.ctx_orders if m.active],
        )

    @property
    def layers(self):
        return len(self.levels)

    def prepare_warm_start(self, growth=None, limits=None):
        if growth is not None:
            self.growth = bool(growth)
        if limits is not None:
            self.limits = self._clean_limits(limits)
            if self.limits['max_concepts'] > 0:
                self.max_concepts = max(self.limits['max_concepts'], max((l.k for l in self.levels), default=self.start_concepts))
            if self.limits['max_layers'] > 0:
                self.max_levels = max(self.limits['max_layers'], len(self.levels))
        self.tail = np.empty(0, np.int64)
        self.read = 0
        self.trace = []
        self.races = []
        self._calibrated_tokens = -1
        self._layer_cooldown = 0
        for lvl in self.levels:
            lvl.split_cooldown = 0
        self.network_done = False

    def _set_groups(self, groups):
        self.groups = np.asarray(groups, np.int64)
        n_g = int(self.groups.max()) + 1 if len(self.groups) else 1
        order = np.argsort(self.groups, kind='stable')
        counts = np.bincount(self.groups, minlength=n_g)
        self.members_by_group = [np.sort(m) for m in np.split(order, np.cumsum(counts)[:-1])]
        self.group_prior = np.array([self.unigram[m].sum() for m in self.members_by_group], np.float64)
        self.group_prior = np.maximum(self.group_prior, 1e-12)
        self.group_prior /= self.group_prior.sum()
        self.group_log_pu = np.zeros(self.vocabulary, np.float64)
        self.group_pu = np.zeros(self.vocabulary, np.float64)
        for mem in self.members_by_group:
            if len(mem):
                pu = self.unigram[mem] / max(float(self.unigram[mem].sum()), 1e-30)
                self.group_pu[mem] = pu
                self.group_log_pu[mem] = np.log(np.maximum(pu, 1e-30))
        self._grp_order = order
        self._grp_nonempty = np.flatnonzero(counts > 0)
        self._grp_cuts = np.r_[0, np.cumsum(counts[self._grp_nonempty])[:-1]] if len(self._grp_nonempty) else np.zeros(0, np.int64)
        cap_u = 0.012 if self.vocabulary > 4096 else 1.0
        self.cache_mask = (self.unigram <= cap_u)
        if 0 <= self.eos < len(self.cache_mask):
            self.cache_mask[self.eos] = False
        if self.vocabulary >= 256 and self.eos == 0:
            self.cache_mask[:min(3, len(self.cache_mask))] = False

    def _accumulate_unigram(self, ids):
        ids = np.asarray(ids, np.int64)
        if not len(ids):
            return
        alpha_u = min(0.5, 1.0 / math.sqrt(max(self.vocabulary, 1))) if self.vocabulary > 256 else 1.0
        prior_mass = max(float(self.unigram_mass), float(max(self.tokens_trained, 1)))
        old_freq = self.unigram * (prior_mass + self.vocabulary * alpha_u)
        new_counts = np.bincount(ids, minlength=self.vocabulary).astype(np.float64)
        updated_freq = np.maximum(old_freq + new_counts, 1e-12)
        self.unigram = updated_freq / updated_freq.sum()
        self.unigram_mass = prior_mass + float(len(ids))
        self._set_groups(self.groups)

    def _active_lex_order(self):
        offs = set(self.encoder.lag_offsets) if self.encoder is not None else set(self.lag_offsets)
        if 1 in offs and 2 in offs:
            return 3
        if 1 in offs:
            return 2
        return 1

    def _ensure_lex_layers(self):
        if self.vocabulary <= 4096:
            return
        want = self._active_lex_order()
        if self.budget_bytes > 0:
            # The local lexical memory is bounded by the queue budget, not by fixed tiny caps: on a 1 GiB
            # budget this allows ~520k/1M/520k local contexts (about 400 MB with the sparse followers),
            # still far below the budget and without any global n-gram table.
            cap1 = min(524288, max(32768, self.budget_bytes // 2048))
            cap2 = min(1048576, max(98304, self.budget_bytes // 1024))
            cap3 = min(524288, max(49152, self.budget_bytes // 2048))
        else:
            cap1, cap2, cap3 = 32768, 98304, 49152
        specs = [(cap1, 24, 2.0), (cap2, 12, 2.0), (cap3, 8, 4.0)]
        while len(self.lex_layers) < want:
            c_max, tm, kp = specs[len(self.lex_layers)]
            self.lex_layers.append(LexicalConceptLayer(max_contexts=c_max, top_m=tm, kappa=kp))

    def _doc_lex_keys_and_saliences(self, doc):
        doc = np.asarray(doc, np.int64)
        prev1 = doc[:-1]
        T = len(prev1)
        gates = self.encoder.token_gates if (self.encoder is not None and self.encoder.token_gates is not None) else np.ones(self.vocabulary, np.float32)
        k1 = prev1.astype(np.uint64)
        v1 = prev1 != self.eos
        s1 = gates[prev1].astype(np.float64)

        prev2 = np.empty(T, np.int64)
        if T > 0:
            prev2[0] = -1
            if T > 1:
                prev2[1:] = doc[:-2]
        v2 = (np.arange(T) >= 1) & (prev1 != self.eos) & (prev2 != self.eos)
        p2_safe = np.maximum(prev2, 0)
        k2 = ((p2_safe.astype(np.uint64) + np.uint64(1)) << np.uint64(20)) | k1
        s2 = 0.5 * s1 + 0.5 * gates[p2_safe].astype(np.float64)

        prev3 = np.empty(T, np.int64)
        if T > 0:
            prev3[:min(2, T)] = -1
            if T > 2:
                prev3[2:] = doc[:-3]
        v3 = (np.arange(T) >= 2) & v2 & (prev3 != self.eos)
        p3_safe = np.maximum(prev3, 0)
        k3 = ((p3_safe.astype(np.uint64) + np.uint64(1)) << np.uint64(40)) | k2
        s3 = (s1 + gates[p2_safe].astype(np.float64) + gates[p3_safe].astype(np.float64)) / 3.0
        return (k1, v1, s1), (k2, v2, s2), (k3, v3, s3)

    def _update_lexical_docs(self, docs):
        if self.vocabulary <= 4096 or not docs or self.encoder is None:
            return
        self._ensure_lex_layers()
        if not self.lex_layers:
            return
        active_ord = min(len(self.lex_layers), self._active_lex_order())
        gates = self.encoder.token_gates if self.encoder.token_gates is not None else np.ones(self.vocabulary, np.float32)
        k1_all, y1_all, k2_all, y2_all, k3_all, y3_all = [], [], [], [], [], []
        for doc in docs:
            doc = np.asarray(doc, np.int64)
            if len(doc) < 2:
                continue
            y = doc[1:]
            (k1, v1, _), (k2, v2, _), (k3, v3, _) = self._doc_lex_keys_and_saliences(doc)
            if np.any(v1):
                k1_all.append(k1[v1])
                y1_all.append(y[v1])
            if active_ord >= 2 and np.any(v2):
                k2_all.append(k2[v2])
                y2_all.append(y[v2])
            if active_ord >= 3 and np.any(v3):
                k3_all.append(k3[v3])
                y3_all.append(y[v3])
        if k1_all:
            self.lex_layers[0].update(
                np.concatenate(k1_all),
                np.concatenate(y1_all),
                salience_fn=lambda uk: np.clip(gates[np.minimum(uk.astype(np.int64), len(gates) - 1)], 0.08, 1.0),
            )
        if active_ord >= 2 and k2_all:
            def _sal2(uk):
                p1 = np.minimum((uk & np.uint64(0xFFFFF)).astype(np.int64), len(gates) - 1)
                p2 = np.clip(((uk >> np.uint64(20)) & np.uint64(0xFFFFF)).astype(np.int64) - 1, 0, len(gates) - 1)
                return np.clip(0.5 * gates[p1] + 0.5 * gates[p2], 0.08, 1.0)
            self.lex_layers[1].update(np.concatenate(k2_all), np.concatenate(y2_all), salience_fn=_sal2)
        if active_ord >= 3 and k3_all:
            def _sal3(uk):
                p1 = np.minimum((uk & np.uint64(0xFFFFF)).astype(np.int64), len(gates) - 1)
                p2 = np.clip(((uk >> np.uint64(20)) & np.uint64(0xFFFFF)).astype(np.int64) - 1, 0, len(gates) - 1)
                p3 = np.clip((uk >> np.uint64(40)).astype(np.int64) - 1, 0, len(gates) - 1)
                return np.clip((gates[p1] + gates[p2] + gates[p3]) / 3.0, 0.08, 1.0)
            self.lex_layers[2].update(np.concatenate(k3_all), np.concatenate(y3_all), salience_fn=_sal3)

    def _apply_lexical_single(self, base_p, prev3, prev2, prev1, history=None):
        if not self.lex_layers:
            return self._ctx_apply_single(base_p, history if history is not None else [t for t in (prev3, prev2, prev1) if t >= 0])
        if not self.lex_layers or self.lex_mix <= 0.0 or prev1 < 0 or prev1 == self.eos:
            return base_p
        active_ord = min(len(self.lex_layers), self._active_lex_order())
        gates = self.encoder.token_gates if (self.encoder is not None and self.encoder.token_gates is not None) else None
        g1 = float(gates[prev1]) if gates is not None else 1.0
        p_cur = self.lex_layers[0].apply_single(np.uint64(prev1), g1, base_p)
        if active_ord >= 2 and prev2 >= 0 and prev2 != self.eos:
            g_p2 = float(gates[prev2]) if gates is not None else 1.0
            g2 = 0.5 * g1 + 0.5 * g_p2
            k2 = ((np.uint64(prev2) + np.uint64(1)) << np.uint64(20)) | np.uint64(prev1)
            p_cur = self.lex_layers[1].apply_single(k2, g2, p_cur)
            if active_ord >= 3 and prev3 >= 0 and prev3 != self.eos:
                g_p3 = float(gates[prev3]) if gates is not None else 1.0
                g3 = (g1 + g_p2 + g_p3) / 3.0
                k3 = ((np.uint64(prev3) + np.uint64(1)) << np.uint64(40)) | k2
                p_cur = self.lex_layers[2].apply_single(k3, g3, p_cur)
        return p_cur if self.lex_mix >= 1.0 else ((1.0 - self.lex_mix) * base_p + self.lex_mix * p_cur)

    def _apply_lexical_targets(self, doc, base_p, eta_override=None, kp1=None, kp2=None, kp3=None):
        if not self.lex_layers:
            return self._ctx_apply_targets(doc, base_p)
        eta = self.lex_mix if eta_override is None else float(eta_override)
        if not self.lex_layers or eta <= 0.0 or not len(base_p):
            return base_p
        active_ord = min(len(self.lex_layers), self._active_lex_order())
        y = np.asarray(doc[1:], np.int64)
        (k1, v1, s1), (k2, v2, s2), (k3, v3, s3) = self._doc_lex_keys_and_saliences(doc)
        p_cur = self.lex_layers[0].apply_targets(k1, v1, y, s1, base_p, kappa=kp1)
        if active_ord >= 2:
            p_cur = self.lex_layers[1].apply_targets(k2, v2, y, s2, p_cur, kappa=kp2)
        if active_ord >= 3:
            p_cur = self.lex_layers[2].apply_targets(k3, v3, y, s3, p_cur, kappa=kp3)
        return p_cur if eta >= 1.0 else ((1.0 - eta) * base_p + eta * p_cur)

    def _prepare_lex_val(self, val_docs):
        if not val_docs or self.encoder is None:
            return []
        ctx = []
        for doc in val_docs[:24]:
            doc = np.asarray(doc, np.int64)
            if len(doc) < 2:
                continue
            x = self._encode_rows(doc[:-1])
            (k1, v1, s1), (k2, v2, s2), (k3, v3, s3) = self._doc_lex_keys_and_saliences(doc)
            ctx.append((doc[1:], x, k1, v1, s1, k2, v2, s2, k3, v3, s3))
        return ctx

    def _calibrate_lex(self, val_docs, prepared_ctx=None):
        if not self.lex_layers or (not val_docs and not prepared_ctx) or self.encoder is None or not self.levels:
            return
        active_ord = min(len(self.lex_layers), self._active_lex_order())
        if not any(len(lx.keys) > 0 for lx in self.lex_layers[:active_ord]):
            self.lex_mix = 0.0
            return
        ctx = prepared_ctx if prepared_ctx is not None else self._prepare_lex_val(val_docs)
        if not ctx:
            return
        prepared = [(y, self.target_probs_context(x, y), k1, v1, s1, k2, v2, s2, k3, v3, s3)
                    for y, x, k1, v1, s1, k2, v2, s2, k3, v3, s3 in ctx]

        base_nll = float(-np.log(np.maximum(np.concatenate([it[1] for it in prepared]), 1e-300)).mean())
        kp_grid = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)

        best_kp1, best_nll1 = self.lex_layers[0].kappa, float('inf')
        for kp1 in kp_grid:
            ps = [self.lex_layers[0].apply_targets(k1, v1, y, s1, bp, kappa=kp1)
                  for y, bp, k1, v1, s1, *_ in prepared]
            nll = float(-np.log(np.maximum(np.concatenate(ps), 1e-300)).mean())
            if nll < best_nll1:
                best_nll1, best_kp1 = nll, float(kp1)
        self.lex_layers[0].kappa = best_kp1

        cur_list = [self.lex_layers[0].apply_targets(k1, v1, y, s1, bp, kappa=best_kp1)
                    for y, bp, k1, v1, s1, *_ in prepared]
        if active_ord >= 2 and len(self.lex_layers[1].keys) > 0:
            best_kp2, best_nll2 = self.lex_layers[1].kappa, float('inf')
            for kp2 in kp_grid:
                ps = [self.lex_layers[1].apply_targets(k2, v2, y, s2, p1, kappa=kp2)
                      for p1, (y, _, _, _, _, k2, v2, s2, *_) in zip(cur_list, prepared)]
                nll = float(-np.log(np.maximum(np.concatenate(ps), 1e-300)).mean())
                if nll < best_nll2:
                    best_nll2, best_kp2 = nll, float(kp2)
            self.lex_layers[1].kappa = best_kp2
            cur_list = [self.lex_layers[1].apply_targets(k2, v2, y, s2, p1, kappa=best_kp2)
                        for p1, (y, _, _, _, _, k2, v2, s2, *_) in zip(cur_list, prepared)]
        if active_ord >= 3 and len(self.lex_layers[2].keys) > 0:
            best_kp3, best_nll3 = self.lex_layers[2].kappa, float('inf')
            for kp3 in kp_grid:
                ps = [self.lex_layers[2].apply_targets(k3, v3, y, s3, p2, kappa=kp3)
                      for p2, (y, _, _, _, _, _, _, _, k3, v3, s3) in zip(cur_list, prepared)]
                nll = float(-np.log(np.maximum(np.concatenate(ps), 1e-300)).mean())
                if nll < best_nll3:
                    best_nll3, best_kp3 = nll, float(kp3)
            self.lex_layers[2].kappa = best_kp3
            cur_list = [self.lex_layers[2].apply_targets(k3, v3, y, s3, p2, kappa=best_kp3)
                        for p2, (y, _, _, _, _, _, _, _, k3, v3, s3) in zip(cur_list, prepared)]

        p_lex_cat = np.concatenate(cur_list)
        bp_cat = np.concatenate([it[1] for it in prepared])
        best_eta, best_mix_nll = 0.0, base_nll
        for eta in (0.0, 0.2, 0.4, 0.6, 0.75, 0.85):
            cand = bp_cat if eta <= 0.0 else (p_lex_cat if eta >= 1.0 else ((1.0 - eta) * bp_cat + eta * p_lex_cat))
            nll = float(-np.log(np.maximum(cand, 1e-300)).mean())
            if nll < best_mix_nll - 1e-6:
                best_mix_nll, best_eta = nll, float(eta)
        self.lex_mix = best_eta

    # ---- variable-order local context memory (orders discovered from 0) ------------------------------------
    def _ctx_enabled(self):
        return not self.lex_layers and self.encoder is not None

    def _ctx_active(self):
        return [m for m in self.ctx_orders if m.active]

    def _ctx_candidate(self):
        return self.ctx_orders[-1] if self.ctx_orders and not self.ctx_orders[-1].active else None

    def _ctx_budget(self):
        return int(CONTEXT_BUDGET_SHARE * self.budget_bytes) if self.budget_bytes > 0 else 0

    def _ctx_nbytes(self):
        return int(sum(m.nbytes() for m in self.ctx_orders))

    def _ctx_ensure_candidate(self, backfill_docs=None):
        """Open the next longer context span as a candidate that learns in the shadow until it proves useful."""
        if not self._ctx_enabled() or self._ctx_candidate() is not None:
            return None
        if len(self.ctx_orders) >= MAX_CONTEXT_ORDER:
            return None
        if not self.growth:
            return None
        cap = self._ctx_budget()
        if cap and self._ctx_nbytes() >= 0.95 * cap and self.ctx_orders:
            return None
        cand = ContextOrderMemory(len(self.ctx_orders) + 1, self.vocabulary, active=False)
        cand.born_tokens = int(self.tokens_trained)
        self.ctx_orders.append(cand)
        if backfill_docs:
            self._ctx_observe_docs(backfill_docs, only=[cand])
        return cand

    def _ctx_observe_docs(self, docs, only=None):
        if not self._ctx_enabled() or not docs or not self.ctx_orders:
            return
        targets = list(self.ctx_orders) if only is None else list(only)
        n_max = max(m.order for m in targets)
        keys_by = {m.order: [] for m in targets}
        ys_by = {m.order: [] for m in targets}
        for doc in docs:
            doc = np.asarray(doc, np.int64)
            if len(doc) < 2:
                continue
            y = doc[1:]
            hashes = _context_hashes(doc, n_max)
            for m in targets:
                k, v = hashes[m.order - 1]
                if np.any(v):
                    keys_by[m.order].append(k[v])
                    ys_by[m.order].append(y[v])
        for m in targets:
            if keys_by[m.order]:
                m.observe(np.concatenate(keys_by[m.order]), np.concatenate(ys_by[m.order]))

    def _ctx_apply_targets(self, doc, base_p, include_candidate=False, hashes=None):
        orders = [m for m in self.ctx_orders if m.active or (include_candidate and m is self._ctx_candidate())]
        if not orders or not len(base_p):
            return base_p
        y = np.asarray(doc[1:], np.int64)
        if hashes is None:
            hashes = _context_hashes(doc, max(m.order for m in orders))
        p = base_p
        for m in orders:
            k, v = hashes[m.order - 1]
            p = m.apply_targets(k, v, y, p)
        return p

    def _ctx_apply_single(self, base_p, history):
        p = base_p
        for m in self.ctx_orders:
            if not m.active:
                break
            p = m.apply_single(_context_hash_single(history, m.order), p)
        return p

    def _ctx_test_candidate(self, val_docs, backfill_docs=None, prepared=None):
        """Paired held-out test: the candidate span is kept when it beats the current spans by more than 1 SE."""
        cand = self._ctx_candidate()
        if cand is None or not val_docs or not cand.n_contexts():
            return None
        cand.tests += 1
        lp_old, lp_new = [], []
        items = prepared if prepared is not None else self._ctx_prepare_val(val_docs)
        for doc, base_p, hashes in items:
            if len(hashes) < cand.order:
                hashes = _context_hashes(doc, cand.order)
            p_old = self._ctx_apply_targets(doc, base_p, include_candidate=False, hashes=hashes)
            k, v = hashes[cand.order - 1]
            p_new = cand.apply_targets(k, v, np.asarray(doc[1:], np.int64), p_old)
            lp_old.append(np.log(np.maximum(p_old, 1e-300)))
            lp_new.append(np.log(np.maximum(p_new, 1e-300)))
        if not lp_old:
            return None
        lo, ln = np.concatenate(lp_old), np.concatenate(lp_new)
        if not _paired_better(ln, lo):
            return None
        gain = float((ln - lo).mean())
        cand.active = True
        self.growth_history.append(dict(
            event='grow_contesto', order=int(cand.order), gain=round(gain, 5), tokens=int(self.tokens_trained),
            lag_offsets=list(self.lag_offsets), decays=list(self.decays),
            levels=[l.k for l in self.levels], val_nll=float(-ln.mean()),
        ))
        self._ctx_ensure_candidate(backfill_docs=backfill_docs)
        return f'contesto locale {cand.order} simboli (+{gain:.3f} nat)'

    def _ctx_prepare_val(self, val_docs):
        items = []
        n_max = max((m.order for m in self.ctx_orders), default=0)
        for doc in val_docs[:24]:
            doc = np.asarray(doc, np.int64)
            if len(doc) < 2:
                continue
            x = self._encode_rows(doc[:-1])
            items.append((doc, self.target_probs_context(x, doc[1:]), _context_hashes(doc, max(n_max, 1))))
        return items

    def _ctx_commit(self):
        """Exact end-of-step merge of every span and pruning of the least supported contexts within the budget."""
        for m in self.ctx_orders:
            m.commit()
        cap = self._ctx_budget()
        if not cap:
            return
        total = self._ctx_nbytes()
        for m in reversed(self.ctx_orders):
            if total <= cap:
                break
            before = m.nbytes()
            m.prune_to(max(0, before - (total - cap)))
            total += m.nbytes() - before
        if self.ctx_orders and not self.ctx_orders[-1].active and not self.ctx_orders[-1].n_contexts():
            self.ctx_orders.pop()

    def _ctx_start(self, docs=None):
        """Adaptive models start with no local span and a candidate of length 1; fixed models get spans 1..3."""
        if not self._ctx_enabled() or self.ctx_orders:
            return
        if self.growth:
            self._ctx_ensure_candidate(backfill_docs=docs)
        else:
            self.ctx_orders = [ContextOrderMemory(n, self.vocabulary, active=True) for n in (1, 2, 3)]
            if docs:
                self._ctx_observe_docs(docs)

    def _ctx_grow_batch(self, fit_docs, val_docs):
        if not self._ctx_enabled():
            return
        if not self.ctx_orders:
            self._ctx_start(fit_docs)
        else:
            self._ctx_observe_docs(fit_docs)
        while val_docs and self._ctx_test_candidate(val_docs, backfill_docs=fit_docs) is not None:
            pass
        self._ctx_commit()

    def _pair_cacheable(self, prev_token, next_token):
        nt = int(next_token)
        mask = getattr(self, 'cache_mask', None)
        ok_next = bool(mask[nt]) if mask is not None else (nt != self.eos)
        if not ok_next:
            return False
        if self.vocabulary > 4096:
            pt = int(prev_token)
            if pt < 0 or pt == self.eos:
                return False
            gates = self.encoder.token_gates if self.encoder is not None else None
            if gates is not None and float(gates[pt]) < 0.20:
                return False
        return True

    def _doc_cache_valid_src(self, doc):
        """Validity of the source positions of the legacy (VERSION <= 3) state-cosine episodic cache."""
        doc = np.asarray(doc, np.int64)
        nxt = doc[1:]
        mask = getattr(self, 'cache_mask', None)
        v_src = mask[nxt].copy() if mask is not None else (nxt != self.eos)
        if self.vocabulary > 4096:
            prv = doc[:-1]
            v_src &= (prv != self.eos)
            gates = self.encoder.token_gates if self.encoder is not None else None
            if gates is not None:
                v_src &= (gates[prv] >= 0.20)
        return v_src

    def _encode_rows(self, ids):
        x = self.encoder.encode_document(ids, normalize=True)
        if getattr(self, 'feature_encoder', None) is not None:
            x = np.hstack([x, self.feature_encoder.features_document(ids)])
        return x

    def _encode_pairs(self, docs, check=None):
        xs, y_toks = [], []
        for i, doc in enumerate(docs):
            if check is not None and (i & 63) == 0:
                check()
            if len(doc) < 2:
                continue
            x_doc = self._encode_rows(doc[:-1])
            xs.append(x_doc)
            y_toks.append(doc[1:])
        if not xs:
            return np.zeros((0, self.encoder.dim + self.feature_dim), np.float32), np.zeros(0, np.int64)
        return np.concatenate(xs, axis=0), np.concatenate(y_toks, axis=0)

    def _fit_token_space(self, train_ids):
        emb, unigram, groups = build_token_space(train_ids, self.vocabulary, self.embed_dim, eos=self.eos)
        self.unigram = unigram
        self.unigram_mass = float(len(train_ids))
        self._set_groups(groups)
        gates = _token_salience_gates(unigram, eos=self.eos)
        # Pinned receptive fields keep the historical hard salience cliff (checkpoint-compatible with VERSION <= 3);
        # only the autonomous encoder uses the smooth persistence-weighted modulation of every discovered scale.
        self.encoder = ContextEncoder(emb, decays=self.decays, token_gates=gates, lag_offsets=self.lag_offsets,
                                      legacy_ema_gate=not self.receptive_growth)
        if self.context_features:
            self._build_feature_encoder(self._make_feature_spec(train_ids))

    def _make_feature_spec(self, train_ids):
        if not self.context_features:
            return None
        if self.feature_tokens <= 0:
            tokens = []
        else:
            ranked = np.argsort(-self.unigram)
            tokens = [int(t) for t in ranked if int(t) != self.eos][:self.feature_tokens]
        ngrams = []
        if self.feature_ngrams > 0 and len(train_ids) > 1:
            sample = np.asarray(train_ids[:min(len(train_ids), 2_000_000)], np.int64)
            pairs = (sample[:-1].astype(np.uint64) << np.uint64(32)) | sample[1:].astype(np.uint64)
            values, counts = np.unique(pairs, return_counts=True)
            for value in values[np.argsort(-counts)[:self.feature_ngrams]]:
                ngrams.append([int(value >> np.uint64(32)), int(value & np.uint64(0xFFFFFFFF))])
        return dict(tokens=tokens, ngrams=ngrams, segments=int(self.feature_segments),
                    window=int(self.max_context))

    def _build_feature_encoder(self, spec=None):
        if not self.context_features:
            self.feature_encoder, self.feature_dim = None, 0
            return
        from .tabular_text import WindowFeatureEncoder
        spec = spec or self.feature_spec or dict(tokens=[], ngrams=[], segments=self.feature_segments,
                                                 window=self.max_context)
        self.feature_spec = spec
        self.feature_encoder = WindowFeatureEncoder(
            self.vocabulary, groups=self.groups, token_vocab=spec.get('tokens'),
            ngram_vocab=spec.get('ngrams'), segments=spec.get('segments', self.feature_segments),
            window=spec.get('window', self.max_context), eos=self.eos,
        )
        self.feature_dim = int(self.feature_encoder.width)

    def _calibrate_kappas(self, x_val, y_val, level_idx=None, fast=False):
        """Jointly calibrate hierarchical smoothing strengths and within-group projection scale on held-out pairs."""
        if not len(x_val) or not self.levels:
            return
        y_val = np.asarray(y_val, np.int64)
        y_grp = self.groups[y_val]
        cur_x = x_val
        p_tok = self.unigram[y_val].copy()
        p_grp = self.group_prior[y_grp].copy()
        targets_idx = set(range(len(self.levels))) if level_idx is None else {int(level_idx)}
        u_emb = self.encoder.unit_embeddings

        for idx, lvl in enumerate(self.levels):
            t = lvl.route_context(cur_x)
            if idx in targets_idx:
                if lvl.exact_token_table:
                    best_k, best_nll = lvl.token_kappa, float('inf')
                    for k_cand in TOKEN_KAPPA_GRID:
                        lvl.token_kappa = float(k_cand)
                        cand_p, _ = lvl.target_probs(t, y_val, y_grp, p_tok, p_grp, u_emb, self.members_by_group, self.unigram)
                        nll = float(-np.log(np.maximum(cand_p, 1e-300)).mean())
                        if nll < best_nll:
                            best_nll, best_k = nll, float(k_cand)
                    lvl.token_kappa = best_k
                else:
                    dist_g = (lvl.Ng > 1e-6).sum(axis=1)
                    c_g = lvl.Ng.sum(axis=1)
                    ng_y = lvl.Ng[:, y_grp].T
                    _, _, _, gy, _ = lvl.parameters()
                    y_hat = t @ gy
                    unique_g = np.unique(y_grp)
                    scales = (lvl.inv_scale,) if fast else INV_SCALE_GRID
                    p_in_by_scale = {sc: np.empty(len(y_val), np.float64) for sc in scales}
                    for gid in unique_g:
                        rows = np.flatnonzero(y_grp == gid)
                        mem = self.members_by_group[int(gid)]
                        pu = self.unigram[mem]
                        pu = pu / max(float(pu.sum()), 1e-30)
                        log_pu = np.log(np.maximum(pu, 1e-30))[None, :]
                        pos = np.searchsorted(mem, y_val[rows])
                        dots = y_hat[rows] @ u_emb[mem].T if any(sc != 0.0 for sc in scales) else None
                        for sc in scales:
                            if sc != 0.0:
                                probs = _softmax(dots * sc + log_pu, axis=1)
                                p_in_by_scale[sc][rows] = probs[np.arange(len(rows)), pos]
                            else:
                                p_in_by_scale[sc][rows] = pu[pos]

                    has_sv = len(lvl.Sv_tot) == lvl.k and float(lvl.Sv_tot.sum()) > 0.0
                    n_hit = lvl._sparse_lookup_targets(y_val) if has_sv else None
                    rem_sv = np.maximum(lvl.Sv_tot - lvl._sv_kept_sum(), 0.0) if has_sv else None
                    gk_grid = (lvl.group_kappa,) if fast else GROUP_KAPPA_GRID
                    mix_candidates = (1.0,) if idx == 0 else ((lvl.level_mix,) if fast else LEVEL_MIX_GRID)

                    best_cfg = (lvl.group_kappa, lvl.inv_scale, lvl.level_mix if idx > 0 else 1.0)
                    best_nll = float('inf')
                    if not fast:
                        w_v0 = lvl.token_kappa * np.maximum(lvl.Sv_dist, 1.0) if has_sv else None
                        denom_v0 = (lvl.Sv_tot + w_v0) if has_sv else None
                        own0 = (t * (n_hit / denom_v0[None, :])).sum(axis=1) if has_sv else None
                        carry0 = (t @ ((rem_sv + w_v0) / denom_v0)) if has_sv else None
                        for gk in gk_grid:
                            w_g = gk * np.maximum(dist_g, 1.0)
                            denom_g = c_g + w_g
                            pg_cand = (t * (ng_y / denom_g[None, :])).sum(axis=1) + (t @ (w_g / denom_g)) * p_grp
                            for sc, p_in in p_in_by_scale.items():
                                p_cont = pg_cand * p_in
                                for eta in mix_candidates:
                                    base_p = p_cont if eta >= 1.0 else (p_tok if eta <= 0.0 else ((1.0 - eta) * p_tok + eta * p_cont))
                                    cand_p = (own0 + carry0 * base_p) if has_sv else base_p
                                    nll = float(-np.log(np.maximum(cand_p, 1e-300)).mean())
                                    if nll < best_nll:
                                        best_nll = nll
                                        best_cfg = (float(gk), float(sc), float(eta))
                        lvl.group_kappa, lvl.inv_scale, lvl.level_mix = best_cfg
                        if idx == 0:
                            self.inv_scale = lvl.inv_scale

                    if has_sv:
                        w_g = lvl.group_kappa * np.maximum(dist_g, 1.0)
                        denom_g = c_g + w_g
                        pg_sel = (t * (ng_y / denom_g[None, :])).sum(axis=1) + (t @ (w_g / denom_g)) * p_grp
                        p_cont = pg_sel * p_in_by_scale[lvl.inv_scale]
                        eta = lvl.level_mix
                        base_p = p_cont if eta >= 1.0 else (p_tok if eta <= 0.0 else ((1.0 - eta) * p_tok + eta * p_cont))
                        best_tk = lvl.token_kappa
                        for tk in KAPPA_GRID:
                            w_v = float(tk) * np.maximum(lvl.Sv_dist, 1.0)
                            denom_v = lvl.Sv_tot + w_v
                            cand_p = (t * (n_hit / denom_v[None, :])).sum(axis=1) + (t @ ((rem_sv + w_v) / denom_v)) * base_p
                            nll = float(-np.log(np.maximum(cand_p, 1e-300)).mean())
                            if nll < best_nll:
                                best_nll, best_tk = nll, float(tk)
                        lvl.token_kappa = best_tk

            p_tok, p_grp = lvl.target_probs(t, y_val, y_grp, p_tok, p_grp, u_emb, self.members_by_group, self.unigram)
            cur_x, _ = lvl.residual(cur_x, t=t)

    def _episodic_doc_affinities(self, doc, x_norm=None):
        """Legacy (VERSION <= 3) normalized ``state_x`` cosine affinities on ``doc``.

        Kept only so old checkpoints reproduce their original episodic cache; VERSION >= 4 uses the exact,
        EMA-free cue table of ``_episodic_doc_cues`` instead.
        """
        doc = np.asarray(doc, np.int64)
        prv = doc[:-1]
        nxt = doc[1:]
        T = len(nxt)
        v_src = self._doc_cache_valid_src(doc)
        earlier = np.tril(np.ones((T, T), dtype=bool), -1) & np.asarray(v_src, dtype=bool)[None, :]
        same = nxt[None, :] == nxt[:, None]
        if x_norm is None:
            x = self.encoder.encode_document(prv, normalize=True)
            x_norm = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        return x_norm @ x_norm.T, earlier, same

    @staticmethod
    def _episodic_mix_weight(mix, order):
        """Weight of a cue of ``order`` symbols: longer (more specific) cues speak louder, capped at ``mix``."""
        return float(mix) * min(1.0, max(1, int(order)) / 2.0)

    @staticmethod
    def _episodic_lookup(cues, history):
        """Most specific cue stored in ``cues`` that matches the tail of ``history``: (order, follower positions)."""
        for order in sorted(EPISODIC_ORDERS, reverse=True):
            if len(history) >= order:
                rec = cues.get((order, _context_hash_single(history, order)))
                if rec:
                    return order, rec
        return 0, None

    @staticmethod
    def _episodic_lookup_at(cues, doc, end):
        """Bulk twin of ``_episodic_lookup`` for the document prefix ``doc[:end+1]``."""
        for order in sorted(EPISODIC_ORDERS, reverse=True):
            key = _context_hash_at(doc, end, order)
            if key is None:
                continue
            rec = cues.get((order, key))
            if rec:
                return order, rec
        return 0, None

    def _episodic_doc_cues(self, doc):
        """Causal, exact per-document cue table: for every prediction position, the followers of the cue that
        ended there in an earlier, non-overlapping occurrence of the same 1..3-symbol span.

        Built left to right, so a position only ever sees strictly earlier events: the result is distance-invariant
        (the same cue retrieves the same event 10 or 10,000 tokens later), EMA-free, and identical to what
        ``UnifiedCursor`` accumulates token by token.
        """
        doc = np.asarray(doc, np.int64)
        nxt = doc[1:]
        cues = {}
        found = []
        for t in range(len(nxt)):
            order, live = self._episodic_lookup_at(cues, doc, t)
            # Snapshot the counts at query time: the live follower map keeps growing later in the document.
            found.append((order, None if live is None else {tok: len(pos) for tok, pos in live.items()}))
            token = int(nxt[t])
            if token == self.eos:
                continue
            for order in EPISODIC_ORDERS:
                key = _context_hash_at(doc, t, order)
                if key is None:
                    break
                rec = cues.get((order, key))
                if rec is None:
                    rec = {}
                    cues[(order, key)] = rec
                rec.setdefault(token, []).append(t)
        return found

    def _apply_episodic_single(self, base_p, cues, history, mix=None):
        """Streaming mix of the exact cue recall with the concept readout (EMA-free episodic retrieval)."""
        mix = self.cache_mix if mix is None else float(mix)
        order, rec = self._episodic_lookup(cues, history)
        if not rec or mix <= 0.0:
            return base_p
        total = sum(len(pos) for pos in rec.values())
        if total <= 0:
            return base_p
        w = self._episodic_mix_weight(mix, order)
        out = (1.0 - w) * np.asarray(base_p, np.float64)
        for tok, positions in rec.items():
            if 0 <= int(tok) < len(out):
                out[int(tok)] += w * len(positions) / total
        return out

    def _episodic_target_probs(self, doc, base_p, found=None, mix=None):
        """Bulk twin of ``_apply_episodic_single``: mixes the cue recall into the probability of the *observed*
        next symbols (the 1-D arrays returned by ``target_probs_context``)."""
        mix = self.cache_mix if mix is None else float(mix)
        if not self.use_cache or mix <= 0.0 or len(base_p) < 1:
            return base_p
        if found is None:
            found = self._episodic_doc_cues(doc)
        y = np.asarray(doc[1:], np.int64)
        out = np.asarray(base_p, np.float64).copy()
        for t, (order, rec) in enumerate(found):
            if not rec or t >= len(out):
                continue
            total = int(sum(rec.values()))
            if total <= 0:
                continue
            w = self._episodic_mix_weight(mix, order)
            hits = int(rec.get(int(y[t]), 0))
            out[t] = (1.0 - w) * out[t] + w * hits / total
        return out

    def _prepare_cache_val(self, val_docs):
        if not self.use_cache or not val_docs or self.encoder is None:
            return []
        is_legacy = getattr(self, '_episodic_mode', 'associative') == 'legacy_ctx'
        ctx = []
        for doc in val_docs[:16]:
            doc = np.asarray(doc, np.int64)
            if len(doc) < 3:
                continue
            x = self._encode_rows(doc[:-1])
            nxt = doc[1:]
            if is_legacy:
                norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
                aff, earlier, same = self._episodic_doc_affinities(doc, x_norm=x / norms)
                ctx.append((doc, x, nxt, aff, earlier, same))
            else:
                ctx.append((doc, x, nxt, self._episodic_doc_cues(doc), None, None))
        return ctx

    def _calibrate_cache(self, val_docs, prepared_ctx=None):
        if not self.use_cache or (not val_docs and not prepared_ctx) or self.encoder is None or not self.levels:
            return
        if prepared_ctx is not None and prepared_ctx:
            first_x = prepared_ctx[0][1]
            if first_x.shape[1] != self.encoder.dim + self.feature_dim:
                prepared_ctx = None
        ctx = prepared_ctx if prepared_ctx is not None else self._prepare_cache_val(val_docs)
        if not ctx:
            return
        is_legacy = getattr(self, '_episodic_mode', 'associative') == 'legacy_ctx'
        eval_docs = []
        for doc, x, nxt, aux, earlier, same in ctx:
            bp = self._apply_lexical_targets(doc, self.target_probs_context(x, nxt))
            eval_docs.append((doc, bp, aux, earlier, same))
        best_nll = float(-np.log(np.maximum(np.concatenate([bp for _, bp, _, _, _ in eval_docs]), 1e-300)).mean())
        if not is_legacy:
            # One scalar responsibility for the exact cue memory, chosen only when it lowers held-out NLL.
            best_mix = 0.0
            for mix in EPISODIC_MIX_GRID:
                losses = [np.log(np.maximum(self._episodic_target_probs(doc, bp, found=found, mix=mix), 1e-300))
                          for doc, bp, found, _, _ in eval_docs]
                nll = float(-np.concatenate(losses).mean())
                if nll < best_nll - 1e-5:
                    best_nll, best_mix = nll, float(mix)
            self.cache_mix = best_mix
            return

        best_pair = (self.cache_temp, 1e6)
        for temp in (4.0, 8.0, 12.0, 16.0):
            scaled_list = [np.where(earlier, aff * temp, -np.inf) for _, _, aff, earlier, _ in eval_docs]
            max_list = [sc.max(axis=1) for sc in scaled_list]
            for sent in (3.0, 5.0, 7.0, 10.0, 14.0):
                losses = []
                for (_, bp, _, earlier, same), sc, mx in zip(eval_docs, scaled_list, max_list):
                    top = np.maximum(mx, sent)
                    e = np.where(earlier, np.exp(sc - top[:, None]), 0.0)
                    e0 = np.exp(sent - top)
                    tot = e.sum(axis=1) + e0
                    p = (e0 / tot) * bp + (e * same).sum(axis=1) / tot
                    losses.append(-np.log(np.maximum(p, 1e-300)))
                nll = float(np.concatenate(losses).mean())
                if nll < best_nll - 1e-5:
                    best_nll, best_pair = nll, (temp, sent)
        self.cache_temp, self.cache_sentinel = best_pair

    def _within_budget(self):
        return self.budget_bytes <= 0 or self.nbytes() < self.budget_bytes

    def _build_watch_evaluator(self, fallback_docs):
        """Precompute validation segments matching ``logp(piece, np.arange(1, len(piece)))`` on ``self.watch``,
        auto-re-encoding context ``x`` whenever receptive morphogenesis updates lags or temporal EMA scales."""
        segments = []
        if self.watch:
            cap_win = max(int(self.max_context or 512), 512)
            total_toks = 0
            for piece in self.watch:
                piece = np.asarray(piece, np.int64)
                if len(piece) < 2:
                    continue
                bounds = np.unique(np.r_[0, np.flatnonzero(piece == self.eos) + 1, len(piece)])
                for a, b in zip(bounds[:-1], bounds[1:]):
                    a_i, b_i = int(a), int(b)
                    if b_i <= a_i:
                        continue
                    if b_i - a_i <= max(1024, cap_win):
                        segments.append((np.r_[self.eos, piece[a_i:b_i]], a_i == 0))
                        total_toks += (b_i - a_i) - (1 if a_i == 0 else 0)
                    else:
                        for off in range(a_i, b_i, cap_win):
                            end_off = min(off + cap_win, b_i)
                            drop0 = (off == 0)
                            segments.append((np.r_[self.eos, piece[off:end_off]], drop0))
                            total_toks += (end_off - off) - (1 if drop0 else 0)
                            if total_toks >= 8192:
                                break
                if total_toks >= 16384:
                    break
        else:
            for doc in _cap_validation_docs(fallback_docs, max_tokens=4096):
                doc = np.asarray(doc, np.int64)
                if len(doc) >= 2:
                    segments.append((doc, False))
        if not segments:
            return None
        if self.encoder is None:
            uninit_nll = float(math.log(max(self.vocabulary, 1)))
            return lambda: uninit_nll

        is_legacy = getattr(self, '_episodic_mode', 'associative') == 'legacy_ctx'
        ep_static = []
        for doc, drop_first in segments:
            if len(doc) < 2:
                continue
            nxt = doc[1:]
            if is_legacy:
                aux = earlier = same = None
            else:
                aux, earlier, same = self._episodic_doc_cues(doc), None, None
            ep_static.append((doc, nxt, aux, earlier, same, drop_first))
        if not ep_static:
            return None

        enc_state_cache = [None, []]

        def _ensure_encoded():
            sig = (self.encoder.lag_offsets, self.encoder.decays, self.encoder.dim, self.feature_dim)
            if enc_state_cache[0] == sig:
                return enc_state_cache[1]
            rows = []
            for doc, nxt, aux, earlier, same, drop_first in ep_static:
                x = self._encode_rows(doc[:-1])
                if is_legacy and len(nxt) >= 2:
                    norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
                    aff_l, earlier_l, same_l = self._episodic_doc_affinities(doc, x_norm=x / norms)
                    rows.append((doc, x, nxt, aff_l, earlier_l, same_l, drop_first))
                else:
                    rows.append((doc, x, nxt, aux, earlier, same, drop_first))
            enc_state_cache[0] = sig
            enc_state_cache[1] = rows
            return rows

        def evaluate():
            if self.encoder is None or not self.levels:
                return float(math.log(max(self.vocabulary, 1)))
            rows = _ensure_encoded()
            losses = []
            for doc, x, nxt, aux, earlier, same, drop_first in rows:
                p = self._apply_lexical_targets(doc, self.target_probs_context(x, nxt))
                if self.use_cache and aux is not None:
                    if is_legacy:
                        scores = np.where(earlier, aux * self.cache_temp, -np.inf)
                        top = np.maximum(scores.max(axis=1), self.cache_sentinel)
                        e = np.where(earlier, np.exp(scores - top[:, None]), 0.0)
                        e0 = np.exp(self.cache_sentinel - top)
                        tot = e.sum(axis=1) + e0
                        p = (e0 / tot) * p + (e * same).sum(axis=1) / tot
                    else:
                        p = self._episodic_target_probs(doc, p, found=aux)
                p_used = p[1:] if drop_first else p
                if len(p_used):
                    losses.append(-np.log(np.maximum(p_used, 1e-300)))
            return float(np.concatenate(losses).mean()) if losses else None

        return evaluate

    def _propose_ema_candidates(self, tr_docs):
        """Propose data-driven persistence candidates lambda in (0, 1) without hardcoded decay presets."""
        lengths = [max(len(d) - 1, 1) for d in tr_docs if len(d) >= 3]
        if not lengths:
            return []
        p75_len = float(np.percentile(lengths, 75))
        if p75_len < 3.0:
            return []
        h_min = 1.8
        h_max = min(200.0, max(6.0, 1.25 * p75_len))
        if h_max <= h_min + 0.5:
            return [round(1.0 - 1.0 / h_max, 5)]

        if not self.encoder.decays:
            # Estimate empirical correlation e-folding horizon directly from training documents.
            u_emb = self.encoder.unit_embeddings
            deltas = [d for d in (1, 2, 4, 8, 16, 32, 64) if d < p75_len]
            corrs = []
            sample_docs = [np.asarray(d[:-1], np.int64) for d in tr_docs[:32] if len(d) >= 6]
            if sample_docs and deltas:
                all_u = np.concatenate([u_emb[d[d != self.eos]] for d in sample_docs if np.any(d != self.eos)], axis=0)
                mu_u = all_u.mean(axis=0) if len(all_u) else np.zeros(self.embed_dim, np.float64)
                var_u = max(float(((all_u - mu_u) ** 2).sum(axis=1).mean()), 1e-6) if len(all_u) else 1.0
                for dlt in deltas:
                    num, cnt = 0.0, 0
                    for d in sample_docs:
                        if len(d) <= dlt + 1:
                            continue
                        a = u_emb[d[dlt:]] - mu_u
                        b = u_emb[d[:-dlt]] - mu_u
                        num += float((a * b).sum())
                        cnt += len(a)
                    r_d = max(0.0, (num / max(cnt, 1)) / var_u)
                    corrs.append((dlt, r_d))
            h_est = 6.0
            if corrs:
                weighted = sum(dlt * max(r_d, 0.0) for dlt, r_d in corrs)
                norm_r = sum(max(r_d, 0.0) for _, r_d in corrs)
                if norm_r > 1e-4:
                    h_est = float(np.clip(1.5 * (weighted / norm_r), h_min + 0.4, h_max * 0.85))
                else:
                    h_est = float(np.clip(math.sqrt(h_min * h_max), h_min + 0.4, h_max * 0.85))
            h_short = max(h_min, math.sqrt(h_min * h_est))
            h_long = min(h_max, math.sqrt(h_est * h_max))
            cands_h = [h_short, h_est, h_long]
        else:
            log_min, log_max = math.log(h_min), math.log(h_max)
            existing_h = sorted(math.log(1.0 / max(1.0 - float(d), 1e-4)) for d in self.encoder.decays)
            gaps = []
            if existing_h[0] - log_min >= 0.65:
                gaps.append((existing_h[0] - log_min, 0.5 * (log_min + existing_h[0])))
            for a_h, b_h in zip(existing_h[:-1], existing_h[1:]):
                if b_h - a_h >= 0.75:
                    gaps.append((b_h - a_h, 0.5 * (a_h + b_h)))
            if log_max - existing_h[-1] >= 0.65:
                gaps.append((log_max - existing_h[-1], 0.5 * (existing_h[-1] + log_max)))
            gaps.sort(key=lambda item: -item[0])
            cands_h = [math.exp(mid) for _, mid in gaps[:3]]

        out = []
        for h in cands_h:
            lam = round(float(np.clip(1.0 - 1.0 / max(h, 1.25), 0.15, 0.995)), 5)
            if all(abs(lam - float(d)) > 0.03 for d in self.encoder.decays) and all(abs(lam - o) > 0.03 for o in out):
                out.append(lam)
        return out

    def _joint_responsibilities_all_levels(self, x_tr, y_tr_emb, y_tr_grp, y_tr):
        t_list = []
        cur = x_tr
        for idx_l, lvl in enumerate(self.levels):
            t_l = lvl.route_joint(cur, y_tr_emb, y_tr_grp, self.group_prior, y_tok=y_tr, unigram=self.unigram)
            t_list.append(t_l)
            if idx_l < len(self.levels) - 1:
                cur, _ = lvl.residual(cur, t=t_l)
        return t_list

    def _run_receptive_morphogenesis(self, tr_docs, val_docs, x_tr, y_tr, y_tr_emb, y_tr_grp, x_va, y_va,
                                     first_piece=True, max_ops=3, check=None):
        """Autonomously grow local lag offsets, spawn/adapt temporal EMA persistence scales, and prune redundant
        context channels whenever held-out validation NLL improves (or stays invariant under pruning)."""
        if not self.receptive_growth or not self.levels or not tr_docs or not val_docs or not len(x_va):
            return False, [], x_tr, x_va
        if not self._within_budget():
            return False, [], x_tr, x_va
        if not first_piece and getattr(self, '_receptive_cooldown', 0) > 0:
            self._receptive_cooldown -= 1
            return False, [], x_tr, x_va

        # Receptive fields (local lags + temporal EMA scales) are the encoder's own axis, independent of the
        # structural races chosen in the queue: the dedicated option controls them. This keeps the temporal
        # morphogenesis alive for legacy queues whose ``concept_growth_kinds`` only lists «concetti»/«strato».
        allow_lag = allow_ema = bool(self.receptive_growth)
        max_dim_cfg = self.limits.get('max_dim', 0)
        max_channels = (max(1, max_dim_cfg // self.embed_dim) if max_dim_cfg > self.embed_dim else 8)

        changed_any = False
        notes = []
        base_lp = np.log(np.maximum(self.target_probs_context(x_va, y_va), 1e-300))

        # 1. Orthogonal growth passes: discover local lag width and temporal EMA persistence scales independently
        # so short-range syntax lags never starve long-horizon temporal summary discovery.
        lengths = [max(len(d) - 1, 1) for d in tr_docs if len(d) >= 2]
        med_len = int(np.median(lengths)) if lengths else 1
        max_lag_cap = min(5, max(1, med_len - 1))
        lag_budget = max(1, int(max_ops)) if allow_lag else 0
        ema_budget = max(1, int(max_ops)) if allow_ema else 0

        # Once the model already reads several past symbols, temporal scales are the most valuable next
        # axis: try them before re-proposing lags that were pruned as redundant.
        families = [('lag', lag_budget), ('ema', ema_budget)]
        if len(self.encoder.decays) >= 1 or len(self.encoder.lag_offsets) >= 3:
            families = [('ema', ema_budget), ('lag', lag_budget)]
        for family, fam_budget in families:
            for _ in range(fam_budget):
                if check is not None:
                    check()
                if not self._within_budget() or self.encoder.n_channels >= max_channels:
                    break
                candidates = []
                if family == 'lag':
                    existing_offs = set(self.encoder.lag_offsets)
                    missing = [d for d in range(1, max_lag_cap + 1)
                               if d not in existing_offs and d not in self._pruned_lags]
                    if missing:
                        candidates.append(('lag', int(missing[0])))
                else:
                    if len(self.encoder.decays) < max(1, max_channels - len(self.encoder.lag_offsets)):
                        for lam in self._propose_ema_candidates(tr_docs):
                            if all(abs(float(lam) - p) > 0.03 for p in self._pruned_emas):
                                candidates.append(('ema', float(lam)))
                if not candidates:
                    break

                t_joints = self._joint_responsibilities_all_levels(x_tr, y_tr_emb, y_tr_grp, y_tr)
                ref_nll = float(-base_lp.mean())
                best_trial = None
                coevolve_left = 3 if family == 'ema' else 2

                for kind, param in candidates:
                    if check is not None:
                        check()
                    if kind == 'lag':
                        raw_tr = self.encoder.raw_lag_pairs(tr_docs, param)
                        raw_va = self.encoder.raw_lag_pairs(val_docs, param)
                    else:
                        raw_tr = self.encoder.raw_ema_pairs(tr_docs, param)
                        raw_va = self.encoder.raw_ema_pairs(val_docs, param)
                    if len(raw_tr) != len(x_tr) or len(raw_va) != len(x_va):
                        continue
                    mean_c = raw_tr.mean(axis=0).astype(np.float32)
                    std_c = np.maximum(raw_tr.std(axis=0), 1e-2).astype(np.float32)
                    col_tr = (raw_tr - mean_c) / std_c
                    col_va = (raw_va - mean_c) / std_c

                    enc_bak = self.encoder.clone()
                    lvl_bak = [l.clone() for l in self.levels]
                    if kind == 'lag':
                        ch_pos = self.encoder.insert_lag_channel(param, mean_c, std_c)
                    else:
                        ch_pos = self.encoder.insert_ema_channel(param, mean_c, std_c)
                    off = ch_pos * self.embed_dim
                    x_tr_cand = np.hstack([x_tr[:, :off], col_tr, x_tr[:, off:]])
                    x_va_cand = np.hstack([x_va[:, :off], col_va, x_va[:, off:]])

                    cur_col = col_tr
                    for idx_l, lvl in enumerate(self.levels):
                        cur_col = lvl.insert_channel(ch_pos, cur_col, t_joints[idx_l])
                    if first_piece:
                        cur_x_em = x_tr_cand
                        for idx_l, lvl in enumerate(self.levels):
                            lvl.em_update(
                                cur_x_em, y_tr_emb, y_tr_grp, y_tr, self.group_prior,
                                step=1.0, iters=4 if idx_l == len(self.levels) - 1 else 2, unigram=self.unigram,
                            )
                            if idx_l < len(self.levels) - 1:
                                cur_x_em = lvl.residual_only(cur_x_em)
                    else:
                        # A later piece of a mature model: refit the new channel on every level with a small
                        # natural-EM step (not only for single-level models), so the trial can judge it fairly.
                        cur_x_em = x_tr_cand
                        for idx_l, lvl in enumerate(self.levels):
                            lvl.em_update(
                                cur_x_em, y_tr_emb, y_tr_grp, y_tr, self.group_prior,
                                step=0.35, iters=1, unigram=self.unigram,
                            )
                            if idx_l < len(self.levels) - 1:
                                cur_x_em = lvl.residual_only(cur_x_em)
                    self._calibrate_kappas(x_va_cand, y_va, fast=True)
                    cand_lp = np.log(np.maximum(self.target_probs_context(x_va_cand, y_va), 1e-300))
                    if not (_paired_better(cand_lp, base_lp) and float((cand_lp - base_lp).mean()) > 1e-3) and coevolve_left > 0:
                        # A new channel can be informative even when the current concepts cannot exploit it yet:
                        # let a few structural rounds co-evolve splits/depth with it before judging the trial
                        # (bounded, so receptive discovery stays cheap on large queues).
                        coevolve_left -= 1
                        hist_len, race_len = len(self.growth_history), len(self.races)
                        self._run_morphogenesis(
                            x_tr_cand, y_tr, y_tr_emb, y_tr_grp, x_va_cand, y_va, np.random.default_rng(0),
                            growth_rounds=4 if kind == 'ema' else 2, split_batch=0, em_iters=1, em_step=1.0,
                            first_piece=first_piece,
                        )
                        self._calibrate_kappas(x_va_cand, y_va, fast=True)
                        cand_lp = np.log(np.maximum(self.target_probs_context(x_va_cand, y_va), 1e-300))
                        self.growth_history = self.growth_history[:hist_len]
                        self.races = self.races[:race_len]
                    accepted = False
                    if _paired_better(cand_lp, base_lp) and float((cand_lp - base_lp).mean()) > 1e-3:
                        shift = max(1, len(col_va) // 2)
                        x_va_perm = np.hstack([x_va[:, :off], np.roll(col_va, shift, axis=0), x_va[:, off:]])
                        perm_lp = np.log(np.maximum(self.target_probs_context(x_va_perm, y_va), 1e-300))
                        diff_p = cand_lp - perm_lp
                        se_p = float(diff_p.std(ddof=1) / math.sqrt(max(len(diff_p), 2))) if len(diff_p) >= 8 else 0.0
                        if float(diff_p.mean()) > max(1.5 * se_p, 1e-3):
                            cand_nll = float(-cand_lp.mean())
                            if best_trial is None or cand_nll < best_trial[0]:
                                best_trial = (
                                    cand_nll, kind, param, self.encoder.clone(),
                                    [l.clone() for l in self.levels], x_tr_cand, x_va_cand, cand_lp, ref_nll,
                                )
                                accepted = True
                    if not accepted:
                        # Keep the reason in the growth diary: the model is not silently stuck, the candidate
                        # simply does not pay for itself on held-out text (1 SE / permutation control).
                        gain = float((cand_lp - base_lp).mean())
                        reason = ('guadagno non significativo (1 SE)' if not _paired_better(cand_lp, base_lp)
                                  else 'guadagno < 0.001 nat' if gain <= 1e-3 else 'controllo di permutazione')
                        self.growth_history.append(dict(
                            event='reject_channel', kind=kind, param=float(param), reason=reason,
                            lag_offsets=list(self.encoder.lag_offsets), decays=list(self.encoder.decays),
                            levels=[l.k for l in self.levels], val_nll=float(-cand_lp.mean()),
                        ))
                        self.races.append(dict(
                            tokens=int(self.tokens_trained),
                            choice='tempo' if kind == 'ema' else 'contesto',
                            detail=f'{kind} {param}: rifiutato ({reason})', retained=False,
                            reference_nll=ref_nll, held_out=float(-cand_lp.mean()),
                            layer=1, dim=self.encoder.dim, layers=len(self.levels), heads=1,
                            concepts=[l.k for l in self.levels],
                            lag_offsets=list(self.encoder.lag_offsets), decays=list(self.encoder.decays),
                        ))
                    self.encoder = enc_bak
                    self.levels = lvl_bak

                if best_trial is None:
                    break
                won_nll, kind, param, won_enc, won_lvls, x_tr, x_va, base_lp, ref_nll = best_trial
                self.encoder = won_enc
                self.levels = won_lvls
                self._sync_receptive_attrs()
                self._calibrate_kappas(x_va, y_va, fast=False)
                base_lp = np.log(np.maximum(self.target_probs_context(x_va, y_va), 1e-300))
                won_nll = float(-base_lp.mean())
                changed_any = True
                if kind == 'lag':
                    note = f'+contesto locale t-{int(param)}'
                    ev_choice = 'contesto'
                else:
                    half_life = 1.0 / max(1.0 - float(param), 1e-4)
                    note = f'+scala EMA λ={float(param):.3f} (~{half_life:.1f} tok)'
                    ev_choice = 'tempo'
                notes.append(note)
                self.growth_history.append(dict(
                    event=f'grow_{kind}', round=len(self.growth_history), param=param,
                    lag_offsets=list(self.lag_offsets), decays=list(self.decays),
                    levels=[l.k for l in self.levels], val_nll=won_nll,
                ))
                self.races.append(dict(
                    tokens=int(self.tokens_trained), choice=ev_choice, detail=note,
                    reference_nll=ref_nll, layer=1, dim=self.encoder.dim,
                    layers=len(self.levels), heads=1, concepts=[l.k for l in self.levels],
                    lag_offsets=list(self.lag_offsets), decays=list(self.decays), held_out=won_nll,
                ))

        # 2. Persistence refinement: adapt existing EMA decays toward longer or shorter persistence if > 1 SE better.
        if allow_ema and len(self.encoder.decays) > 0:
            t_joints = self._joint_responsibilities_all_levels(x_tr, y_tr_emb, y_tr_grp, y_tr)
            decs = list(self.encoder.decays)
            for m_idx, cur_lam in enumerate(list(decs)):
                if check is not None:
                    check()
                cur_h = math.log(1.0 / max(1.0 - float(cur_lam), 1e-4))
                lo_h = math.log(1.5) if m_idx == 0 else (math.log(1.0 / max(1.0 - float(self.encoder.decays[m_idx - 1]), 1e-4)) + 0.30)
                hi_h = math.log(240.0) if m_idx == len(self.encoder.decays) - 1 else (math.log(1.0 / max(1.0 - float(self.encoder.decays[m_idx + 1]), 1e-4)) - 0.30)
                best_shift = None
                ref_nll = float(-base_lp.mean())
                for delta_h in (-0.40, 0.40):
                    cand_h = cur_h + delta_h
                    if not (lo_h <= cand_h <= hi_h):
                        continue
                    cand_lam = round(float(np.clip(1.0 - math.exp(-cand_h), 0.15, 0.995)), 5)
                    if abs(cand_lam - cur_lam) < 0.015:
                        continue
                    raw_tr = self.encoder.raw_ema_pairs(tr_docs, cand_lam)
                    raw_va = self.encoder.raw_ema_pairs(val_docs, cand_lam)
                    if len(raw_tr) != len(x_tr) or len(raw_va) != len(x_va):
                        continue
                    mean_c = raw_tr.mean(axis=0).astype(np.float32)
                    std_c = np.maximum(raw_tr.std(axis=0), 1e-2).astype(np.float32)
                    col_tr = (raw_tr - mean_c) / std_c
                    col_va = (raw_va - mean_c) / std_c

                    enc_bak = self.encoder.clone()
                    lvl_bak = [l.clone() for l in self.levels]
                    ch_pos = self.encoder.replace_ema_channel(m_idx, cand_lam, mean_c, std_c)
                    a, b = ch_pos * self.embed_dim, (ch_pos + 1) * self.embed_dim
                    x_tr_cand = x_tr.copy()
                    x_tr_cand[:, a:b] = col_tr
                    x_va_cand = x_va.copy()
                    x_va_cand[:, a:b] = col_va
                    cur_col = col_tr
                    for idx_l, lvl in enumerate(self.levels):
                        cur_col = lvl.replace_channel(ch_pos, cur_col, t_joints[idx_l])
                    self._calibrate_kappas(x_va_cand, y_va, fast=True)
                    cand_lp = np.log(np.maximum(self.target_probs_context(x_va_cand, y_va), 1e-300))
                    if _paired_better(cand_lp, base_lp):
                        cand_nll = float(-cand_lp.mean())
                        if best_shift is None or cand_nll < best_shift[0]:
                            best_shift = (
                                cand_nll, cand_lam, self.encoder.clone(),
                                [l.clone() for l in self.levels], x_tr_cand, x_va_cand, cand_lp, ref_nll,
                            )
                    self.encoder = enc_bak
                    self.levels = lvl_bak

                if best_shift is not None:
                    won_nll, new_lam, won_enc, won_lvls, x_tr, x_va, base_lp, ref_nll = best_shift
                    self.encoder = won_enc
                    self.levels = won_lvls
                    self._sync_receptive_attrs()
                    self._calibrate_kappas(x_va, y_va, fast=False)
                    base_lp = np.log(np.maximum(self.target_probs_context(x_va, y_va), 1e-300))
                    won_nll = float(-base_lp.mean())
                    changed_any = True
                    note = f'persistenza EMA λ={cur_lam:.3f}→{new_lam:.3f}'
                    notes.append(note)
                    self.growth_history.append(dict(
                        event='adapt_ema', round=len(self.growth_history), old_lam=cur_lam, new_lam=new_lam,
                        lag_offsets=list(self.lag_offsets), decays=list(self.decays),
                        levels=[l.k for l in self.levels], val_nll=won_nll,
                    ))
                    self.races.append(dict(
                        tokens=int(self.tokens_trained), choice='tempo', detail=note,
                        reference_nll=ref_nll, layer=1, dim=self.encoder.dim,
                        layers=len(self.levels), heads=1, concepts=[l.k for l in self.levels],
                        lag_offsets=list(self.lag_offsets), decays=list(self.decays), held_out=won_nll,
                    ))

        # 3. Redundancy pruning: exact marginalization of highly correlated or uninformative channels.
        n_ch = self.encoder.n_channels
        if n_ch > 1 and len(x_va) >= 32:
            d_e = self.embed_dim
            snr_total = np.zeros(n_ch, np.float64)
            for lvl in self.levels:
                snr_total += lvl.channel_discriminative_scores(n_ch, d_e)
            # Pairwise mean absolute channel correlation across embedding dimensions
            ch_views = x_va[:, :self.encoder.dim].reshape(len(x_va), n_ch, d_e).astype(np.float64)
            ch_cent = ch_views - ch_views.mean(axis=0, keepdims=True)
            ch_norm = np.maximum(np.linalg.norm(ch_cent, axis=0), 1e-9)
            ch_unit = ch_cent / ch_norm[None, :, :]
            corr_mat = np.abs(np.einsum('ncd,nkd->ck', ch_unit, ch_unit)) / max(d_e, 1)
            np.fill_diagonal(corr_mat, 0.0)

            prune_candidates = []
            max_snr = max(float(snr_total.max()), 1e-9)
            for ch in range(1, n_ch):   # ch == 0 is anchor lag 0 (never dropped)
                is_lag = ch < len(self.encoder.lag_offsets)
                if is_lag and not allow_lag:
                    continue
                if (not is_lag) and not allow_ema:
                    continue
                max_c = float(corr_mat[ch].max())
                partner = int(np.argmax(corr_mat[ch]))
                if (max_c >= 0.92 and snr_total[ch] <= snr_total[partner]) or (snr_total[ch] < 0.08 * max_snr):
                    prune_candidates.append((float(snr_total[ch]) - 2.0 * max_c, ch))
            prune_candidates.sort(key=lambda item: item[0])

            for _, ch_drop in prune_candidates[:1]:
                is_lag = ch_drop < len(self.encoder.lag_offsets)
                dropped_param = (('lag', int(self.encoder.lag_offsets[ch_drop])) if is_lag else
                                 ('ema', round(float(self.encoder.decays[ch_drop - len(self.encoder.lag_offsets)]), 5)))
                dropped_desc = (f"contesto t-{self.encoder.lag_offsets[ch_drop]}"
                                if is_lag else f"scala EMA λ={self.encoder.decays[ch_drop - len(self.encoder.lag_offsets)]:.3f}")
                ref_nll = float(-base_lp.mean())
                enc_bak = self.encoder.clone()
                lvl_bak = [l.clone() for l in self.levels]
                self.encoder.drop_channel(ch_drop)
                for lvl in self.levels:
                    lvl.drop_channel(ch_drop, d_e)
                a, b = ch_drop * d_e, (ch_drop + 1) * d_e
                x_tr_pruned = np.hstack([x_tr[:, :a], x_tr[:, b:]])
                x_va_pruned = np.hstack([x_va[:, :a], x_va[:, b:]])
                self._calibrate_kappas(x_va_pruned, y_va, fast=True)
                pruned_lp = np.log(np.maximum(self.target_probs_context(x_va_pruned, y_va), 1e-300))
                diff = pruned_lp - base_lp
                se = float(diff.std(ddof=1) / math.sqrt(max(len(diff), 2))) if len(diff) >= 8 else 0.0
                if float(diff.mean()) >= -0.15 * se:
                    x_tr, x_va = x_tr_pruned, x_va_pruned
                    self._sync_receptive_attrs()
                    if dropped_param[0] == 'lag':
                        self._pruned_lags.add(dropped_param[1])
                    else:
                        self._pruned_emas.add(dropped_param[1])
                    self._calibrate_kappas(x_va, y_va, fast=False)
                    base_lp = np.log(np.maximum(self.target_probs_context(x_va, y_va), 1e-300))
                    won_nll = float(-base_lp.mean())
                    changed_any = True
                    note = f'potata ridondanza ({dropped_desc})'
                    notes.append(note)
                    self.growth_history.append(dict(
                        event='prune_channel', round=len(self.growth_history), dropped=dropped_desc,
                        lag_offsets=list(self.lag_offsets), decays=list(self.decays),
                        levels=[l.k for l in self.levels], val_nll=won_nll,
                    ))
                    self.races.append(dict(
                        tokens=int(self.tokens_trained), choice='contesto' if is_lag else 'tempo', detail=note,
                        reference_nll=ref_nll, layer=1, dim=self.encoder.dim,
                        layers=len(self.levels), heads=1, concepts=[l.k for l in self.levels],
                        lag_offsets=list(self.lag_offsets), decays=list(self.decays), held_out=won_nll,
                    ))
                else:
                    self.encoder = enc_bak
                    self.levels = lvl_bak

        if not changed_any and not first_piece:
            self._receptive_cooldown = 1
        return changed_any, notes, x_tr, x_va

    def _run_morphogenesis(self, x_tr, y_tr, y_tr_emb, y_tr_grp, x_va, y_va, rng,
                           growth_rounds=16, split_batch=0, em_iters=3, em_step=1.0, check=None,
                           first_piece=True, watch_fn=None, started=None, piece_len=0, progress_span=None,
                           sub_step=None, sub_total=None):
        """Data-driven multi-level morphogenesis: grows concepts across levels via selective local target-variance
        splits and adds residual depth automatically whenever paired held-out NLL improves by > 1 SE."""
        if not len(x_va) or not self.levels or growth_rounds <= 0:
            return False, []
        allowed = self.kinds_allowed
        allow_split = allowed is None or 'concetti' in allowed
        allow_layer = allowed is None or 'strato' in allowed
        max_k = self.limits['max_concepts'] if self.limits.get('max_concepts') else self.max_concepts
        max_l = self.limits['max_layers'] if self.limits.get('max_layers') else self.max_levels
        eff_max_l = max_l if max_l > 0 else 4

        if getattr(self, '_layer_cooldown', 0) > 0:
            self._layer_cooldown -= 1
        for lvl in self.levels:
            if getattr(lvl, 'split_cooldown', 0) > 0:
                lvl.split_cooldown -= 1

        base_lp = np.log(np.maximum(self.target_probs_context(x_va, y_va), 1e-300))
        if not self.growth_history:
            self.growth_history.append(dict(
                event='init', levels=[l.k for l in self.levels], val_nll=float(-base_lp.mean()),
            ))

        live_watch = watch_fn() if watch_fn is not None else float(-base_lp.mean())
        best_watch_nll = live_watch
        last_emit = [time.monotonic()]
        grew_any = False
        notes = []

        def emit_progress(sub_frac, note=None, grew_flag=False):
            if self.report is None or started is None or progress_span is None:
                return
            now = time.monotonic()
            if not (grew_flag or now - last_emit[0] >= 2.0):
                return
            last_emit[0] = now
            elapsed = max(now - started, 1e-6)
            p_len = max(int(piece_len), 1)
            d0, d1 = progress_span
            cur_done = int(round(d0 + min(0.95, max(0.05, sub_frac)) * max(0, d1 - d0)))
            self.report(
                'network', 0, elapsed,
                learned=int(self.read + cur_done),
                piece=p_len,
                done=cur_done,
                again=0,
                sub_step=sub_step,
                sub_total=sub_total,
                held_milli=int(1000 * best_watch_nll) if best_watch_nll is not None else 0,
                live_nll=round(live_watch, 4) if live_watch is not None else None,
                speed=int(max(cur_done, 1) / elapsed),
                network=self.footprint(),
                grew=bool(grew_flag),
                morph_note=note,
            )

        for rnd in range(growth_rounds):
            if check is not None:
                check()
            if not self._within_budget():
                break
            grew = False
            ref_nll = float(-base_lp.mean())

            level_candidates = []
            if allow_split:
                va_inputs = [x_va]
                for lvl in self.levels[:-1]:
                    va_inputs.append(lvl.residual_only(va_inputs[-1]))
                ref_piece_mass = max(int(piece_len), len(x_tr), 1)
                for idx_l, lvl in enumerate(self.levels):
                    if max_k != 0 and lvl.k >= max_k:
                        continue
                    if not first_piece and getattr(lvl, 'split_cooldown', 0) > 0:
                        continue
                    # Once deeper residual levels hold multi-step corpus mass, preserve ancestor coordinate frames intact.
                    if not first_piece and idx_l < len(self.levels) - 1:
                        if float(self.levels[idx_l + 1].C.sum()) > 1.5 * ref_piece_mass:
                            continue
                    t_va = lvl.route_context(va_inputs[idx_l])
                    lvl.loss_sum.fill(0.0)
                    lvl.loss_mass.fill(0.0)
                    lvl.record_losses(t_va, -base_lp)
                    mean_k = lvl.loss_sum / np.maximum(lvl.loss_mass, 1e-9)
                    excess = np.where(
                        (lvl.loss_mass >= 3.0) & (mean_k > 0.15),
                        lvl.loss_mass * np.maximum(mean_k - 0.80 * ref_nll, 0.05),
                        0.0,
                    )
                    ranked = [int(i) for i in np.argsort(-excess) if excess[i] > 0]
                    if ranked:
                        adaptive_n = max(2, min(16, max(lvl.k // 2, 4))) if split_batch <= 0 else int(split_batch)
                        top_score = float(excess[ranked[:adaptive_n]].sum())
                        level_candidates.append((top_score, idx_l, ranked))
                level_candidates.sort(key=lambda item: -item[0])

            max_cand_levels = 2 if first_piece else 1
            if allow_split and level_candidates:
                for cand_pos, (_, cur_idx, ranked) in enumerate(level_candidates[:max_cand_levels]):
                    if check is not None:
                        check()
                    lvl = self.levels[cur_idx]
                    x_tr_lvl = self._inputs_at_level(x_tr, cur_idx)
                    adaptive = max(2, min(16, max(lvl.k // 2, 4))) if split_batch <= 0 else int(split_batch)
                    n_split = adaptive if max_k == 0 else min(adaptive, max(1, max_k - lvl.k))
                    batches_to_try = []
                    if len(ranked) > 1 and n_split > 1:
                        batches_to_try.append(ranked[:n_split])
                        if first_piece and n_split > 2:
                            batches_to_try.append(ranked[:max(2, n_split // 2)])
                    batches_to_try.append([ranked[0]])

                    for b_i, batch_try in enumerate(batches_to_try):
                        if not batch_try:
                            continue
                        if check is not None:
                            check()
                        emit_progress((rnd + (cand_pos + (b_i + 0.5) / max(len(batches_to_try), 1)) / 2.0) / max(growth_rounds, 1))
                        backups = [l.clone() for l in self.levels[cur_idx:]]
                        n_done = lvl.split_indices(batch_try, x_tr_lvl, y_tr_emb, y_tr_grp, y_tr, self.group_prior, unigram=self.unigram)
                        if n_done <= 0:
                            self.levels[cur_idx:] = backups
                            lvl = self.levels[cur_idx]
                            continue
                        if first_piece:
                            lvl.em_update(x_tr_lvl, y_tr_emb, y_tr_grp, y_tr, self.group_prior, step=1.0, iters=max(1, em_iters), unigram=self.unigram)
                        merged = lvl.merge_redundant()
                        if cur_idx < len(self.levels) - 1:
                            if first_piece:
                                cur_res = lvl.residual_only(x_tr_lvl)
                                for d_idx in range(cur_idx + 1, len(self.levels)):
                                    self.levels[d_idx].em_update(cur_res, y_tr_emb, y_tr_grp, y_tr, self.group_prior, step=min(em_step, 0.35), iters=1, unigram=self.unigram)
                                    if d_idx < len(self.levels) - 1:
                                        cur_res = self.levels[d_idx].residual_only(cur_res)
                            self._calibrate_kappas(x_va, y_va, fast=True)
                        else:
                            self._calibrate_kappas(x_va, y_va, level_idx=cur_idx, fast=True)
                        new_lp = np.log(np.maximum(self.target_probs_context(x_va, y_va), 1e-300))
                        if (_paired_better(new_lp, base_lp)
                                and float((new_lp - base_lp).mean()) >= MIN_STRUCTURAL_GAIN):
                            self._calibrate_kappas(x_va, y_va, level_idx=None if cur_idx < len(self.levels) - 1 else cur_idx, fast=False)
                            new_lp = np.log(np.maximum(self.target_probs_context(x_va, y_va), 1e-300))
                            won_nll = float(-new_lp.mean())
                            base_lp = new_lp
                            grew = True
                            grew_any = True
                            lvl.split_cooldown = 0
                            note = f'+{int(n_done)} concetti nello strato {cur_idx + 1}'
                            notes.append(note)
                            self.growth_history.append(dict(
                                event='selective_split', round=len(self.growth_history), level=cur_idx,
                                split_count=int(n_done), merged=int(merged),
                                levels=[l.k for l in self.levels], val_nll=won_nll,
                            ))
                            self.races.append(dict(
                                tokens=int(self.tokens_trained), choice='concetti',
                                split_count=int(n_done), merged=int(merged),
                                reference_nll=ref_nll, layer=cur_idx + 1,
                                dim=self.encoder.dim, layers=len(self.levels), heads=1,
                                concepts=[l.k for l in self.levels], held_out=won_nll,
                            ))
                            if watch_fn is not None:
                                new_w = watch_fn()
                                if new_w is not None:
                                    live_watch = new_w
                                    best_watch_nll = min(best_watch_nll, new_w) if best_watch_nll is not None else new_w
                            emit_progress((rnd + 0.85) / max(growth_rounds, 1), note=note, grew_flag=True)
                            break
                        else:
                            self.levels[cur_idx:] = backups
                            lvl = self.levels[cur_idx]
                    if grew:
                        break
                    if not first_piece:
                        self.levels[cur_idx].split_cooldown = 2

            can_add_layer = (
                allow_layer
                and len(self.levels) < eff_max_l
                and self._within_budget()
                and (first_piece or getattr(self, '_layer_cooldown', 0) <= 0)
                and (len(self.levels) == 1 or self.levels[-1].level_mix > 0.05)
            )
            try_layer = can_add_layer and (not grew or (self.levels[-1].k >= 8 and len(self.levels) < 3))
            if try_layer:
                layer_ref_nll = float(-base_lp.mean())
                x_tr_next = self._inputs_at_level(x_tr, len(self.levels))
                if len(x_tr_next) > 65536 and not first_piece:
                    st_l = max(1, len(x_tr_next) // 65536)
                    x_tr_l, y_emb_l, y_grp_l, y_tr_l = x_tr_next[::st_l], y_tr_emb[::st_l], y_tr_grp[::st_l], y_tr[::st_l]
                else:
                    x_tr_l, y_emb_l, y_grp_l, y_tr_l = x_tr_next, y_tr_emb, y_tr_grp, y_tr
                residual_tw = min(self.target_weight * 0.35, 0.75)
                k_base = max(6, min(16, self.levels[-1].k))
                k_candidates = []
                cand_pool = (k_base, max(6, k_base // 2)) if not first_piece else (k_base, min(16, k_base + 2), max(6, k_base // 2))
                for kc in cand_pool:
                    kc_eff = kc if max_k == 0 else min(kc, max_k)
                    if kc_eff >= 2 and kc_eff not in k_candidates:
                        k_candidates.append(kc_eff)
                added_layer = False
                for k_i, k_next in enumerate(k_candidates):
                    if check is not None:
                        check()
                    emit_progress((rnd + 0.7 + 0.25 * (k_i + 0.5) / max(len(k_candidates), 1)) / max(growth_rounds, 1))
                    next_lvl = ConceptLevel(
                        self.encoder.dim + self.feature_dim, self.embed_dim, len(self.members_by_group), self.vocabulary,
                        target_weight=residual_tw, level_mix=0.35,
                    )
                    next_lvl.initialize(x_tr_l, y_emb_l, y_grp_l, y_tr_l, k_next, rng)
                    next_lvl.em_update(x_tr_l, y_emb_l, y_grp_l, y_tr_l, self.group_prior, step=1.0, iters=max(2, em_iters), unigram=self.unigram)
                    next_lvl.merge_redundant(cos_threshold=0.98, js_threshold=0.01)
                    self.levels.append(next_lvl)
                    self._calibrate_kappas(x_va, y_va, level_idx=len(self.levels) - 1)
                    new_lp = np.log(np.maximum(self.target_probs_context(x_va, y_va), 1e-300))
                    cand_nll = float(-new_lp.mean())
                    if (_paired_better(new_lp, base_lp)
                            and float((new_lp - base_lp).mean()) >= MIN_STRUCTURAL_GAIN):
                        base_lp = new_lp
                        grew = True
                        grew_any = True
                        added_layer = True
                        self._layer_cooldown = 0
                        note = f'nuovo strato {len(self.levels)} ({self.levels[-1].k} concetti)'
                        notes.append(note)
                        self.growth_history.append(dict(
                            event='add_level', round=len(self.growth_history),
                            levels=[l.k for l in self.levels], val_nll=cand_nll,
                        ))
                        self.races.append(dict(
                            tokens=int(self.tokens_trained), choice='strato',
                            reference_nll=layer_ref_nll, layer=len(self.levels),
                            dim=self.encoder.dim, layers=len(self.levels), heads=1,
                            concepts=[l.k for l in self.levels], held_out=cand_nll,
                        ))
                        if watch_fn is not None:
                            new_w = watch_fn()
                            if new_w is not None:
                                live_watch = new_w
                                best_watch_nll = min(best_watch_nll, new_w) if best_watch_nll is not None else new_w
                        emit_progress((rnd + 0.95) / max(growth_rounds, 1), note=note, grew_flag=True)
                        break
                    else:
                        self.levels.pop()
                if not added_layer and not first_piece:
                    self._layer_cooldown = 4

            if not grew:
                break

        return grew_any, notes

    def fit(self, train_ids, val_ids=None, em_iters=4, growth_rounds=16, split_batch=0):
        """Train the unified concept model end-to-end on a token stream."""
        rng = np.random.default_rng(self.seed)
        train_ids = np.asarray(train_ids, np.int64)
        train_docs = _split_documents(train_ids, self.eos, self.max_context)
        if val_ids is None:
            if len(train_docs) >= 4:
                cut = max(1, int(len(train_docs) * 0.85))
                fit_docs, val_docs = train_docs[:cut], train_docs[cut:]
            else:
                cut = max(4, int(len(train_ids) * 0.85))
                fit_docs = _split_documents(train_ids[:cut], self.eos, self.max_context)
                val_docs = _split_documents(train_ids[cut:], self.eos, self.max_context)
        else:
            fit_docs = train_docs
            val_docs = _split_documents(np.asarray(val_ids, np.int64), self.eos, self.max_context)

        self._fit_token_space(np.concatenate(fit_docs) if fit_docs else train_ids)
        self.encoder.fit_normalization(fit_docs)
        x_tr, y_tr = self._encode_pairs(fit_docs)
        x_va, y_va = self._encode_pairs(val_docs)
        if not len(x_tr):
            return self
        y_tr_emb = self.encoder.embeddings[y_tr].astype(np.float64)
        y_tr_grp = self.groups[y_tr]
        self.tokens_trained += len(y_tr)
        self.tokens = self.tokens_trained

        lvl0 = ConceptLevel(
            self.encoder.dim + self.feature_dim, self.embed_dim, len(self.members_by_group), self.vocabulary,
            target_weight=self.target_weight, level_mix=1.0,
        )
        lvl0.initialize(x_tr, y_tr_emb, y_tr_grp, y_tr, self.start_concepts, rng)
        lvl0.em_update(x_tr, y_tr_emb, y_tr_grp, y_tr, self.group_prior, step=1.0, iters=em_iters, unigram=self.unigram)
        self.levels = [lvl0]
        self.model = SimpleNamespace(net=self, tables={})
        self._calibrate_kappas(x_va, y_va)
        if self.growth and growth_rounds > 0:
            if self.receptive_growth:
                _, _, x_tr, x_va = self._run_receptive_morphogenesis(
                    fit_docs, val_docs, x_tr, y_tr, y_tr_emb, y_tr_grp, x_va, y_va,
                    first_piece=True, max_ops=4,
                )
            self._run_morphogenesis(
                x_tr, y_tr, y_tr_emb, y_tr_grp, x_va, y_va, rng,
                growth_rounds=growth_rounds, split_batch=split_batch, em_iters=em_iters, em_step=1.0,
                first_piece=True,
            )
            if self.receptive_growth:
                _, _, x_tr, x_va = self._run_receptive_morphogenesis(
                    fit_docs, val_docs, x_tr, y_tr, y_tr_emb, y_tr_grp, x_va, y_va,
                    first_piece=True, max_ops=2,
                )
        self._update_lexical_docs(fit_docs)
        self._calibrate_lex(val_docs)
        self._ctx_grow_batch(fit_docs, val_docs)
        self._calibrate_cache(val_docs)
        self._calibrated_tokens = self.tokens_trained
        return self

    @staticmethod
    def _partition_docs_by_tokens(docs, n_sub):
        """Partition ``docs`` into ``n_sub`` sequential chunks with balanced token counts."""
        if n_sub <= 1 or len(docs) <= 1:
            return [list(docs)], [max(sum(max(len(d) - 1, 1) for d in docs), 1)]
        n_sub = min(int(n_sub), len(docs))
        weights = [max(len(d) - 1, 1) for d in docs]
        cum = np.cumsum(weights)
        total = int(cum[-1])
        cuts = [0]
        for k in range(1, n_sub):
            lo = cuts[-1] + 1
            hi = len(docs) - (n_sub - k)
            if lo >= hi:
                cuts.append(lo)
            else:
                target = total * k / n_sub
                idx = int(np.searchsorted(cum[lo - 1:hi], target)) + lo
                cuts.append(min(max(idx, lo), hi))
        cuts.append(len(docs))
        chunks = [list(docs[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]
        chunk_w = [int(sum(weights[a:b])) for a, b in zip(cuts[:-1], cuts[1:])]
        return chunks, chunk_w

    # ---- queue incremental interface ----------------------------------------------------------------------
    def add(self, ids, train, tune, check, documents=None, starts_in_piece=None):
        """Learn one queue piece across balanced sequential sub-blocks, interleaving encoding, additive Natural-EM,
        receptive + structural morphogenesis, lexical refinement, and calibrated validation smoothly from 0% to 100%."""
        started = time.monotonic()
        ids = np.asarray(ids, np.int64)
        if not len(ids):
            return
        if check is not None:
            check()
        self.piece = self.piece or len(ids)
        step_start = self.read / max(self.piece, 1)
        step_end = (self.read + len(ids)) / max(self.piece, 1)
        piece_docs = _split_documents(ids, self.eos, self.max_context)
        if self.decide_on is not None:
            raw_val_docs = _split_documents(np.asarray(self.decide_on, np.int64), self.eos, self.max_context)
        else:
            raw_val_docs = [doc for piece in (tune or ()) for doc in _split_documents(piece, self.eos, self.max_context)]
        val_docs = _cap_validation_docs(raw_val_docs, max_tokens=8192)
        rng = np.random.default_rng(self.seed + int(self.tokens // max(self.piece, 1)))

        first_piece = self.encoder is None
        if first_piece:
            if not self.trace and (self.watch or val_docs):
                self.trace.append([round(step_start, 4), float(math.log(max(self.vocabulary, 1)))])
            if self.report is not None:
                self.report('tokens', 1, time.monotonic() - started, step=1, steps=2, inside_permille=150)
            sample_src = np.asarray(train[:min(len(train), 4_000_000)], np.int64) if len(train) else ids
            self._fit_token_space(sample_src)
            if check is not None:
                check()
            if self.report is not None:
                self.report('tokens', 1, time.monotonic() - started, step=2, steps=2, inside_permille=650)
            self.encoder.fit_normalization(piece_docs)
            rho = 1.0
        else:
            start_w = None
            if not self.trace or abs(self.trace[-1][0] - step_start) > 1e-3:
                pre_watch = self._build_watch_evaluator(val_docs)
                start_w = pre_watch() if pre_watch is not None else None
                if start_w is not None:
                    self.trace.append([round(step_start, 4), start_w])
            elif self.trace:
                start_w = float(self.trace[-1][1])
            if self.report is not None:
                self.report('network', 0, max(time.monotonic() - started, 1e-6),
                            learned=int(self.read), piece=int(len(ids)), done=0, again=0,
                            held_milli=int(1000 * start_w) if start_w is not None else 0,
                            live_nll=round(start_w, 4) if start_w is not None else None,
                            speed=0, network=self.footprint())
            self._accumulate_unigram(ids)
            est_pairs = max(sum(max(len(d) - 1, 0) for d in piece_docs), 1)
            rho = min(0.35, est_pairs / max(self.tokens_trained + est_pairs, 1))

        x_va, y_va = self._encode_pairs(val_docs, check=check)
        lex_val_ctx = self._prepare_lex_val(val_docs)
        cache_val_ctx = self._prepare_cache_val(val_docs)
        watch_fn = self._build_watch_evaluator(val_docs)

        if len(ids) >= 16384 and len(piece_docs) >= 8:
            n_sub = 8
        elif len(ids) >= 2048 and len(piece_docs) >= 4:
            n_sub = 4
        elif len(ids) >= 512 and len(piece_docs) >= 2:
            n_sub = 2
        else:
            n_sub = 1
        doc_chunks, chunk_weights = self._partition_docs_by_tokens(piece_docs, n_sub)
        n_sub = len(doc_chunks)
        total_w = max(sum(chunk_weights), 1)
        total_morph_budget = 8 if first_piece else 2

        docs_seen = []
        x_seen_parts, y_seen_parts = [], []
        cum_w = 0
        prev_done_toks = 0
        best_w = float(self.trace[-1][1]) if self.trace else None

        for m in range(n_sub):
            if check is not None:
                check()
            cum_w += chunk_weights[m]
            frac = 1.0 if m == n_sub - 1 else (cum_w / total_w)
            done_toks = int(len(ids)) if m == n_sub - 1 else int(round(frac * len(ids)))

            docs_seen.extend(doc_chunks[m])
            x_m, y_m = self._encode_pairs(doc_chunks[m], check=check)
            if len(x_m):
                x_seen_parts.append(x_m)
                y_seen_parts.append(y_m)
                y_m_emb = self.encoder.embeddings[y_m].astype(np.float64)
                y_m_grp = self.groups[y_m]
                self.tokens_trained += len(y_m)

                if not self.levels:
                    lvl0 = ConceptLevel(
                        self.encoder.dim + self.feature_dim, self.embed_dim, len(self.members_by_group), self.vocabulary,
                        target_weight=self.target_weight, level_mix=1.0,
                    )
                    lvl0.initialize(x_m, y_m_emb, y_m_grp, y_m, self.start_concepts, rng)
                    lvl0.em_update(x_m, y_m_emb, y_m_grp, y_m, self.group_prior,
                                   step=1.0, iters=3, unigram=self.unigram)
                    self.levels = [lvl0]
                    self.model = SimpleNamespace(net=self, tables={})
                else:
                    cur_x = x_m
                    step_em = 1.0 if first_piece else rho
                    for idx_lvl, lvl in enumerate(self.levels):
                        if check is not None:
                            check()
                        lvl.em_update(cur_x, y_m_emb, y_m_grp, y_m, self.group_prior,
                                      step=step_em, iters=1, unigram=self.unigram, accumulate=True)
                        if idx_lvl < len(self.levels) - 1:
                            cur_x = lvl.residual_only(cur_x)

            prev_lex_ord = self._active_lex_order()
            self._update_lexical_docs(doc_chunks[m])
            if self._ctx_enabled():
                if not self.ctx_orders:
                    self._ctx_start(doc_chunks[m])
                else:
                    self._ctx_observe_docs(doc_chunks[m])

            grew_m = False
            morph_notes = []

            # Receptive morphogenesis (local lags + temporal EMA scales + redundancy pruning)
            want_receptive = (
                self.growth and self.receptive_growth and len(x_va) and self.levels and docs_seen
                and ((first_piece and (m == 0 or m == n_sub - 1)) or (not first_piece and m == n_sub - 1))
            )
            if want_receptive:
                self._calibrate_kappas(x_va, y_va, fast=True)
                rec_docs = _cap_validation_docs(docs_seen[-min(len(docs_seen), 64):], max_tokens=49152)
                x_rec, y_rec = self._encode_pairs(rec_docs, check=check)
                if len(x_rec):
                    grew_rec, rec_notes, _, x_va = self._run_receptive_morphogenesis(
                        rec_docs, val_docs, x_rec, y_rec,
                        self.encoder.embeddings[y_rec].astype(np.float64), self.groups[y_rec],
                        x_va, y_va, first_piece=first_piece,
                        max_ops=(3 if (first_piece and m == 0) else 2),
                        check=check,
                    )
                    if grew_rec:
                        grew_m = True
                        morph_notes.extend(rec_notes)
                        x_all_new, y_all_new = self._encode_pairs(docs_seen, check=check)
                        x_seen_parts = [x_all_new] if len(x_all_new) else []
                        y_seen_parts = [y_all_new] if len(y_all_new) else []
                        lex_val_ctx = self._prepare_lex_val(val_docs)
                        cache_val_ctx = None
                        if self._active_lex_order() > prev_lex_ord:
                            self._update_lexical_docs(docs_seen)

            if m == n_sub - 1 and self.levels:
                if first_piece and len(self.levels) == 1 and x_seen_parts:
                    x_all = x_seen_parts[0] if len(x_seen_parts) == 1 else np.concatenate(x_seen_parts, axis=0)
                    y_all = y_seen_parts[0] if len(y_seen_parts) == 1 else np.concatenate(y_seen_parts, axis=0)
                    self.levels[0].em_update(
                        x_all, self.encoder.embeddings[y_all].astype(np.float64), self.groups[y_all], y_all,
                        self.group_prior, step=1.0, iters=2, unigram=self.unigram,
                    )
                for lvl in self.levels:
                    lvl.merge_redundant()

            rounds_m = round(total_morph_budget * (m + 1) / n_sub) - round(total_morph_budget * m / n_sub)
            if self.growth and len(x_va) and self.levels and x_seen_parts and rounds_m > 0:
                self._calibrate_kappas(x_va, y_va, fast=True)
                x_seen = x_seen_parts[0] if len(x_seen_parts) == 1 else np.concatenate(x_seen_parts, axis=0)
                y_seen = y_seen_parts[0] if len(y_seen_parts) == 1 else np.concatenate(y_seen_parts, axis=0)
                if not first_piece and len(x_seen) > 49152:
                    x_seen = x_seen[-49152:]
                    y_seen = y_seen[-49152:]
                y_seen_emb = self.encoder.embeddings[y_seen].astype(np.float64)
                y_seen_grp = self.groups[y_seen]
                grew_c, c_notes = self._run_morphogenesis(
                    x_seen, y_seen, y_seen_emb, y_seen_grp, x_va, y_va, rng,
                    growth_rounds=rounds_m, split_batch=0, em_iters=2, em_step=rho, check=check,
                    first_piece=first_piece, watch_fn=watch_fn, started=started, piece_len=len(ids),
                    progress_span=(prev_done_toks, done_toks), sub_step=m + 1, sub_total=n_sub,
                )
                if grew_c:
                    grew_m = True
                    morph_notes.extend(c_notes)

            if self.levels and self._ctx_candidate() is not None and val_docs:
                ctx_note = self._ctx_test_candidate(val_docs, backfill_docs=docs_seen)
                if ctx_note:
                    grew_m = True
                    morph_notes.append(ctx_note)
                    cache_val_ctx = None

            if self.levels:
                self._calibrate_kappas(x_va, y_va, fast=(m < n_sub - 1 and not grew_m))
                self._calibrate_lex(val_docs, prepared_ctx=lex_val_ctx)
                if m == 0 or m == n_sub - 1 or grew_m or (m + 1) % max(1, n_sub // 4) == 0:
                    self._calibrate_cache(val_docs, prepared_ctx=cache_val_ctx)

                w_nll = watch_fn() if watch_fn is not None else (
                    float(-np.log(np.maximum(self.target_probs_context(x_va, y_va), 1e-300)).mean()) if len(x_va) else None
                )
                if w_nll is not None:
                    best_w = w_nll if best_w is None else min(best_w, w_nll)
                    pos_x = round(step_end if m == n_sub - 1 else (step_start + frac * (step_end - step_start)), 4)
                    if self.trace and self.trace[-1][0] == pos_x and len(self.trace[-1]) == 2:
                        self.trace[-1][1] = w_nll
                    else:
                        self.trace.append([pos_x, w_nll])
                if self.report is not None:
                    elapsed = max(time.monotonic() - started, 1e-6)
                    self.report(
                        'network', 0, elapsed,
                        learned=int(self.read + done_toks),
                        piece=int(len(ids)),
                        done=done_toks,
                        again=0,
                        sub_step=m + 1,
                        sub_total=n_sub,
                        held_milli=int(1000 * best_w) if best_w is not None else 0,
                        live_nll=round(w_nll, 4) if w_nll is not None else None,
                        speed=int(max(done_toks, 1) / elapsed),
                        network=self.footprint(),
                        grew=bool(grew_m),
                        morph_note=', '.join(morph_notes) if morph_notes else None,
                    )
            prev_done_toks = done_toks

        self._ctx_commit()
        self.read += len(ids)
        self.tokens += len(ids)
        self.tail = ids[-max(self.max_context, 1):]
        if self.model is None and self.encoder is not None:
            self.model = SimpleNamespace(net=self, tables={})
        if self.levels:
            self._calibrated_tokens = self.tokens_trained

    def judge(self, pieces, final=False):
        """Recalibrate hierarchical smoothing on held-out validation when needed."""
        if not self.levels or (not pieces and self.decide_on is None):
            return
        if not final and getattr(self, '_calibrated_tokens', -1) == self.tokens_trained:
            return
        if self.decide_on is not None:
            raw_docs = _split_documents(np.asarray(self.decide_on, np.int64), self.eos, self.max_context)
        else:
            raw_docs = [doc for piece in pieces[:8] for doc in _split_documents(piece, self.eos, self.max_context)]
        val_docs = _cap_validation_docs(raw_docs, max_tokens=8192)
        x_va, y_va = self._encode_pairs(val_docs)
        if len(x_va):
            self._calibrate_kappas(x_va, y_va)
            self._calibrate_lex(val_docs)
            if final:
                self._calibrate_cache(val_docs[:16])
            self._calibrated_tokens = self.tokens_trained
            if self.watch and self.trace and len(self.trace[-1]) == 2:
                w_fn = self._build_watch_evaluator(val_docs)
                w_end = w_fn() if w_fn is not None else None
                if w_end is not None:
                    self.trace[-1][1] = w_end

    def _inputs_at_level(self, x, target_level):
        cur = x
        for lvl in self.levels[:target_level]:
            cur = lvl.residual_only(cur)
        return cur

    def probabilities_from_context(self, x):
        N = len(x)
        p = np.broadcast_to(self.unigram[None, :], (N, self.vocabulary)).copy()
        p_grp = np.broadcast_to(self.group_prior[None, :], (N, len(self.members_by_group))).copy()
        cur = x
        u_emb = self.encoder.unit_embeddings
        g_log_pu = getattr(self, 'group_log_pu', None)
        g_pu = getattr(self, 'group_pu', None)
        g_ord = getattr(self, '_grp_order', None)
        g_cuts = getattr(self, '_grp_cuts', None)
        g_ne = getattr(self, '_grp_nonempty', None)
        for idx_l, lvl in enumerate(self.levels):
            t = lvl.route_context(cur)
            p, p_grp = lvl.token_probs_full(
                t, p, p_grp, u_emb, self.members_by_group, self.unigram,
                groups=self.groups, group_log_pu=g_log_pu, group_pu=g_pu,
                grp_order=g_ord, grp_cuts=g_cuts, grp_nonempty=g_ne,
            )
            if idx_l < len(self.levels) - 1:
                cur, _ = lvl.residual(cur, t=t)
        return p

    def target_probs_context(self, x, y_tok):
        y_tok = np.asarray(y_tok, np.int64)
        y_grp = self.groups[y_tok]
        p_tok = self.unigram[y_tok].copy()
        p_grp = self.group_prior[y_grp].copy()
        cur = x
        u_emb = self.encoder.unit_embeddings
        for idx_l, lvl in enumerate(self.levels):
            t = lvl.route_context(cur)
            p_tok, p_grp = lvl.target_probs(
                t, y_tok, y_grp, p_tok, p_grp, u_emb, self.members_by_group, self.unigram,
            )
            if idx_l < len(self.levels) - 1:
                cur, _ = lvl.residual(cur, t=t)
        return np.maximum(p_tok, 1e-300)

    def _apply_cache_single(self, base_p, state_x, keys, after):
        norm = max(float(np.linalg.norm(state_x)), 1e-12)
        q = (state_x / norm).astype(np.float64)
        k_mat = np.asarray(keys, np.float64)
        scores = (k_mat @ q) * self.cache_temp
        top = max(float(scores.max()), self.cache_sentinel)
        e = np.exp(scores - top)
        e0 = math.exp(self.cache_sentinel - top)
        total = float(e.sum()) + e0
        cache_p = np.bincount(np.asarray(after, np.int64), weights=e / total, minlength=self.vocabulary)
        return (e0 / total) * base_p + cache_p

    @staticmethod
    def _apply_cache_targets(base_p, xn, nxt, temp, sentinel, valid_src=None):
        T = len(base_p)
        scores = (xn @ xn.T) * temp
        earlier = np.tril(np.ones((T, T), dtype=bool), -1)
        if valid_src is not None:
            earlier &= np.asarray(valid_src, dtype=bool)[None, :]
        scores = np.where(earlier, scores, -np.inf)
        same = nxt[None, :] == nxt[:, None]
        top = np.maximum(scores.max(axis=1), sentinel)
        e = np.where(earlier, np.exp(scores - top[:, None]), 0.0)
        e0 = np.exp(sentinel - top)
        total = e.sum(axis=1) + e0
        return (e0 / total) * base_p + (e * same).sum(axis=1) / total

    def targets(self, doc):
        doc = np.asarray(doc, np.int64)
        if len(doc) < 2:
            return np.zeros(0, np.float64)
        if self.encoder is None or not self.levels:
            return np.maximum(self.unigram[doc[1:]], 1e-300)
        x = self._encode_rows(doc[:-1])
        base_p = self._apply_lexical_targets(doc, self.target_probs_context(x, doc[1:]))
        if not self.use_cache or len(base_p) < 2:
            return base_p
        is_legacy = getattr(self, '_episodic_mode', 'associative') == 'legacy_ctx'
        if not is_legacy:
            return self._episodic_target_probs(doc, base_p)
        norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        aff, earlier, same = self._episodic_doc_affinities(doc, x_norm=x / norms)
        scores = np.where(earlier, aff * self.cache_temp, -np.inf)
        top = np.maximum(scores.max(axis=1), self.cache_sentinel)
        e = np.where(earlier, np.exp(scores - top[:, None]), 0.0)
        e0 = np.exp(self.cache_sentinel - top)
        total = e.sum(axis=1) + e0
        return (e0 / total) * base_p + (e * same).sum(axis=1) / total

    def logp(self, ids, positions=None):
        ids = np.asarray(ids, np.int64)
        pos = np.arange(len(ids)) if positions is None else np.asarray(positions)
        if self.encoder is None or not self.levels or not len(ids):
            return np.full(len(pos), -math.log(max(self.vocabulary, 1)), np.float64)
        out = np.empty(len(ids), np.float64)
        bounds = np.r_[0, np.flatnonzero(ids == self.eos) + 1]
        bounds = np.unique(np.r_[bounds, len(ids)])
        for a, b in zip(bounds[:-1], bounds[1:]):
            doc = np.r_[self.eos, ids[a:b]]
            out[a:b] = np.log(np.maximum(self.targets(doc), 1e-300))
        return out[pos]

    def prediction_cursor(self, ids):
        if self.encoder is None or not self.levels:
            return None
        ids = np.asarray(ids, np.int64)
        ends = np.flatnonzero(ids == self.eos)
        start = int(ends[-1]) + 1 if len(ends) else 0
        return UnifiedCursor(self, ids[start:])

    def cursor(self, ids=()):
        return self.prediction_cursor(ids)

    def distribution(self, ids):
        cur = self.prediction_cursor(ids)
        return cur.distribution() if cur is not None else self.unigram.copy()

    def generate(self, ids, count, stop=(), temperature=0.0, seed=0, cursor=None):
        rng = np.random.default_rng(seed)
        cur = cursor or self.prediction_cursor(ids)
        stop_set = {int(s) for s in stop if s is not None and 0 <= int(s) < self.vocabulary}
        out = []
        for _ in range(int(count)):
            p = cur.distribution() if cur is not None else self.unigram
            if not out and stop_set:
                p_first = p.copy()
                for s_tok in stop_set:
                    p_first[s_tok] = 0.0
                s_mass = float(p_first.sum())
                if s_mass > 1e-30:
                    p = p_first / s_mass
            if temperature and temperature > 0:
                logits = np.log(np.maximum(p, 1e-300)) / float(temperature)
                w = np.exp(logits - logits.max())
                tok = int(rng.choice(self.vocabulary, p=w / w.sum()))
            else:
                tok = int(np.argmax(p))
            if tok in stop_set:
                break
            out.append(tok)
            if cur is not None:
                if tok == self.eos:
                    cur = self.prediction_cursor(())
                else:
                    cur.observe(tok, remember=False)
        return out

    # ---- introspection, graph, explain & UI metrics -----------------------------------------------------
    def diagnostics(self):
        report = []
        for idx, lvl in enumerate(self.levels):
            eff_k, mean_max_cos, _ = lvl.concept_usage()
            report.append(dict(
                level=idx,
                concepts=lvl.k,
                effective_k=round(eff_k, 2),
                utilization_pct=round(100.0 * eff_k / max(lvl.k, 1), 1),
                mean_max_cosine=round(mean_max_cos, 3),
                group_kappa=lvl.group_kappa,
                token_kappa=lvl.token_kappa,
                inv_scale=lvl.inv_scale,
                level_mix=lvl.level_mix,
            ))
        return report

    def race_measures(self, net=None):
        """Return (concepts_in_use_per_level, utilization_ratio_per_level) for UI status tiles."""
        if not self.levels:
            return None, None
        used, ratios = [], []
        for lvl in self.levels:
            eff_k, _, share = lvl.concept_usage()
            used.append(float((share >= 0.1 / max(lvl.k, 1)).sum()))
            ratios.append(float(eff_k / max(lvl.k, 1)))
        return used, ratios

    def footprint(self):
        lag_offs = list(self.encoder.lag_offsets) if self.encoder is not None else list(self.lag_offsets)
        decs = list(self.encoder.decays) if self.encoder is not None else list(self.decays)
        dim = self.encoder.dim if self.encoder is not None else (len(lag_offs) + len(decs)) * self.embed_dim
        emb_params = self.encoder.embeddings.size if self.encoder is not None else self.vocabulary * self.embed_dim
        layer_concept_params = sum(lvl.nparams() for lvl in self.levels) + sum(lx.nparams() for lx in self.lex_layers)
        layer_concept_params += sum(m.nparams() for m in self.ctx_orders)
        total_params = int(emb_params + self.unigram.size + layer_concept_params)
        max_dim = int(self.limits.get('max_dim', 0) or 0)
        max_channels = max(1, max_dim // self.embed_dim) if max_dim > self.embed_dim else 8
        lex_bytes = sum(int(lx.keys.nbytes + lx.tot.nbytes + lx.dist.nbytes + lx.f_idx.nbytes + lx.f_val.nbytes)
                        for lx in self.lex_layers)
        return dict(
            dim=int(dim) + self.feature_dim,
            layers=len(self.levels),
            groups=[[1, lvl.k] for lvl in self.levels],
            parameters=total_params,
            bytes=self.nbytes(),
            layer_parameters=layer_concept_params,
            layer_concept_parameters=layer_concept_params,
            lag_offsets=lag_offs,
            decays=[round(float(d), 4) for d in decs],
            context_orders=[m.order for m in self.ctx_orders if m.active],
            context_candidate=(self._ctx_candidate().order if self._ctx_candidate() is not None else None),
            context_bytes=self._ctx_nbytes(),
            embed_dim=int(self.embed_dim),
            max_channels=int(max_channels),
            max_lag=5,
            lex_orders=len(self.lex_layers),
            lex_bytes=int(lex_bytes),
            lex_caps=[int(lx.max_contexts) for lx in self.lex_layers],
            lex_top_m=[int(lx.top_m) for lx in self.lex_layers],
            episodic_orders=list(EPISODIC_ORDERS),
            sparse_cap=int(self.levels[0].sparse_cap) if self.levels else 1024,
            min_structural_gain=float(MIN_STRUCTURAL_GAIN),
        )

    def describe(self, documents, decode=None, concepts=3, examples=4):
        """Summarize active concepts per level with example contexts (compatible with UI)."""
        if self.encoder is None or not self.levels:
            return []
        found = [[] for _ in self.levels]
        where, tokens_all = [], []
        for n, doc in enumerate(documents):
            doc = np.asarray(doc, np.int64)
            if len(doc) < 2:
                continue
            cur = self._encode_rows(doc)
            for i, lvl in enumerate(self.levels):
                t = lvl.route_context(cur)
                found[i].append(t)
                cur, _ = lvl.residual(cur, t=t)
            where += [(n, j) for j in range(len(doc))]
            tokens_all.extend(int(x) for x in doc)
        if not where:
            return []
        tokens_arr = np.asarray(tokens_all, np.int64)
        show = (lambda n, j: '…' + decode(list(np.asarray(documents[n])[max(0, j - 4):j])) + '[' + decode([int(documents[n][j])]) + ']'
                ) if decode else (lambda n, j: str(int(documents[n][j])))
        out = []
        for i, lvl in enumerate(self.levels):
            t = np.concatenate(found[i], axis=0)
            share = t.sum(0) / max(float(t.sum()), 1e-12)
            active = float(np.exp(-(share * np.log(share + 1e-12)).sum()))
            in_use = float((share >= 0.1 / max(len(share), 1)).sum())
            hard = t.argmax(1)
            tied = [np.unique(tokens_arr[hard == k], return_counts=True)[1].max() / (hard == k).sum()
                    for k in np.unique(hard) if (hard == k).sum() >= 20]
            shown = []
            for k in np.argsort(-share)[:concepts]:
                best = np.argsort(-t[:, k])[:examples]
                shown.append(dict(concept=int(k), mass=float(share[k]),
                                  examples=[show(*where[j]).replace('\n', '⏎') for j in best]))
            out.append(dict(layer=i + 1, active=[round(active, 1)], in_use=[round(in_use, 1)],
                            tied=float(np.mean(tied)) if tied else None, concepts=shown))
        return out

    def graph(self, documents, decode=None, labels=3):
        """Build the hierarchical multi-parent concept graph for the UI."""
        if self.encoder is None or not self.levels:
            return dict(nodes=[], edges=[])
        found = [[] for _ in self.levels]
        now, after = [], []
        for doc in documents:
            doc = np.asarray(doc, np.int64)
            if len(doc) < 2:
                continue
            cur = self._encode_rows(doc[:-1])
            for i, lvl in enumerate(self.levels):
                t = lvl.route_context(cur)
                found[i].append(t)
                cur, _ = lvl.residual(cur, t=t)
            words = [decode([int(x)]).strip() or str(int(x)) for x in doc] if decode else [str(int(x)) for x in doc]
            now += words[:-1]
            after += words[1:]
        if not now:
            return dict(nodes=[], edges=[])
        u_in, inv_in = np.unique(np.array(now, dtype=object).astype(str), return_inverse=True)
        u_out, inv_out = np.unique(np.array(after, dtype=object).astype(str), return_inverse=True)
        ev_in = np.bincount(inv_in, minlength=len(u_in)) / len(now)
        ev_out = np.bincount(inv_out, minlength=len(u_out)) / len(after)

        def telling(mass, everywhere, text_list):
            share = mass / max(float(mass.sum()), 1e-12)
            score = np.where(mass > 0, mass * np.log(np.maximum(share, 1e-300) / np.maximum(everywhere, 1e-300)), -np.inf)
            return [str(text_list[int(idx)]) for idx in np.argsort(-score)[:labels]]

        nodes, edges, kept = [], [], []
        for i, lvl in enumerate(self.levels):
            t = np.concatenate(found[i], axis=0)
            K = t.shape[1]
            share = t.sum(0) / max(float(t.sum()), 1e-12)
            keep = sorted([int(k) for k in np.argsort(-share)[:min(K, 64)] if share[k] >= 0.05 / max(K, 1)]) or [int(np.argmax(share))]
            kept.append((t, keep))
            for k in keep:
                w = t[:, k]
                into = np.bincount(inv_in, weights=w, minlength=len(u_in))
                out = np.bincount(inv_out, weights=w, minlength=len(u_out))
                nodes.append(dict(id=f'{i + 1}.1.{k + 1}', layer=i + 1, group=1, concept=k + 1,
                                  role=f'concetto dello strato {i + 1}', mass=float(share[k]),
                                  enters=telling(into, ev_in, u_in), follows=telling(out, ev_out, u_out)))
            if len(keep) > 1:
                _, gx, _, _, _ = lvl.parameters()
                gk = gx[keep]
                gn = gk / np.maximum(np.linalg.norm(gk, axis=1, keepdims=True), 1e-12)
                sim = gn @ gn.T
                for a_idx, k1 in enumerate(keep):
                    peers = [b_idx for b_idx in range(len(keep)) if b_idx != a_idx and sim[a_idx, b_idx] > 0.35]
                    peers = sorted(peers, key=lambda b_idx: -float(sim[a_idx, b_idx]))[:2]
                    for b_idx in peers:
                        k2 = keep[b_idx]
                        edges.append(dict(source=f'{i + 1}.1.{k1 + 1}', target=f'{i + 1}.1.{k2 + 1}',
                                          weight=float(sim[a_idx, b_idx]), kind='legge'))
        for i in range(len(self.levels) - 1):
            (t1, keep1), (t2, keep2) = kept[i], kept[i + 1]
            base = t2.mean(0)
            pmass = np.maximum(t1.sum(0), 1e-12)
            cmass = np.maximum(t2.sum(0), 1e-12)
            co = t1[:, keep1].T @ t2[:, keep2]
            linked_children = set()
            for a, k1 in enumerate(keep1):
                for b, k2 in enumerate(keep2):
                    w = float(co[a, b] / pmass[k1])
                    pshare = float(co[a, b] / cmass[k2])
                    lift = float(w / max(float(base[k2]), 1e-12))
                    if (w > 0.5 / max(t2.shape[1], 1) and lift > 1.02) or pshare > 0.25:
                        linked_children.add(b)
                        edges.append(dict(source=f'{i + 1}.1.{k1 + 1}', target=f'{i + 2}.1.{k2 + 1}',
                                          weight=w, parent_share=pshare, kind='porta a',
                                          relation='specializza', lift=lift))
            for b, k2 in enumerate(keep2):
                if b not in linked_children and len(keep1):
                    a = int(np.argmax(co[:, b]))
                    k1 = keep1[a]
                    edges.append(dict(source=f'{i + 1}.1.{k1 + 1}', target=f'{i + 2}.1.{k2 + 1}',
                                      weight=float(co[a, b] / pmass[k1]),
                                      parent_share=float(co[a, b] / cmass[k2]),
                                      kind='porta a', relation='specializza', lift=1.0))
        return dict(nodes=nodes, edges=edges)

    def _causal_word_weights(self, all_ids, upto_len, top_n=6):
        """Salience-gated causal influence of tokens 0..upto_len-1 on the encoded state at upto_len-1."""
        if upto_len <= 0:
            return []
        seq = np.asarray(all_ids[:upto_len], np.int64)
        gates = self.encoder.token_gates if (self.encoder is not None and self.encoder.token_gates is not None) else None
        g_seq = gates[seq].astype(np.float64) if gates is not None else np.ones(upto_len, np.float64)
        w = np.zeros(upto_len, np.float64)
        lag_offs = self.encoder.lag_offsets if self.encoder is not None else self.lag_offsets
        decs = self.encoder.decays if self.encoder is not None else self.decays
        legacy_gate = bool(self.encoder.legacy_ema_gate) if self.encoder is not None else False
        for lag in lag_offs:
            if lag < upto_len:
                j = upto_len - 1 - lag
                w[j] += (0.55 if lag == 0 else 0.30 / lag) * max(g_seq[j], 0.25)
        for lam in decs:
            lam_f = float(lam)
            alpha = 1.0 - lam_f
            rem = 1.0
            for j in range(upto_len - 1, -1, -1):
                if gates is not None:
                    if legacy_gate:
                        gt = alpha * g_seq[j] if lam_f >= 0.7 else alpha
                    else:
                        gt = alpha * ((1.0 - lam_f) + lam_f * g_seq[j])
                else:
                    gt = alpha
                w[j] += rem * gt
                rem *= (1.0 - gt)
                if rem < 1e-3:
                    break
        if len(w) > 0:
            w = w / max(float(w.sum()), 1e-12)
        picks = [int(j) for j in np.argsort(-w)[:top_n] if w[j] >= 0.03]
        return [(j, float(w[j])) for j in picks]

    def explain(self, prompt, produced, decode=None, top=3):
        """Token-by-token explanation of concept routing, per-level predictions, word links, and episodic memory."""
        if self.encoder is None or not self.levels or not len(produced):
            return []
        prompt = [int(t) for t in prompt]
        produced = [int(t) for t in produced]
        all_ids = prompt + produced
        words = [decode([t]) if decode else str(t) for t in all_ids]
        full_x = self._encode_rows(np.asarray(all_ids, np.int64))
        full_memberships = []
        x_scan = full_x
        for lvl in self.levels:
            t_scan = lvl.route_context(x_scan)
            full_memberships.append(t_scan)
            x_scan, _ = lvl.residual(x_scan, t=t_scan)

        ends = [idx for idx, tok_id in enumerate(prompt) if tok_id == self.eos]
        doc_start = ends[-1] + 1 if ends else 0
        is_legacy = getattr(self, '_episodic_mode', 'associative') == 'legacy_ctx'
        cache_positions = []
        cur = UnifiedCursor(self)
        for pos_j in range(doc_start, len(prompt)):
            t_id = prompt[pos_j]
            before_len = len(cur.keys)
            cur.observe(t_id, remember=True)
            if len(cur.keys) > before_len:
                cache_positions.append(pos_j)

        u_emb = self.encoder.unit_embeddings
        g_log_pu = getattr(self, 'group_log_pu', None)
        steps = []
        for n, tok in enumerate(produced):
            pos = len(prompt) + n
            p_full = cur.distribution()
            lp = float(np.log(max(float(p_full[tok]), 1e-300)))
            mem = dict(weight=0.0, sources=[])
            if self.use_cache:
                if is_legacy and cur.keys:
                    norm = max(float(np.linalg.norm(cur.state_x)), 1e-12)
                    q = (cur.state_x / norm).astype(np.float64)
                    scores = (np.asarray(cur.keys, np.float64) @ q) * self.cache_temp
                    top_s = max(float(scores.max()), self.cache_sentinel)
                    e = np.exp(scores - top_s)
                    e0 = math.exp(self.cache_sentinel - top_s)
                    tot = float(e.sum()) + e0
                    a = e / tot
                    mem = dict(
                        weight=float(1.0 - e0 / tot),
                        sources=[(int(cache_positions[j]), float(a[j]))
                                 for j in np.argsort(-a)[:top] if j < len(cache_positions) and a[j] > 0.01],
                    )
                elif (not is_legacy) and self.cache_mix > 0.0:
                    order, rec = self._episodic_lookup(cur.ep_cues, cur.hist)
                    if rec:
                        total = sum(len(v) for v in rec.values())
                        w = self._episodic_mix_weight(self.cache_mix, order) if total else 0.0
                        if w > 0.0:
                            sources = []
                            for tok_id, positions in rec.items():
                                for ep_pos in positions:
                                    prompt_pos = doc_start + int(ep_pos) - 1
                                    if 0 <= prompt_pos < len(all_ids):
                                        sources.append((prompt_pos, w / total))
                            sources.sort(key=lambda item: -item[1])
                            mem = dict(weight=w, sources=sources[:top])

            looked = self._causal_word_weights(all_ids[doc_start:pos], pos - doc_start, top_n=6)
            looked = [(doc_start + j_rel, w_j) for j_rel, w_j in looked]
            levels_info = []
            x_cur = cur.state_x[None, :]
            p_lvl = self.unigram[None, :].copy()
            pg_lvl = self.group_prior[None, :].copy()
            for i, lvl in enumerate(self.levels):
                t = lvl.route_context(x_cur)[0]
                lp_before = math.log(max(float(p_lvl[0, tok]), 1e-300))
                p_lvl, pg_lvl = lvl.token_probs_full(
                    t[None, :], p_lvl, pg_lvl, u_emb, self.members_by_group, self.unigram,
                    groups=self.groups, group_log_pu=g_log_pu,
                    group_pu=getattr(self, 'group_pu', None),
                    grp_order=getattr(self, '_grp_order', None),
                    grp_cuts=getattr(self, '_grp_cuts', None),
                    grp_nonempty=getattr(self, '_grp_nonempty', None),
                )
                p_shown = self._apply_lexical_single(p_lvl[0], cur.prev3, cur.prev2, cur.prev1, history=cur.hist) if i == len(self.levels) - 1 else p_lvl[0]
                lp_after = math.log(max(float(p_shown[tok]), 1e-300))
                top_preds = np.argsort(-p_shown)[:top]
                says = [(words_tok := (decode([int(ti)]) if decode else str(int(ti))), float(p_shown[int(ti)]))
                        for ti in top_preds]
                top_k = np.argsort(-t)[:min(2, len(t))]
                k_best = int(top_k[0])
                t_col = full_memberships[i][:, k_best]
                held_idx = [int(j) for j in np.argsort(-t_col)[:4] if t_col[j] >= 0.05]
                held = [(j, float(t_col[j])) for j in held_idx]
                levels_info.append(dict(
                    level=i + 1,
                    says=says,
                    effect=float(lp_after - lp_before),
                    concepts=[dict(id=f'{i + 1}.1.{int(k) + 1}', membership=float(t[k])) for k in top_k],
                    lit=[dict(id=f'{i + 1}.1.{k_best + 1}', membership=float(t[k_best]), held=held, looked=looked)],
                ))
                x_cur, _ = lvl.residual(x_cur, t=t[None, :])
            steps.append(dict(position=pos, token=words[pos], logp=lp, memory=mem, levels=levels_info))
            if tok == self.eos:
                doc_start = pos + 1
                cache_positions = []
                cur = UnifiedCursor(self)
            else:
                cur.observe(tok, remember=False)
        return dict(words=words, prompt_length=len(prompt), steps=steps)

    def concepts(self):
        return [lvl.k for lvl in self.levels]

    def context_tokens(self):
        return self.max_context if self.levels else 0

    def nbytes(self):
        total = 512 + self.unigram.nbytes + self.groups.nbytes + np.asarray(self.tail, np.int64).nbytes
        if self.encoder is not None:
            total += self.encoder.embeddings.nbytes + self.encoder.root_mean.nbytes + self.encoder.root_std.nbytes
            if self.encoder.token_gates is not None:
                total += self.encoder.token_gates.nbytes
        for lvl in self.levels:
            total += (lvl.C.nbytes + lvl.Ux.nbytes + lvl.Qx.nbytes + lvl.Uy.nbytes + lvl.Qy.nbytes
                      + lvl.Ng.nbytes + lvl.root_vx.nbytes + lvl.root_vy.nbytes + 56)
            if lvl.exact_token_table and lvl.Nv is not None:
                total += lvl.Nv.nbytes
            elif len(lvl.Sv_tot) == lvl.k:
                total += lvl.Sv_idx.nbytes + lvl.Sv_val.nbytes + lvl.Sv_tot.nbytes + lvl.Sv_dist.nbytes
        for lx in self.lex_layers:
            total += lx.keys.nbytes + lx.tot.nbytes + lx.dist.nbytes + lx.f_idx.nbytes + lx.f_val.nbytes + 24
        total += self._ctx_nbytes()
        return int(total)

    def arrays(self):
        self._sync_receptive_attrs()
        cfg = dict(
            version=VERSION,
            vocabulary=self.vocabulary,
            eos=self.eos,
            embed_dim=self.embed_dim,
            lags=self.lags,
            lag_offsets=list(self.lag_offsets),
            decays=list(self.decays),
            receptive_growth=self.receptive_growth,
            episodic_mode=getattr(self, '_episodic_mode', 'associative'),
            start_concepts=self.start_concepts,
            max_concepts=self.max_concepts,
            max_levels=self.max_levels,
            target_weight=self.target_weight,
            use_cache=self.use_cache,
            cache_temp=self.cache_temp,
            cache_sentinel=self.cache_sentinel,
            cache_mix=self.cache_mix,
            inv_scale=self.inv_scale,
            lex_mix=self.lex_mix,
            n_lex=len(self.lex_layers),
            n_ctx=len(self.ctx_orders),
            unigram_mass=self.unigram_mass,
            tokens_trained=self.tokens_trained,
            tokens=self.tokens,
            budget_bytes=self.budget_bytes,
            max_context=self.max_context,
            growth=self.growth,
            limits=self.limits,
            n_levels=len(self.levels),
            context_features=self.context_features,
            feature_tokens=self.feature_tokens,
            feature_ngrams=self.feature_ngrams,
            feature_segments=self.feature_segments,
            feature_spec=self.feature_spec,
        )
        data = {
            'unified_lm.config': np.frombuffer(json.dumps(cfg).encode('utf-8'), np.uint8),
            'unified_lm.unigram': self.unigram,
            'unified_lm.groups': self.groups,
            'unified_lm.tail': np.asarray(self.tail, np.int64),
        }
        if self.encoder is not None:
            data['unified_lm.embeddings'] = self.encoder.embeddings
            data['unified_lm.root_mean'] = self.encoder.root_mean
            data['unified_lm.root_std'] = self.encoder.root_std
            if self.encoder.token_gates is not None:
                data['unified_lm.token_gates'] = self.encoder.token_gates
        for idx, lvl in enumerate(self.levels):
            data.update(lvl.to_arrays(f'unified_lm.level.{idx}.'))
        for idx, lx in enumerate(self.lex_layers):
            data.update(lx.to_arrays(f'unified_lm.lex.{idx}.'))
        for idx, mem in enumerate(self.ctx_orders):
            data.update(mem.to_arrays(f'unified_lm.ctx.{idx}.'))
        return data

    @classmethod
    def from_arrays(cls, data, budget_bytes=None):
        cfg = json.loads(bytes(np.asarray(data['unified_lm.config'], np.uint8)).decode('utf-8'))
        ver = int(cfg['version'])
        if ver not in (1, 2, 3, VERSION):
            raise ValueError('Versione del checkpoint UnifiedConceptLM sconosciuta.')
        legacy_ver = ver <= 3
        saved_lag_offs = cfg.get('lag_offsets')
        receptive_growth = bool(cfg.get('receptive_growth', False if legacy_ver else cfg.get('growth', True)))
        model = cls(
            vocabulary=cfg['vocabulary'],
            eos=cfg['eos'],
            embed_dim=cfg['embed_dim'],
            lags=cfg['lags'] if saved_lag_offs is None else None,
            decays=cfg['decays'],
            start_concepts=cfg['start_concepts'],
            max_concepts=cfg['max_concepts'],
            max_levels=cfg['max_levels'],
            target_weight=cfg['target_weight'],
            use_cache=cfg['use_cache'],
            budget_bytes=budget_bytes or cfg.get('budget_bytes', 0),
            max_context=cfg.get('max_context', 512),
            growth=cfg.get('growth', True),
            limits=cfg.get('limits'),
            lag_offsets=saved_lag_offs,
            receptive_growth=receptive_growth,
            context_features=bool(cfg.get('context_features', False)),
            feature_tokens=int(cfg.get('feature_tokens', 128)),
            feature_ngrams=int(cfg.get('feature_ngrams', 64)),
            feature_segments=int(cfg.get('feature_segments', 16)),
        )
        model._episodic_mode = cfg.get('episodic_mode', 'legacy_ctx' if legacy_ver else 'associative')
        model.cache_temp = float(cfg['cache_temp'])
        model.cache_sentinel = float(cfg['cache_sentinel'])
        model.cache_mix = float(cfg.get('cache_mix', 0.0))
        model.inv_scale = float(cfg.get('inv_scale', 0.0))
        model.lex_mix = float(cfg.get('lex_mix', 0.0))
        model.tokens_trained = int(cfg['tokens_trained'])
        model.tokens = int(cfg.get('tokens', model.tokens_trained))
        model.unigram_mass = float(cfg.get('unigram_mass', max(model.tokens_trained, 1)))
        if 'unified_lm.tail' in data:
            model.tail = np.asarray(data['unified_lm.tail'], np.int64).copy()
        model.unigram = np.asarray(data['unified_lm.unigram'], np.float64).copy()
        model._set_groups(np.asarray(data['unified_lm.groups'], np.int64).copy())
        model.feature_spec = cfg.get('feature_spec')
        model._build_feature_encoder(model.feature_spec)
        if 'unified_lm.embeddings' in data:
            gates = np.asarray(data['unified_lm.token_gates'], np.float32).copy() if 'unified_lm.token_gates' in data else None
            model.encoder = ContextEncoder(
                np.asarray(data['unified_lm.embeddings'], np.float32).copy(),
                lags=cfg['lags'] if saved_lag_offs is None else 1,
                decays=cfg['decays'],
                root_mean=np.asarray(data['unified_lm.root_mean'], np.float32).copy(),
                root_std=np.asarray(data['unified_lm.root_std'], np.float32).copy(),
                token_gates=gates,
                lag_offsets=saved_lag_offs,
                legacy_ema_gate=legacy_ver or not receptive_growth,
            )
            model._sync_receptive_attrs()
            n_groups = len(model.members_by_group)
            model.levels = [
                ConceptLevel.from_arrays(
                    data, f'unified_lm.level.{idx}.', model.encoder.dim + model.feature_dim, model.embed_dim, n_groups, model.vocabulary,
                    fallback_inv_scale=model.inv_scale,
                )
                for idx in range(int(cfg['n_levels']))
            ]
            n_lex = int(cfg.get('n_lex', 0))
            if n_lex > 0:
                model.lex_layers = [
                    LexicalConceptLayer.from_arrays(data, f'unified_lm.lex.{idx}.')
                    for idx in range(n_lex)
                    if f'unified_lm.lex.{idx}.meta' in data
                ]
            n_ctx = int(cfg.get('n_ctx', 0))
            model.ctx_orders = [
                ContextOrderMemory.from_arrays(data, f'unified_lm.ctx.{idx}.', model.vocabulary)
                for idx in range(n_ctx)
                if f'unified_lm.ctx.{idx}.meta' in data
            ]
            if model.levels:
                model.model = SimpleNamespace(net=model, tables={})
        return model
