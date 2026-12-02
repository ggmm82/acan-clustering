"""Unified Concept Language Model: the tabular concept algebra over a multi-scale continuous text context.

Unifies the tabular core (acan/core/concepts.py, acan/core/conditional.py) and generative
language pipeline in pure NumPy, replacing the parallel Transformer QKV shortcut, raw n-gram
lookup bloat, and global K -> 2K doubling races:

1. Multi-scale causal context encoder (``ContextEncoder``): maps each position t to a fixed-width
   continuous tabular row x_t combining exact-lag token embeddings (local syntactic order active
   from Layer 0) and surprise-weighted multi-scale causal EMAs (phrase, sentence, and document/turn
   semantic scales that preserve question content across dialogue markers).
2. Target-weighted Natural-EM (``ConceptLevel``): maintains additive sufficient statistics over
   BOTH context x_t and next token y_t (C, Ux, Qx, Uy, Qy, Ng, plus Nv for V <= 4096 or compact
   top-B sparse followers Sv for V > 4096), updated exclusively via ``natural_em_step`` /
   ``natural_em_parameters`` from ``concept_algebra``. Training routes jointly on (x_t, y_t);
   inference marginalizes y_t analytically with view-balanced Gaussian log-likelihoods.
3. Hierarchical calibrated readout + episodic sentinel cache: chains residualized levels via
   ``categorical_reading`` and calibrated continuous log-bilinear target projections (preserving
   prior token probabilities across all residual levels for any vocabulary size) and mixes with a
   pure-NumPy episodic document cache (``remember=False`` during autoregressive generation).
4. Selective local morphogenesis: splits high-loss concepts across any level along their principal
   joint context-target axis while conserving historical corpus mass (never wiping out prior queue
   pieces), merges redundant concepts by exact statistic summation, and grows residual depth
   whenever held-out NLL improves by > 1 SE.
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

VERSION = 3
EPS = 1e-12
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
    """Multi-scale causal context encoder mapping token sequences to fixed-width tabular rows."""

    def __init__(self, embeddings, lags=3, decays=(0.5, 0.85, 0.98), root_mean=None, root_std=None, token_gates=None):
        self.embeddings = np.asarray(embeddings, np.float32)
        self.lags = max(1, int(lags))
        self.decays = tuple(float(d) for d in decays)
        self.embed_dim = int(self.embeddings.shape[1])
        self.dim = (self.lags + len(self.decays)) * self.embed_dim
        self.root_mean = np.zeros(self.dim, np.float32) if root_mean is None else np.asarray(root_mean, np.float32)
        self.root_std = np.ones(self.dim, np.float32) if root_std is None else np.asarray(root_std, np.float32)
        self.token_gates = None if token_gates is None else np.asarray(token_gates, np.float32)
        norms = np.maximum(np.linalg.norm(self.embeddings.astype(np.float64), axis=1, keepdims=True), 1e-6)
        self.unit_embeddings = (self.embeddings.astype(np.float64) / norms)

    def encode_document(self, ids, normalize=True):
        ids = np.asarray(ids, np.int64)
        T = len(ids)
        if T == 0:
            return np.zeros((0, self.dim), np.float32)
        e = self.embeddings[ids]
        cols = []
        for lag in range(self.lags):
            if lag == 0:
                cols.append(e)
            else:
                shifted = np.zeros_like(e)
                if lag < T:
                    shifted[lag:] = e[:-lag]
                cols.append(shifted)
        gates_seq = self.token_gates[ids] if self.token_gates is not None else None
        one = np.float32(1.0)
        for lam in self.decays:
            ema = np.empty_like(e)
            alpha = np.float32(1.0 - lam)
            state = np.zeros(self.embed_dim, np.float32)
            if gates_seq is not None and lam >= 0.7:
                g_arr = alpha * gates_seq
                for t in range(T):
                    gt = g_arr[t]
                    state = (one - gt) * state + gt * e[t]
                    ema[t] = state
            else:
                lam_f = np.float32(lam)
                for t in range(T):
                    state = lam_f * state + alpha * e[t]
                    ema[t] = state
            cols.append(ema)
        raw = np.concatenate(cols, axis=1)
        if not normalize:
            return raw
        return (raw - self.root_mean) / self.root_std

    def fit_normalization(self, docs):
        chunks = [self.encode_document(doc[:-1], normalize=False) for doc in docs if len(doc) >= 2]
        if not chunks:
            return
        all_x = np.concatenate(chunks, axis=0)
        self.root_mean = all_x.mean(axis=0).astype(np.float32)
        self.root_std = np.maximum(all_x.std(axis=0), 1e-2).astype(np.float32)

    def initial_state(self):
        return (
            [np.zeros(self.embed_dim, np.float32) for _ in range(max(0, self.lags - 1))],
            [np.zeros(self.embed_dim, np.float32) for _ in self.decays],
        )

    def step(self, token, state):
        token = int(token)
        recent, emas = state
        e_t = self.embeddings[token]
        lag_cols = [e_t] + list(reversed(recent)) if self.lags > 1 else [e_t]
        one = np.float32(1.0)
        tg = self.token_gates[token] if self.token_gates is not None else one
        new_emas = []
        for lam, prev in zip(self.decays, emas):
            if self.token_gates is not None and lam >= 0.7:
                gt = np.float32(1.0 - lam) * tg
                new_emas.append((one - gt) * prev + gt * e_t)
            else:
                new_emas.append(np.float32(lam) * prev + np.float32(1.0 - lam) * e_t)
        raw = np.concatenate(lag_cols + new_emas, axis=0)
        x_t = (raw - self.root_mean) / self.root_std
        new_recent = (recent + [e_t])[-(self.lags - 1):] if self.lags > 1 else []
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
                    hist_rem_scale = max(float(self.Sv_tot[idx]) - w_tot, 0.0) / max(float(self.Sv_tot[idx]), 1e-9)
                    sv_u_pair = (hist_rem_scale * r0_u * hist_u + emp0_u,
                                 hist_rem_scale * (1.0 - r0_u) * hist_u + emp1_u)
                    sv_tot_base = max(parent_c, float(self.Sv_tot[idx]))
                    sv_dist_base = max(float(len(union_t)), float(self.Sv_dist[idx]))
                else:
                    union_t = ut_s.astype(np.int64)
                    scale_0 = (parent_c * f0) / max(w0_sum, 1e-9)
                    scale_1 = (parent_c * f1) / max(w1_sum, 1e-9)
                    sv_u_pair = (sv0_emp * scale_0, sv1_emp * scale_1)
                    sv_tot_base = parent_c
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
                if has_hist:
                    hist_ng_scale = max(float(self.Ng[idx].sum()) - w_tot, 0.0) / max(float(self.Ng[idx].sum()), 1e-9)
                    ng_child = hist_ng_scale * r_g_pair[child_i] * self.Ng[idx] + ng_emp
                else:
                    ng_child = ng_emp * (c_child / wp_sum)
                new_Ng.append(ng_child)

                if self.exact_token_table:
                    nv_emp = nv_emp_pair[child_i]
                    if has_hist and self.Nv is not None:
                        hist_nv_scale = max(float(self.Nv[idx].sum()) - w_tot, 0.0) / max(float(self.Nv[idx].sum()), 1e-9)
                        nv_child = hist_nv_scale * r_v_pair[child_i] * self.Nv[idx] + nv_emp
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
                    new_Sv_tot.append(max(sv_tot_base * frac, float(uvals.sum())))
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
    """Streaming token-by-token cursor with exact parity against bulk evaluation."""

    def __init__(self, model, ids=()):
        self.model = model
        self.enc_state = model.encoder.initial_state()
        self.state_x = None
        self.prev1 = -1
        self.prev2 = -1
        self.keys = []
        self.after = []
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
        other.keys = [k.copy() for k in self.keys]
        other.after = list(self.after)
        return other

    def observe(self, token, remember=True):
        token = int(token)
        if remember and self.model.use_cache and self.state_x is not None and self.model._pair_cacheable(self.prev1, token):
            norm = max(float(np.linalg.norm(self.state_x)), 1e-12)
            self.keys.append((self.state_x / norm).astype(np.float32))
            self.after.append(token)
        self.prev2 = self.prev1
        self.prev1 = token
        self.state_x, self.enc_state = self.model.encoder.step(token, self.enc_state)

    def distribution(self):
        if self.state_x is None:
            return self.model.unigram.copy()
        p = self.model.probabilities_from_context(self.state_x[None, :])[0]
        p = self.model._apply_lexical_single(p, self.prev2, self.prev1)
        if self.model.use_cache and self.keys:
            p = self.model._apply_cache_single(p, self.state_x, self.keys, self.after)
        return p


class UnifiedConceptLM:
    """Pure-NumPy unified concept language model with full queue, introspection, and export support."""

    @staticmethod
    def _clean_limits(limits):
        raw = limits or {}
        return {k: max(0, int(raw.get(k) or 0)) for k in ('max_dim', 'max_layers', 'max_heads', 'max_concepts')}

    def __init__(self, vocabulary, eos=0, embed_dim=16, lags=3, decays=(0.5, 0.85, 0.98),
                 start_concepts=4, max_concepts=0, max_levels=0, target_weight=2.0,
                 use_cache=True, seed=0, budget_bytes=0, max_context=512, growth=True, limits=None):
        self.vocabulary = int(vocabulary)
        self.eos = int(eos)
        self.embed_dim = int(embed_dim)
        self.lags = int(lags)
        self.decays = tuple(float(d) for d in decays)
        self.start_concepts = max(2, int(start_concepts))
        self.max_concepts = max(0, int(max_concepts))   # 0 = data-driven (bounded only by budget_bytes & 1-SE)
        self.max_levels = max(0, int(max_levels))       # 0 = data-driven (bounded only by budget_bytes & 1-SE)
        self.target_weight = float(target_weight)
        self.use_cache = bool(use_cache)
        self.seed = int(seed)

        # Queue / app compatibility attributes
        self.budget_bytes = int(budget_bytes or 0)
        self.max_context = int(max_context)
        self.growth = bool(growth)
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
        self.lex_mix = 0.0
        self.cache_temp = 6.0
        self.cache_sentinel = 1e6
        self.inv_scale = 1.0
        self.tokens_trained = 0
        self._calibrated_tokens = -1
        self._layer_cooldown = 0
        self.growth_history: list[dict] = []
        self.model = None  # populated with SimpleNamespace(net=self, tables={}) once initialized

    def __copy__(self):
        other = UnifiedConceptLM.__new__(UnifiedConceptLM)
        other.__dict__.update(self.__dict__)
        other.limits = dict(self.limits)
        other.tail = self.tail.copy()
        other.trace = list(self.trace)
        other.races = list(self.races)
        other.growth_history = list(self.growth_history)
        other.unigram = self.unigram.copy()
        other.group_prior = self.group_prior.copy()
        if hasattr(self, 'group_log_pu'):
            other.group_log_pu = self.group_log_pu.copy()
        for attr in ('group_pu', '_grp_order', '_grp_cuts', '_grp_nonempty', 'cache_mask'):
            if hasattr(self, attr):
                setattr(other, attr, getattr(self, attr).copy())
        other.levels = [lvl.clone() for lvl in self.levels]
        other.lex_layers = [lx.clone() for lx in self.lex_layers]
        if self.model is not None:
            other.model = SimpleNamespace(net=other, tables=dict(getattr(self.model, 'tables', {})))
        return other

    @classmethod
    def for_queue(cls, vocabulary, eos, budget, max_context=512, growth=True, limits=None, start=None, seed=0):
        """Factory matching ``concept_trainer.run_training``: fully data-driven (no forced min/max)."""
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
            vocabulary=vocabulary, eos=eos, embed_dim=embed_dim, lags=3, decays=(0.5, 0.85, 0.98),
            start_concepts=start_k, max_concepts=max_k, max_levels=max_l, target_weight=2.0,
            use_cache=True, seed=seed, budget_bytes=budget, max_context=max_context, growth=growth, limits=clean,
        )

    @property
    def config(self):
        return dict(
            architecture='unified-concepts',
            dim=self.encoder.dim if self.encoder is not None else (self.lags + len(self.decays)) * self.embed_dim,
            embed_dim=self.embed_dim,
            lags=self.lags,
            decays=list(self.decays),
            layers=len(self.levels),
            heads=1,
            concepts=[lvl.k for lvl in self.levels],
            vocabulary=self.vocabulary,
            grouped=True,
            sentinel=self.use_cache,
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

    def _ensure_lex_layers(self):
        if self.vocabulary <= 4096 or self.lex_layers:
            return
        if self.budget_bytes > 0:
            cap1 = min(32768, max(2048, self.budget_bytes // 16384))
            cap2 = min(98304, max(4096, self.budget_bytes // 8192))
        else:
            cap1, cap2 = 32768, 98304
        self.lex_layers = [
            LexicalConceptLayer(max_contexts=cap1, top_m=24, kappa=2.0),
            LexicalConceptLayer(max_contexts=cap2, top_m=12, kappa=2.0),
        ]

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
        v2 = (np.arange(T) >= 1) & (prev1 != self.eos)
        p2_safe = np.maximum(prev2, 0)
        k2 = ((p2_safe.astype(np.uint64) + np.uint64(1)) << np.uint64(20)) | k1
        s2 = 0.5 * s1 + 0.5 * gates[p2_safe].astype(np.float64)
        return (k1, v1, s1), (k2, v2, s2)

    def _update_lexical_docs(self, docs):
        if self.vocabulary <= 4096 or not docs or self.encoder is None:
            return
        self._ensure_lex_layers()
        gates = self.encoder.token_gates if self.encoder.token_gates is not None else np.ones(self.vocabulary, np.float32)
        k1_all, y1_all, k2_all, y2_all = [], [], [], []
        for doc in docs:
            doc = np.asarray(doc, np.int64)
            if len(doc) < 2:
                continue
            y = doc[1:]
            (k1, v1, _), (k2, v2, _) = self._doc_lex_keys_and_saliences(doc)
            if np.any(v1):
                k1_all.append(k1[v1])
                y1_all.append(y[v1])
            if np.any(v2):
                k2_all.append(k2[v2])
                y2_all.append(y[v2])
        if k1_all:
            self.lex_layers[0].update(
                np.concatenate(k1_all),
                np.concatenate(y1_all),
                salience_fn=lambda uk: np.clip(gates[np.minimum(uk.astype(np.int64), len(gates) - 1)], 0.08, 1.0),
            )
        if k2_all:
            def _sal2(uk):
                p1 = np.minimum((uk & np.uint64(0xFFFFF)).astype(np.int64), len(gates) - 1)
                p2 = np.clip((uk >> np.uint64(20)).astype(np.int64) - 1, 0, len(gates) - 1)
                return np.clip(0.5 * gates[p1] + 0.5 * gates[p2], 0.08, 1.0)
            self.lex_layers[1].update(np.concatenate(k2_all), np.concatenate(y2_all), salience_fn=_sal2)

    def _apply_lexical_single(self, base_p, prev2, prev1):
        if not self.lex_layers or self.lex_mix <= 0.0 or prev1 < 0 or prev1 == self.eos:
            return base_p
        gates = self.encoder.token_gates if (self.encoder is not None and self.encoder.token_gates is not None) else None
        g1 = float(gates[prev1]) if gates is not None else 1.0
        p_cur = self.lex_layers[0].apply_single(np.uint64(prev1), g1, base_p)
        if len(self.lex_layers) > 1 and prev2 >= 0:
            g2 = 0.5 * g1 + 0.5 * (float(gates[prev2]) if gates is not None else 1.0)
            k2 = ((np.uint64(prev2) + np.uint64(1)) << np.uint64(20)) | np.uint64(prev1)
            p_cur = self.lex_layers[1].apply_single(k2, g2, p_cur)
        return p_cur if self.lex_mix >= 1.0 else ((1.0 - self.lex_mix) * base_p + self.lex_mix * p_cur)

    def _apply_lexical_targets(self, doc, base_p, eta_override=None, kp1=None, kp2=None):
        eta = self.lex_mix if eta_override is None else float(eta_override)
        if not self.lex_layers or eta <= 0.0 or not len(base_p):
            return base_p
        y = np.asarray(doc[1:], np.int64)
        (k1, v1, s1), (k2, v2, s2) = self._doc_lex_keys_and_saliences(doc)
        p_cur = self.lex_layers[0].apply_targets(k1, v1, y, s1, base_p, kappa=kp1)
        if len(self.lex_layers) > 1:
            p_cur = self.lex_layers[1].apply_targets(k2, v2, y, s2, p_cur, kappa=kp2)
        return p_cur if eta >= 1.0 else ((1.0 - eta) * base_p + eta * p_cur)

    def _prepare_lex_val(self, val_docs):
        if not val_docs or self.encoder is None:
            return []
        ctx = []
        for doc in val_docs[:24]:
            doc = np.asarray(doc, np.int64)
            if len(doc) < 2:
                continue
            x = self.encoder.encode_document(doc[:-1], normalize=True)
            (k1, v1, s1), (k2, v2, s2) = self._doc_lex_keys_and_saliences(doc)
            ctx.append((doc[1:], x, k1, v1, s1, k2, v2, s2))
        return ctx

    def _calibrate_lex(self, val_docs, prepared_ctx=None):
        if not self.lex_layers or (not val_docs and not prepared_ctx) or self.encoder is None or not self.levels:
            return
        if not any(len(lx.keys) > 0 for lx in self.lex_layers):
            self.lex_mix = 0.0
            return
        ctx = prepared_ctx if prepared_ctx is not None else self._prepare_lex_val(val_docs)
        if not ctx:
            return
        prepared = [(y, self.target_probs_context(x, y), k1, v1, s1, k2, v2, s2)
                    for y, x, k1, v1, s1, k2, v2, s2 in ctx]

        base_nll = float(-np.log(np.maximum(np.concatenate([it[1] for it in prepared]), 1e-300)).mean())
        kp_grid = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)

        best_kp1, best_nll1 = self.lex_layers[0].kappa, float('inf')
        for kp1 in kp_grid:
            ps = [self.lex_layers[0].apply_targets(k1, v1, y, s1, bp, kappa=kp1)
                  for y, bp, k1, v1, s1, _, _, _ in prepared]
            nll = float(-np.log(np.maximum(np.concatenate(ps), 1e-300)).mean())
            if nll < best_nll1:
                best_nll1, best_kp1 = nll, float(kp1)
        self.lex_layers[0].kappa = best_kp1

        p1_list = [self.lex_layers[0].apply_targets(k1, v1, y, s1, bp, kappa=best_kp1)
                   for y, bp, k1, v1, s1, _, _, _ in prepared]
        if len(self.lex_layers) > 1 and len(self.lex_layers[1].keys) > 0:
            best_kp2, best_nll2 = self.lex_layers[1].kappa, float('inf')
            for kp2 in kp_grid:
                ps = [self.lex_layers[1].apply_targets(k2, v2, y, s2, p1, kappa=kp2)
                      for p1, (y, _, _, _, _, k2, v2, s2) in zip(p1_list, prepared)]
                nll = float(-np.log(np.maximum(np.concatenate(ps), 1e-300)).mean())
                if nll < best_nll2:
                    best_nll2, best_kp2 = nll, float(kp2)
            self.lex_layers[1].kappa = best_kp2
            p2_cat = np.concatenate([self.lex_layers[1].apply_targets(k2, v2, y, s2, p1, kappa=best_kp2)
                                     for p1, (y, _, _, _, _, k2, v2, s2) in zip(p1_list, prepared)])
        else:
            p2_cat = np.concatenate(p1_list)

        bp_cat = np.concatenate([it[1] for it in prepared])
        best_eta, best_mix_nll = 0.0, base_nll
        for eta in (0.0, 0.2, 0.4, 0.6, 0.75, 0.85):
            cand = bp_cat if eta <= 0.0 else (p2_cat if eta >= 1.0 else ((1.0 - eta) * bp_cat + eta * p2_cat))
            nll = float(-np.log(np.maximum(cand, 1e-300)).mean())
            if nll < best_mix_nll - 1e-6:
                best_mix_nll, best_eta = nll, float(eta)
        self.lex_mix = best_eta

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

    def _encode_pairs(self, docs, check=None):
        xs, y_toks = [], []
        for i, doc in enumerate(docs):
            if check is not None and (i & 63) == 0:
                check()
            if len(doc) < 2:
                continue
            xs.append(self.encoder.encode_document(doc[:-1], normalize=True))
            y_toks.append(doc[1:])
        if not xs:
            return np.zeros((0, self.encoder.dim), np.float32), np.zeros(0, np.int64)
        return np.concatenate(xs, axis=0), np.concatenate(y_toks, axis=0)

    def _fit_token_space(self, train_ids):
        emb, unigram, groups = build_token_space(train_ids, self.vocabulary, self.embed_dim, eos=self.eos)
        self.unigram = unigram
        self.unigram_mass = float(len(train_ids))
        self._set_groups(groups)
        gates = _token_salience_gates(unigram, eos=self.eos)
        self.encoder = ContextEncoder(emb, lags=self.lags, decays=self.decays, token_gates=gates)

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

    def _prepare_cache_val(self, val_docs):
        if not self.use_cache or not val_docs or self.encoder is None:
            return []
        ctx = []
        for doc in val_docs[:16]:
            doc = np.asarray(doc, np.int64)
            if len(doc) < 3:
                continue
            x = self.encoder.encode_document(doc[:-1], normalize=True)
            nxt = doc[1:]
            T = len(nxt)
            norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
            xn = x / norms
            v_src = self._doc_cache_valid_src(doc)
            earlier = np.tril(np.ones((T, T), dtype=bool), -1) & np.asarray(v_src, dtype=bool)[None, :]
            dots = xn @ xn.T
            same = nxt[None, :] == nxt[:, None]
            ctx.append((doc, x, nxt, dots, earlier, same))
        return ctx

    def _calibrate_cache(self, val_docs, prepared_ctx=None):
        if not self.use_cache or (not val_docs and not prepared_ctx) or self.encoder is None or not self.levels:
            return
        ctx = prepared_ctx if prepared_ctx is not None else self._prepare_cache_val(val_docs)
        if not ctx:
            return
        eval_docs = []
        for doc, x, nxt, dots, earlier, same in ctx:
            bp = self._apply_lexical_targets(doc, self.target_probs_context(x, nxt))
            eval_docs.append((bp, dots, earlier, same))
        best_nll = float(-np.log(np.maximum(np.concatenate([bp for bp, _, _, _ in eval_docs]), 1e-300)).mean())
        best_pair = (self.cache_temp, 1e6)
        for temp in (4.0, 8.0, 12.0):
            scaled_list = [np.where(earlier, dots * temp, -np.inf) for _, dots, earlier, _ in eval_docs]
            max_list = [sc.max(axis=1) for sc in scaled_list]
            for sent in (4.0, 6.0, 8.0, 10.0, 14.0):
                losses = []
                for (bp, _, earlier, same), sc, mx in zip(eval_docs, scaled_list, max_list):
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
        """Precompute validation context encodings matching ``logp(piece, np.arange(1, len(piece)))`` on ``self.watch``."""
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

        cached = []
        for doc, drop_first in segments:
            if len(doc) < 2:
                continue
            x = self.encoder.encode_document(doc[:-1], normalize=True)
            nxt = doc[1:]
            T = len(nxt)
            if T >= 2:
                norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
                xn = x / norms
                v_src = self._doc_cache_valid_src(doc)
                earlier = np.tril(np.ones((T, T), dtype=bool), -1) & np.asarray(v_src, dtype=bool)[None, :]
                dots = xn @ xn.T
                same = nxt[None, :] == nxt[:, None]
            else:
                dots = earlier = same = None
            cached.append((doc, x, nxt, dots, earlier, same, drop_first))
        if not cached:
            return None

        def evaluate():
            if self.encoder is None or not self.levels:
                return float(math.log(max(self.vocabulary, 1)))
            losses = []
            for doc, x, nxt, dots, earlier, same, drop_first in cached:
                p = self._apply_lexical_targets(doc, self.target_probs_context(x, nxt))
                if self.use_cache and dots is not None:
                    scores = np.where(earlier, dots * self.cache_temp, -np.inf)
                    top = np.maximum(scores.max(axis=1), self.cache_sentinel)
                    e = np.where(earlier, np.exp(scores - top[:, None]), 0.0)
                    e0 = np.exp(self.cache_sentinel - top)
                    tot = e.sum(axis=1) + e0
                    p = (e0 / tot) * p + (e * same).sum(axis=1) / tot
                p_used = p[1:] if drop_first else p
                if len(p_used):
                    losses.append(-np.log(np.maximum(p_used, 1e-300)))
            return float(np.concatenate(losses).mean()) if losses else None

        return evaluate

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
                        if _paired_better(new_lp, base_lp):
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
                        self.encoder.dim, self.embed_dim, len(self.members_by_group), self.vocabulary,
                        target_weight=residual_tw, level_mix=0.35,
                    )
                    next_lvl.initialize(x_tr_l, y_emb_l, y_grp_l, y_tr_l, k_next, rng)
                    next_lvl.em_update(x_tr_l, y_emb_l, y_grp_l, y_tr_l, self.group_prior, step=1.0, iters=max(2, em_iters), unigram=self.unigram)
                    next_lvl.merge_redundant(cos_threshold=0.98, js_threshold=0.01)
                    self.levels.append(next_lvl)
                    self._calibrate_kappas(x_va, y_va, level_idx=len(self.levels) - 1)
                    new_lp = np.log(np.maximum(self.target_probs_context(x_va, y_va), 1e-300))
                    cand_nll = float(-new_lp.mean())
                    if _paired_better(new_lp, base_lp):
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
            self.encoder.dim, self.embed_dim, len(self.members_by_group), self.vocabulary,
            target_weight=self.target_weight, level_mix=1.0,
        )
        lvl0.initialize(x_tr, y_tr_emb, y_tr_grp, y_tr, self.start_concepts, rng)
        lvl0.em_update(x_tr, y_tr_emb, y_tr_grp, y_tr, self.group_prior, step=1.0, iters=em_iters, unigram=self.unigram)
        self.levels = [lvl0]
        self.model = SimpleNamespace(net=self, tables={})
        self._calibrate_kappas(x_va, y_va)
        if self.growth and growth_rounds > 0:
            self._run_morphogenesis(x_tr, y_tr, y_tr_emb, y_tr_grp, x_va, y_va, rng,
                                    growth_rounds=growth_rounds, split_batch=split_batch, em_iters=em_iters, em_step=1.0,
                                    first_piece=True)
        self._update_lexical_docs(fit_docs)
        self._calibrate_lex(val_docs)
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
        lexical refinement, automatic local morphogenesis, and calibrated validation smoothly from 0% to 100%."""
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

            x_m, y_m = self._encode_pairs(doc_chunks[m], check=check)
            if len(x_m):
                x_seen_parts.append(x_m)
                y_seen_parts.append(y_m)
                y_m_emb = self.encoder.embeddings[y_m].astype(np.float64)
                y_m_grp = self.groups[y_m]
                self.tokens_trained += len(y_m)

                if not self.levels:
                    lvl0 = ConceptLevel(
                        self.encoder.dim, self.embed_dim, len(self.members_by_group), self.vocabulary,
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

            self._update_lexical_docs(doc_chunks[m])

            if m == n_sub - 1 and self.levels:
                if first_piece and len(self.levels) == 1 and x_seen_parts:
                    x_all = np.concatenate(x_seen_parts, axis=0)
                    y_all = np.concatenate(y_seen_parts, axis=0)
                    self.levels[0].em_update(
                        x_all, self.encoder.embeddings[y_all].astype(np.float64), self.groups[y_all], y_all,
                        self.group_prior, step=1.0, iters=2, unigram=self.unigram,
                    )
                for lvl in self.levels:
                    lvl.merge_redundant()

            grew_m = False
            morph_notes = []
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
                grew_m, morph_notes = self._run_morphogenesis(
                    x_seen, y_seen, y_seen_emb, y_seen_grp, x_va, y_va, rng,
                    growth_rounds=rounds_m, split_batch=0, em_iters=2, em_step=rho, check=check,
                    first_piece=first_piece, watch_fn=watch_fn, started=started, piece_len=len(ids),
                    progress_span=(prev_done_toks, done_toks), sub_step=m + 1, sub_total=n_sub,
                )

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
        x = self.encoder.encode_document(doc[:-1], normalize=True)
        base_p = self._apply_lexical_targets(doc, self.target_probs_context(x, doc[1:]))
        if not self.use_cache or len(base_p) < 2:
            return base_p
        norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        v_src = self._doc_cache_valid_src(doc)
        return self._apply_cache_targets(base_p, x / norms, doc[1:], self.cache_temp, self.cache_sentinel, v_src)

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
        dim = self.encoder.dim if self.encoder is not None else (self.lags + len(self.decays)) * self.embed_dim
        emb_params = self.encoder.embeddings.size if self.encoder is not None else self.vocabulary * self.embed_dim
        layer_concept_params = sum(lvl.nparams() for lvl in self.levels) + sum(lx.nparams() for lx in self.lex_layers)
        total_params = int(emb_params + self.unigram.size + layer_concept_params)
        return dict(
            dim=int(dim),
            layers=len(self.levels),
            groups=[[1, lvl.k] for lvl in self.levels],
            parameters=total_params,
            bytes=self.nbytes(),
            layer_parameters=layer_concept_params,
            layer_concept_parameters=layer_concept_params,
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
            cur = self.encoder.encode_document(doc, normalize=True)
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
            cur = self.encoder.encode_document(doc[:-1], normalize=True)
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
        for lag in range(min(self.lags, upto_len)):
            j = upto_len - 1 - lag
            w[j] += (0.55 if lag == 0 else 0.30 / lag) * max(g_seq[j], 0.25)
        for lam in self.decays:
            alpha = 1.0 - float(lam)
            rem = 1.0
            for j in range(upto_len - 1, -1, -1):
                gt = alpha * g_seq[j] if (gates is not None and lam >= 0.7) else alpha
                w[j] += rem * gt
                rem *= (1.0 - gt)
                if rem < 1e-3:
                    break
        if len(w) > 0:
            w = w / max(float(w.sum()), 1e-12)
        picks = [int(j) for j in np.argsort(-w)[:top_n] if w[j] >= 0.03]
        return [(j, float(w[j])) for j in picks]

    def explain(self, prompt, produced, decode=None, top=3):
        """Token-by-token explanation of concept routing, per-level predictions, word links, and episodic cache."""
        if self.encoder is None or not self.levels or not len(produced):
            return []
        prompt = [int(t) for t in prompt]
        produced = [int(t) for t in produced]
        all_ids = prompt + produced
        words = [decode([t]) if decode else str(t) for t in all_ids]
        full_x = self.encoder.encode_document(np.asarray(all_ids, np.int64), normalize=True)
        full_memberships = []
        x_scan = full_x
        for lvl in self.levels:
            t_scan = lvl.route_context(x_scan)
            full_memberships.append(t_scan)
            x_scan, _ = lvl.residual(x_scan, t=t_scan)

        ends = [idx for idx, tok_id in enumerate(prompt) if tok_id == self.eos]
        doc_start = ends[-1] + 1 if ends else 0
        cache_positions = []
        cur = UnifiedCursor.__new__(UnifiedCursor)
        cur.model = self
        cur.enc_state = self.encoder.initial_state()
        cur.state_x = None
        cur.prev1 = -1
        cur.prev2 = -1
        cur.keys = []
        cur.after = []
        cur.observe(self.eos, remember=False)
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
            if self.use_cache and cur.keys:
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
                p_shown = self._apply_lexical_single(p_lvl[0], cur.prev2, cur.prev1) if i == len(self.levels) - 1 else p_lvl[0]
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
                cur.enc_state = self.encoder.initial_state()
                cur.state_x = None
                cur.prev1 = -1
                cur.prev2 = -1
                cur.keys = []
                cur.after = []
                cur.observe(self.eos, remember=False)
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
        return int(total)

    def arrays(self):
        cfg = dict(
            version=VERSION,
            vocabulary=self.vocabulary,
            eos=self.eos,
            embed_dim=self.embed_dim,
            lags=self.lags,
            decays=list(self.decays),
            start_concepts=self.start_concepts,
            max_concepts=self.max_concepts,
            max_levels=self.max_levels,
            target_weight=self.target_weight,
            use_cache=self.use_cache,
            cache_temp=self.cache_temp,
            cache_sentinel=self.cache_sentinel,
            inv_scale=self.inv_scale,
            lex_mix=self.lex_mix,
            n_lex=len(self.lex_layers),
            unigram_mass=self.unigram_mass,
            tokens_trained=self.tokens_trained,
            tokens=self.tokens,
            budget_bytes=self.budget_bytes,
            max_context=self.max_context,
            growth=self.growth,
            limits=self.limits,
            n_levels=len(self.levels),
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
        return data

    @classmethod
    def from_arrays(cls, data, budget_bytes=None):
        cfg = json.loads(bytes(np.asarray(data['unified_lm.config'], np.uint8)).decode('utf-8'))
        if int(cfg['version']) not in (1, 2, VERSION):
            raise ValueError('Versione del checkpoint UnifiedConceptLM sconosciuta.')
        model = cls(
            vocabulary=cfg['vocabulary'],
            eos=cfg['eos'],
            embed_dim=cfg['embed_dim'],
            lags=cfg['lags'],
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
        )
        model.cache_temp = float(cfg['cache_temp'])
        model.cache_sentinel = float(cfg['cache_sentinel'])
        model.inv_scale = float(cfg.get('inv_scale', 0.0))
        model.lex_mix = float(cfg.get('lex_mix', 0.0))
        model.tokens_trained = int(cfg['tokens_trained'])
        model.tokens = int(cfg.get('tokens', model.tokens_trained))
        model.unigram_mass = float(cfg.get('unigram_mass', max(model.tokens_trained, 1)))
        if 'unified_lm.tail' in data:
            model.tail = np.asarray(data['unified_lm.tail'], np.int64).copy()
        model.unigram = np.asarray(data['unified_lm.unigram'], np.float64).copy()
        model._set_groups(np.asarray(data['unified_lm.groups'], np.int64).copy())
        if 'unified_lm.embeddings' in data:
            gates = np.asarray(data['unified_lm.token_gates'], np.float32).copy() if 'unified_lm.token_gates' in data else None
            model.encoder = ContextEncoder(
                np.asarray(data['unified_lm.embeddings'], np.float32).copy(),
                lags=cfg['lags'],
                decays=cfg['decays'],
                root_mean=np.asarray(data['unified_lm.root_mean'], np.float32).copy(),
                root_std=np.asarray(data['unified_lm.root_std'], np.float32).copy(),
                token_gates=gates,
            )
            n_groups = len(model.members_by_group)
            model.levels = [
                ConceptLevel.from_arrays(
                    data, f'unified_lm.level.{idx}.', model.encoder.dim, model.embed_dim, n_groups, model.vocabulary,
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
            if model.levels:
                model.model = SimpleNamespace(net=model, tables={})
        return model
