"""Unified Concept Language Model: tabular ACAN algebra over a multi-scale continuous text context.

Unifies ACAN's tabular core (acan/core/concepts.py, acan/core/conditional.py) and generative
language pipeline in pure NumPy, replacing the parallel Transformer QKV shortcut and global
K -> 2K doubling races:

1. Multi-scale causal context encoder (``ContextEncoder``): maps each position t to a fixed-width
   continuous tabular row x_t combining exact-lag token embeddings (local syntactic order active
   from Layer 0) and multi-scale causal EMAs (phrase, sentence, and document-topic scales).
2. Target-weighted Natural-EM (``ConceptLevel``): maintains additive sufficient statistics over
   BOTH context x_t and next token y_t (C, Ux, Qx, Uy, Qy, Ng, plus Nv for the most frequent token
   types), updated exclusively via ``natural_em_step`` / ``natural_em_parameters`` from
   ``acan.concept_algebra``. A real corpus asks for a vocabulary of tens of thousands: the exact
   table is kept for the ``EXACT_TOKENS`` types that carry the text, and every other type is read
   through the group it belongs to, so the width of the table does not decide how well the model
   reads.
   Training routes jointly on (x_t, y_t); inference marginalizes y_t analytically.
3. Hierarchical calibrated readout + episodic sentinel cache: chains residualized levels via
   ``categorical_reading`` (calibrated on held-out text over ``KAPPA_GRID``) and mixes with a
   pure-NumPy episodic document cache (``remember=False`` during autoregressive generation).
4. Selective local morphogenesis: splits only high-mass, high-NLL concepts along their principal
   target-variance axis (kept only when paired held-out NLL improves by > 1 SE), merges redundant
   concepts by exact statistic summation (preventing cosine collapse), and grows residual depth
   only when it improves held-out NLL.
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

VERSION = 2
# How much of the growth history a queue keeps: a long learning reads thousands of pieces, and the page shows the
# races of the current step, not every one of them.
RACES_KEPT, GROWTH_KEPT = 64, 256
EPS = 1e-12
# How many token types keep a table of their own. The types that carry a text are few — the most frequent few
# thousand cover almost every position — and their identity is what the error is decided on: a vocabulary of
# thirty-two thousand costs the same as one of four thousand, instead of losing the table exactly where a real
# queue lives (which read every token through its group and stopped growing at one level).
EXACT_TOKENS = 4096


def _softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(e.sum(axis=axis, keepdims=True), 1e-300)


def _paired_better(new_lp, old_lp):
    """True when ``new_lp`` beats ``old_lp`` by more than one standard error of the paired gain."""
    diff = np.asarray(new_lp, np.float64) - np.asarray(old_lp, np.float64)
    if len(diff) <= 1:
        return bool(len(diff) == 1 and diff[0] > 0.0)
    se = diff.std(ddof=1) / math.sqrt(len(diff) - 1)
    return bool(diff.mean() > se + 1e-12)


def _not_worse(new_lp, old_lp):
    """True when ``new_lp`` is not worse than ``old_lp`` beyond one standard error of the paired difference.

    A hierarchy the queue asked for is kept while the text never seen does not read provably worse: demanding an
    improvement would throw away a structure that was requested and is harmless, and the graph would be a list."""
    diff = np.asarray(new_lp, np.float64) - np.asarray(old_lp, np.float64)
    if len(diff) <= 1:
        return bool(len(diff) == 1 and diff[0] >= 0.0)
    se = diff.std(ddof=1) / math.sqrt(len(diff) - 1)
    return bool(diff.mean() >= -se)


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


def _signed_eigenvectors(block):
    """Eigenvectors with the largest-magnitude component of every column positive.

    LAPACK is free to return either sign of an eigenvector, and the two differ between library
    builds: the sign of a coordinate would then depend on the machine the model was trained on.
    """
    block = np.array(block, np.float64, copy=True)
    for column in range(block.shape[1]):
        vector = block[:, column]
        pivot = int(np.argmax(np.abs(vector)))
        if vector[pivot] < 0.0:
            block[:, column] = -vector
    return block


def _subspace_basis(block):
    """Orthonormal basis of ``span(block)`` built from the coordinate axes.

    Inside a degenerate eigenspace the eigenvectors are defined up to a rotation, again chosen by
    the library. Projecting the coordinate axes onto the subspace and orthonormalizing them gives a
    basis that depends only on the subspace, hence only on the matrix.
    """
    projector = block @ block.T
    width = projector.shape[0]
    basis = []
    for column in range(width):
        vector = projector[:, column].copy()
        for _ in range(2):                                   # twice against the rounding of the first pass
            for known in basis:
                vector -= float(known @ vector) * known
        length = float(np.linalg.norm(vector))
        if length > 1e-8:
            basis.append(vector / length)
            if len(basis) == block.shape[1]:
                return np.stack(basis, axis=1)
    return _signed_eigenvectors(block)


def canonical_eigenbasis(matrix, tolerance=1e-9):
    """Eigenvalues and eigenvectors of a symmetric matrix in a canonical, build-independent frame.

    The token coordinates of ``build_token_space`` are a projection on the top eigenvectors of the
    PPMI Gram matrix: the arbitrary sign of every eigenvector and the arbitrary rotation inside a
    degenerate eigenspace would make them differ between LAPACK builds. Eigenvalues equal within
    ``tolerance`` (relative to the largest one) form one degenerate eigenspace; every eigenvector is
    returned with a fixed sign.
    """
    values, vectors = np.linalg.eigh(np.asarray(matrix, np.float64))
    values, vectors = values[::-1], vectors[:, ::-1]
    columns = []
    scale = max(float(values[0]), 1e-30) if len(values) else 1.0
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[start] - values[stop] <= tolerance * scale:
            stop += 1
        block = vectors[:, start:stop]
        columns.append(_subspace_basis(block) if stop - start > 1 else _signed_eigenvectors(block))
        start = stop
    return values, np.concatenate(columns, axis=1)


def build_token_space(sample, vocabulary, embed_dim=16, eos=None, max_groups=None):
    """Discover distributional token embeddings and semantic lexical groups via PPMI-SVD + Fisher-EM."""
    sample = np.asarray(sample, np.int64)
    counts = np.bincount(sample, minlength=vocabulary).astype(np.float64)
    freq = counts + 1.0
    unigram = freq / freq.sum()

    order = np.argsort(-counts, kind='stable')
    anchors = [int(t) for t in order if t != eos and counts[t] > 0][:min(48, vocabulary)]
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
    left_r = rank[sample[:-1]]
    sel_l = left_r >= 0
    if np.any(sel_l):
        idx_l = sample[1:][sel_l] * width + left_r[sel_l]
        cooc += np.bincount(idx_l, minlength=vocabulary * width).reshape(vocabulary, width)
    right_r = rank[sample[1:]]
    sel_r = right_r >= 0
    if np.any(sel_r):
        idx_r = sample[:-1][sel_r] * width + (k_anc + right_r[sel_r])
        cooc += np.bincount(idx_r, minlength=vocabulary * width).reshape(vocabulary, width)

    total = max(cooc.sum(), 1.0)
    denom = (cooc.sum(1, keepdims=True) + 1e-9) * (cooc.sum(0, keepdims=True) + 1e-9)
    ppmi = np.maximum(np.log((cooc * total) / denom + 1e-9), 0.0)
    ppmi /= np.maximum(np.linalg.norm(ppmi, axis=1, keepdims=True), 1e-6)
    _, evecs = canonical_eigenbasis(ppmi.T @ ppmi)
    d_take = min(embed_dim, width)
    coords = ppmi @ evecs[:, :d_take]
    if d_take < embed_dim:
        coords = np.concatenate([coords, np.zeros((vocabulary, embed_dim - d_take), np.float64)], axis=1)

    seen_idx = np.flatnonzero(counts > 0)
    # Small deterministic per-token identity basis keeps distinct tokens with identical
    # 1-step co-occurrences separable.
    id_rng = np.random.default_rng(1337)
    id_basis = id_rng.normal(0.0, 0.35, size=(vocabulary, embed_dim))
    if len(seen_idx) >= 2:
        mu = coords[seen_idx].mean(axis=0, keepdims=True)
        sd = np.maximum(coords[seen_idx].std(axis=0, keepdims=True), 1e-4)
        coords = (coords - mu) / sd
    coords = np.clip(coords + id_basis, -4.0, 4.0).astype(np.float32)

    target_g = max_groups or max(2, min(128, int(round(math.sqrt(vocabulary)))))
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

    def __init__(self, embeddings, lags=3, decays=(0.5, 0.85, 0.98), root_mean=None, root_std=None):
        self.embeddings = np.asarray(embeddings, np.float32)
        self.lags = max(1, int(lags))
        self.decays = tuple(float(d) for d in decays)
        self.embed_dim = int(self.embeddings.shape[1])
        self.dim = (self.lags + len(self.decays)) * self.embed_dim
        self.root_mean = np.zeros(self.dim, np.float32) if root_mean is None else np.asarray(root_mean, np.float32)
        self.root_std = np.ones(self.dim, np.float32) if root_std is None else np.asarray(root_std, np.float32)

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
        for lam in self.decays:
            ema = np.empty_like(e)
            alpha = np.float32(1.0 - lam)
            lam_f = np.float32(lam)
            state = np.zeros(self.embed_dim, np.float32)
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
        self.root_std = np.maximum(all_x.std(axis=0), 1e-3).astype(np.float32)

    def initial_state(self):
        return (
            [np.zeros(self.embed_dim, np.float32) for _ in range(max(0, self.lags - 1))],
            [np.zeros(self.embed_dim, np.float32) for _ in self.decays],
        )

    def step(self, token, state):
        recent, emas = state
        e_t = self.embeddings[int(token)]
        lag_cols = [e_t] + list(reversed(recent)) if self.lags > 1 else [e_t]
        new_emas = [np.float32(lam) * prev + np.float32(1.0 - lam) * e_t for lam, prev in zip(self.decays, emas)]
        raw = np.concatenate(lag_cols + new_emas, axis=0)
        x_t = (raw - self.root_mean) / self.root_std
        new_recent = (recent + [e_t])[-(self.lags - 1):] if self.lags > 1 else []
        return x_t, (new_recent, new_emas)


class ConceptLevel:
    """One hierarchical level of target-weighted Gaussian + categorical concepts."""

    def __init__(self, dim_x, dim_y, n_groups, vocabulary, kappa=1.0, group_kappa=1.0,
                 token_kappa=1.0, target_weight=1.0, exact_token_table=True):
        self.dim_x = int(dim_x)
        self.dim_y = int(dim_y)
        self.n_groups = int(n_groups)
        self.vocabulary = int(vocabulary)
        self.kappa = float(kappa)
        self.group_kappa = float(group_kappa)
        self.token_kappa = float(token_kappa)
        self.target_weight = float(target_weight)
        self.exact_token_table = bool(exact_token_table)
        # The columns of ``Nv``: the most frequent token types, chosen once by the model on the text it is given.
        # ``hot_col`` maps a token to its column and says ``-1`` for a token read through its group, so the table
        # never has to be as wide as the vocabulary.
        self.hot_ids = np.empty(0, np.int64)
        self.hot_col = np.empty(0, np.int64)
        self.hot = 0
        self._cold_cache = None          # the cold half of the table (groups, prior), rebuilt when they change

        self.C = np.zeros(0, np.float64)
        self.Ux = np.zeros((0, self.dim_x), np.float64)
        self.Qx = np.zeros((0, self.dim_x), np.float64)
        self.Uy = np.zeros((0, self.dim_y), np.float64)
        self.Qy = np.zeros((0, self.dim_y), np.float64)
        self.Ng = np.zeros((0, self.n_groups), np.float64)
        self.Nv = None if not self.exact_token_table else np.zeros((0, 0), np.float64)
        self.root_vx = np.ones(self.dim_x, np.float64)
        self.root_vy = np.ones(self.dim_y, np.float64)
        self.loss_sum = np.zeros(0, np.float64)
        self.loss_mass = np.zeros(0, np.float64)
        self._cache_params = None

    @property
    def k(self):
        return int(len(self.C))

    def use_hot(self, hot_ids, hot_col):
        """Give the level the columns of its exact table: the most frequent token types of the text.

        Every other token has no column and is read through the group it belongs to, which is what the model
        already keeps for the vocabulary: one table for what the text is made of, the groups for the rest.
        """
        self.hot_ids = np.asarray(hot_ids, np.int64)
        self.hot_col = np.asarray(hot_col, np.int64)
        self.hot = int(len(self.hot_ids))
        if not self.exact_token_table:
            return
        rows = 0 if self.Nv is None else int(self.Nv.shape[0])
        if self.Nv is None or self.Nv.shape[1] != self.hot:
            self.Nv = np.zeros((rows, self.hot), np.float64)

    def columns(self, tokens):
        """The column of every token in the exact table, ``-1`` for the types that have none."""
        tokens = np.asarray(tokens, np.int64)
        if self.hot_col.size < self.vocabulary:
            return np.full(tokens.shape, -1, np.int64)
        return self.hot_col[tokens]

    def hot_prior(self, unigram):
        """The unigram restricted to the columns of the exact table: a distribution over those columns."""
        p = np.asarray(unigram, np.float64)[self.hot_ids] if self.hot else np.zeros(0, np.float64)
        return p / max(float(p.sum()), 1e-30)

    def group_reading(self, group_prior):
        """The probabilities of the groups, read with the level above as reference."""
        dist_g = (self.Ng > 1e-6).sum(axis=1, keepdims=True)
        prior = np.asarray(group_prior, np.float64)[None, :]
        return categorical_reading(self.Ng, self.Ng.sum(axis=1, keepdims=True), dist_g, prior, self.group_kappa, np)

    def _invalidate(self):
        self._cache_params = None

    def parameters(self):
        if self._cache_params is not None:
            return self._cache_params
        c_col = self.C[:, None]
        gx, vx = centre_variance(c_col, self.Ux, self.Qx, self.root_vx[None, :], self.kappa, np)
        gy, vy = centre_variance(c_col, self.Uy, self.Qy, self.root_vy[None, :], self.kappa, np)
        vx = np.maximum(vx, 1e-3)
        vy = np.maximum(vy, 1e-3)
        pi = np.maximum(self.C, 1e-30) / max(float(self.C.sum()), 1e-30)
        self._cache_params = (np.log(pi), gx, vx, gy, vy)
        return self._cache_params

    def initialize(self, x, y_emb, y_grp, y_tok, k_init, rng):
        n = len(x)
        k_init = max(1, min(int(k_init), n))
        self.root_vx = np.maximum(x.var(axis=0), 1e-3).astype(np.float64)
        self.root_vy = np.maximum(y_emb.var(axis=0), 1e-3).astype(np.float64)
        # Subsample for k-means++ seeding when n is large to keep init O(k * min(n, 4096)).
        pool_idx = rng.choice(n, min(n, 4096), replace=False) if n > 4096 else np.arange(n)
        xp, yp = x[pool_idx], y_emb[pool_idx]
        idx = [int(rng.integers(0, len(xp)))]
        if k_init > 1:
            joint = np.concatenate([xp, yp * math.sqrt(max(self.target_weight, 0.5))], axis=1)
            d2 = ((joint - joint[idx[0]]) ** 2).sum(axis=1)
            for _ in range(1, k_init):
                total = float(d2.sum())
                pick = int(rng.integers(0, len(xp))) if total <= 1e-12 else int(rng.choice(len(xp), p=d2 / total))
                idx.append(pick)
                d2 = np.minimum(d2, ((joint - joint[pick]) ** 2).sum(axis=1))
        chosen = pool_idx[np.asarray(idx, np.int64)]
        centers_x = x[chosen]
        centers_y = y_emb[chosen]
        inv_vx = 1.0 / self.root_vx
        inv_vy = 1.0 / self.root_vy
        # Batched assignment to keep memory bounded for large pieces.
        bc = np.zeros(k_init, np.float64)
        bux = np.zeros((k_init, self.dim_x), np.float64)
        bqx = np.zeros((k_init, self.dim_x), np.float64)
        buy = np.zeros((k_init, self.dim_y), np.float64)
        bqy = np.zeros((k_init, self.dim_y), np.float64)
        bng = np.zeros((k_init, self.n_groups), np.float64)
        bnv = np.zeros((k_init, self.hot), np.float64) if self.exact_token_table and self.hot else None
        cx2 = (centers_x * centers_x * inv_vx).sum(-1)
        cy2 = (centers_y * centers_y * inv_vy).sum(-1)
        block = 4096
        for start in range(0, n, block):
            xb = np.asarray(x[start:start + block], np.float64)
            yb = np.asarray(y_emb[start:start + block], np.float64)
            dx = (xb * xb) @ inv_vx[:, None] - 2.0 * xb @ (centers_x * inv_vx).T + cx2[None, :]
            dy = (yb * yb) @ inv_vy[:, None] - 2.0 * yb @ (centers_y * inv_vy).T + cy2[None, :]
            assign = (dx + self.target_weight * dy).argmin(axis=1)
            t = np.zeros((len(xb), k_init), np.float64)
            t[np.arange(len(xb)), assign] = 1.0
            bc += t.sum(0)
            bux += t.T @ xb
            bqx += t.T @ (xb * xb)
            buy += t.T @ yb
            bqy += t.T @ (yb * yb)
            np.add.at(bng, (slice(None), y_grp[start:start + block]), t.T)
            if bnv is not None:
                cols = self.columns(y_tok[start:start + block])
                here = cols >= 0
                if np.any(here):
                    np.add.at(bnv, (slice(None), cols[here]), t[here].T)
        # Ensure every seed has positive mass.
        empty = np.flatnonzero(bc < 1.0)
        for e_k in empty:
            c_idx = int(chosen[e_k])
            bc[e_k] = 1.0
            bux[e_k] = x[c_idx]
            bqx[e_k] = x[c_idx] * x[c_idx]
            buy[e_k] = y_emb[c_idx]
            bqy[e_k] = y_emb[c_idx] * y_emb[c_idx]
            bng[e_k, y_grp[c_idx]] = 1.0
            if bnv is not None:
                col = int(self.columns([y_tok[c_idx]])[0])
                if col >= 0:
                    bnv[e_k, col] = 1.0
        self.C, self.Ux, self.Qx, self.Uy, self.Qy, self.Ng, self.Nv = bc, bux, bqx, buy, bqy, bng, bnv
        self.loss_sum = np.zeros(k_init, np.float64)
        self.loss_mass = np.zeros(k_init, np.float64)
        self._invalidate()

    def _batch_stats_chunked(self, x, y_emb, y_grp, y_tok, group_prior, unigram=None, block=4096, progress=None):
        k = self.k
        bc = np.zeros(k, np.float64)
        bux = np.zeros((k, self.dim_x), np.float64)
        bqx = np.zeros((k, self.dim_x), np.float64)
        buy = np.zeros((k, self.dim_y), np.float64)
        bqy = np.zeros((k, self.dim_y), np.float64)
        bng = np.zeros((k, self.n_groups), np.float64)
        bnv = np.zeros((k, self.hot), np.float64) if self.exact_token_table and self.hot else None
        for start in range(0, len(x), block):
            end = start + block
            xb = x[start:end]
            yb = y_emb[start:end]
            gb = y_grp[start:end]
            tb = y_tok[start:end]
            t = self.route_joint(xb, yb, gb, group_prior, y_tok=tb, unigram=unigram)
            bc += t.sum(0)
            bux += t.T @ xb
            bqx += t.T @ (xb * xb)
            buy += t.T @ yb
            bqy += t.T @ (yb * yb)
            np.add.at(bng, (slice(None), gb), t.T)
            if bnv is not None:
                cols = self.columns(tb)
                here = cols >= 0
                if np.any(here):
                    np.add.at(bnv, (slice(None), cols[here]), t[here].T)
            if progress is not None:                     # a piece of a million tokens counts for minutes
                progress(int(min(end, len(x))))
        return bc, bux, bqx, buy, bqy, bng, bnv

    def _apply_stats(self, bc, bux, bqx, buy, bqy, bng, bnv, step):
        if self.k != len(bc) or step >= 1.0:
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
        log_pi, gx, vx, _, _ = self.parameters()
        inv_vx = 1.0 / vx
        log_det = np.log(vx).sum(axis=-1)
        g2 = (gx * gx * inv_vx).sum(axis=-1)
        x64 = np.asarray(x, np.float64)
        quad = (x64 * x64) @ inv_vx.T - 2.0 * x64 @ (gx * inv_vx).T + g2[None, :]
        return _softmax(log_pi[None, :] - 0.5 * (quad + log_det[None, :]), axis=-1)

    def route_joint(self, x, y_emb, y_grp, group_prior, y_tok=None, unigram=None):
        """Target-weighted posterior membership T(z = k | x, y) during training."""
        log_pi, gx, vx, gy, vy = self.parameters()
        x64 = np.asarray(x, np.float64)
        y64 = np.asarray(y_emb, np.float64)
        inv_vx = 1.0 / vx
        quad_x = (x64 * x64) @ inv_vx.T - 2.0 * x64 @ (gx * inv_vx).T + (gx * gx * inv_vx).sum(-1)[None, :]
        ll_x = -0.5 * (quad_x + np.log(vx).sum(-1)[None, :])

        wy = self.target_weight * (self.dim_x / max(self.dim_y, 1))
        inv_vy = 1.0 / vy
        quad_y = (y64 * y64) @ inv_vy.T - 2.0 * y64 @ (gy * inv_vy).T + (gy * gy * inv_vy).sum(-1)[None, :]
        ll_y = -0.5 * (quad_y + np.log(vy).sum(-1)[None, :])

        if self.exact_token_table and self.Nv is not None and y_tok is not None and unigram is not None:
            cols = self.columns(y_tok)
            here = cols >= 0
            ll_cat = np.empty((len(y_tok), self.k), np.float64)
            if np.any(here):
                prior_hot = self.hot_prior(unigram)
                dist_v = (self.Nv > 1e-6).sum(axis=1, keepdims=True)
                p_v = categorical_reading(self.Nv, self.Nv.sum(axis=1, keepdims=True), dist_v,
                                          prior_hot[None, :], self.token_kappa, np)
                ll_cat[here] = np.log(np.maximum(p_v[:, cols[here]].T, 1e-30))
            if np.any(~here):                                   # a type with no column is read through its group
                p_g = self.group_reading(group_prior)
                ll_cat[~here] = np.log(np.maximum(p_g[:, np.asarray(y_grp)[~here]].T, 1e-30))
        else:
            p_g = self.group_reading(group_prior)
            ll_cat = np.log(np.maximum(p_g[:, y_grp].T, 1e-30))

        return _softmax(log_pi[None, :] + ll_x + wy * (0.5 * ll_y / max(self.dim_y, 1) + ll_cat), axis=-1)

    def em_update(self, x, y_emb, y_grp, y_tok, group_prior, step=1.0, iters=1, unigram=None, progress=None):
        """Run target-weighted Natural-EM iterations on a batch or piece."""
        for _ in range(iters):
            stats = self._batch_stats_chunked(x, y_emb, y_grp, y_tok, group_prior, unigram=unigram, progress=progress)
            self._apply_stats(*stats, step=step)

    def residual(self, x, t=None):
        """Standardized context residual (x - g_bar) / s_bar passed to the next level."""
        if t is None:
            t = self.route_context(x)
        _, gx, vx, _, _ = self.parameters()
        g_bar = t @ gx
        s_bar = np.sqrt(t @ vx + 1e-4)
        return ((x - g_bar) / s_bar).astype(np.float32), t

    def group_probs(self, t, prior_g):
        dist_g = (self.Ng > 1e-6).sum(axis=1, keepdims=True)
        c_g = self.Ng.sum(axis=1, keepdims=True)
        if prior_g.ndim == 1:
            p_kg = categorical_reading(self.Ng, c_g, dist_g, prior_g[None, :], self.group_kappa, np)
            return t @ p_kg
        w_k = self.group_kappa * np.maximum(dist_g[:, 0], 1.0)
        denom = c_g[:, 0] + w_k
        return t @ (self.Ng / denom[:, None]) + (t @ (w_k / denom))[:, None] * prior_g

    def _parts(self, t):
        """The reading of one level, split in the two halves that make it a distribution over the vocabulary.

        ``own`` is what the table says of the types that have a column (their counts read with the smoothing),
        ``smooth`` is the weight the level gives to the level below for every token, and ``cold_mass`` is the
        weight of the types that have no column, whose counts are read through their groups. They add up to one
        unit of probability over the whole vocabulary — ``own`` for the hot share, the two scalars for the rest —
        so a level never loses mass and never counts a token twice.
        """
        n = len(t)
        empty = np.zeros((n, 0), np.float64)
        if not (self.exact_token_table and self.Nv is not None and self.hot and len(self.Nv)):
            return empty, np.zeros(n, np.float64), np.ones(n, np.float64)
        dist_v = (self.Nv > 1e-6).sum(axis=1)
        c_hot = self.Nv.sum(axis=1)
        c_all = self.Ng.sum(axis=1)
        w = self.token_kappa * np.maximum(dist_v, 1.0)
        denom = c_all + w
        own = t @ (self.Nv / denom[:, None])
        smooth = t @ (w / denom)
        cold_mass = t @ (np.maximum(c_all - c_hot, 0.0) / denom)
        return own, smooth, cold_mass

    def _cold_support(self, members_by_group, unigram):
        """The groups with their types that have no column, and the prior of that half taken from the unigram of
        the text: the same in every call, which is what makes the bulk reading and the cursor one number."""
        key = (id(members_by_group), id(unigram))
        cached = getattr(self, '_cold_cache', None)
        if cached is not None and cached[0] == key:
            return cached[1]
        cold = self.hot_col < 0 if self.hot_col.size >= self.vocabulary else np.ones(self.vocabulary, bool)
        mem_cold = [np.asarray(mem, np.int64)[cold[np.asarray(mem, np.int64)]] for mem in members_by_group]
        prior = np.array([float(unigram[m].sum()) if len(m) else 0.0 for m in mem_cold], np.float64)
        prior = prior / max(float(prior.sum()), 1e-30)
        has_cold = np.array([len(m) > 0 for m in mem_cold], bool)
        value = (mem_cold, prior, has_cold)
        self._cold_cache = (key, value)
        return value

    def _cold_group_probs(self, t, prior_g, has_cold):
        q = self.group_probs(t, prior_g)
        q = 0.5 * (q + prior_g[None, :])
        q = np.where(has_cold[None, :], q, 0.0)
        return q / np.maximum(q.sum(axis=1, keepdims=True), 1e-30)

    def _cold_dist(self, t, y_tok, y_grp, embeddings, members_by_group, unigram, inv_scale=1.0):
        """The probability of the next token inside the group it belongs to: zero for a type the table reads, so
        the two halves of the reading never count the same token twice."""
        y_tok = np.asarray(y_tok, np.int64)
        y_grp = np.asarray(y_grp, np.int64)
        out = np.zeros(len(y_tok), np.float64)
        cold_rows = np.flatnonzero(self.columns(y_tok) < 0)   # a type the table reads is not read again here
        if not len(cold_rows):
            return out
        mem_cold, prior_g, has_cold = self._cold_support(members_by_group, unigram)
        if not np.any(has_cold):
            return out
        q = self._cold_group_probs(t, prior_g, has_cold)
        _, _, _, gy, _ = self.parameters()
        y_hat = t @ gy
        e64 = embeddings.astype(np.float64)
        e_norms = (e64 * e64).sum(axis=-1)
        for gid in np.unique(y_grp[cold_rows]):
            rows = cold_rows[y_grp[cold_rows] == gid]
            mem = mem_cold[int(gid)]
            if not len(mem):
                continue
            pu = unigram[mem]
            pu = pu / max(float(pu.sum()), 1e-30)
            logits = (y_hat[rows] @ e64[mem].T - 0.5 * e_norms[mem][None, :]) * inv_scale + np.log(np.maximum(pu, 1e-30))[None, :]
            probs = _softmax(logits, axis=1)
            out[rows] = q[rows, int(gid)] * probs[np.arange(len(rows)), np.searchsorted(mem, y_tok[rows])]
        return out

    def token_probs_full(self, t, prior_v, embeddings, groups, members_by_group, unigram, inv_scale=1.0):
        N = len(t)
        own, smooth, cold_mass = self._parts(t)
        out = smooth[:, None] * np.asarray(prior_v, np.float64)   # the level below, read by every token
        if own.shape[1]:
            out[:, self.hot_ids] += own
        mem_cold, prior_g, has_cold = self._cold_support(members_by_group, unigram)
        if np.any(has_cold):
            q = self._cold_group_probs(t, prior_g, has_cold)
            _, _, _, gy, _ = self.parameters()
            y_hat = t @ gy
            e64 = embeddings.astype(np.float64)
            e_norms = (e64 * e64).sum(axis=-1)
            for gid, mem in enumerate(mem_cold):
                if not len(mem):
                    continue
                pu = unigram[mem]
                pu = pu / max(float(pu.sum()), 1e-30)
                logits = (y_hat @ e64[mem].T - 0.5 * e_norms[mem][None, :]) * inv_scale + np.log(np.maximum(pu, 1e-30))[None, :]
                out[:, mem] += cold_mass[:, None] * q[:, gid:gid + 1] * _softmax(logits, axis=1)
        return np.maximum(out, 1e-300)

    def target_probs(self, t, y_tok, y_grp, prior_tok, embeddings, members_by_group, unigram, inv_scale=1.0):
        """The probability of the tokens that follow the contexts ``t``: the table for the types that have a
        column, the groups for the others, over the level below — the same formula as ``token_probs_full``, read
        at one position instead of over the vocabulary, so the two never disagree."""
        y_tok = np.asarray(y_tok, np.int64)
        own, smooth, cold_mass = self._parts(t)
        p = smooth * np.asarray(prior_tok, np.float64)
        if own.shape[1]:
            cols = self.columns(y_tok)
            rows = np.flatnonzero(cols >= 0)
            if len(rows):
                p[rows] += own[rows, cols[rows]]
        if np.any(cold_mass > 0):
            p += cold_mass * self._cold_dist(t, y_tok, y_grp, embeddings, members_by_group, unigram, inv_scale)
        return np.maximum(p, 1e-300)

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
        )
        other.C = self.C.copy()
        other.Ux = self.Ux.copy()
        other.Qx = self.Qx.copy()
        other.Uy = self.Uy.copy()
        other.Qy = self.Qy.copy()
        other.Ng = self.Ng.copy()
        other.Nv = None if self.Nv is None else self.Nv.copy()
        other.hot_ids = self.hot_ids.copy()
        other.hot_col = self.hot_col.copy()
        other.hot = self.hot
        other.root_vx = self.root_vx.copy()
        other.root_vy = self.root_vy.copy()
        other.loss_sum = self.loss_sum.copy()
        other.loss_mass = self.loss_mass.copy()
        return other

    def split_indices(self, indices, x, y_emb, y_grp, y_tok, group_prior, unigram=None):
        """Selectively split ONLY the listed concepts along their principal target-disagreement axis."""
        indices = [int(i) for i in indices if 0 <= int(i) < self.k]
        if not indices:
            return
        # Cap sample used for split covariance if x is huge.
        if len(x) > 16384:
            step = max(1, len(x) // 16384)
            x, y_emb, y_grp, y_tok = x[::step], y_emb[::step], y_grp[::step], y_tok[::step]
        t_joint = self.route_joint(x, y_emb, y_grp, group_prior, y_tok=y_tok, unigram=unigram)
        _, _, _, gy, _ = self.parameters()
        keep_mask = np.ones(self.k, dtype=bool)
        new_C, new_Ux, new_Qx, new_Uy, new_Qy, new_Ng = [], [], [], [], [], []
        new_Nv = [] if self.exact_token_table else None

        for idx in indices:
            w = t_joint[:, idx]
            sel = np.flatnonzero(w > 0.05)
            if len(sel) < 4:
                continue
            ys = y_emb[sel] - gy[idx]
            cov_y = (ys * w[sel, None]).T @ ys / max(float(w[sel].sum()), 1e-9)
            _, eigvecs = np.linalg.eigh(cov_y)
            proj = ys @ eigvecs[:, -1]
            med = float(np.median(proj))
            left = sel[proj <= med]
            right = sel[proj > med]
            if len(left) < 2 or len(right) < 2:
                continue
            keep_mask[idx] = False
            for part in (left, right):
                wp = w[part]
                new_C.append(float(wp.sum()))
                new_Ux.append(wp @ x[part])
                new_Qx.append(wp @ (x[part] * x[part]))
                new_Uy.append(wp @ y_emb[part])
                new_Qy.append(wp @ (y_emb[part] * y_emb[part]))
                ng_p = np.zeros(self.n_groups, np.float64)
                np.add.at(ng_p, y_grp[part], wp)
                new_Ng.append(ng_p)
                if self.exact_token_table:
                    nv_p = np.zeros(self.hot, np.float64)
                    cols = self.columns(y_tok[part])
                    here = cols >= 0
                    if np.any(here):
                        np.add.at(nv_p, cols[here], wp[here])
                    new_Nv.append(nv_p)

        if not new_C:
            return
        self.C = np.concatenate([self.C[keep_mask], np.asarray(new_C, np.float64)], axis=0)
        self.Ux = np.concatenate([self.Ux[keep_mask], np.asarray(new_Ux, np.float64)], axis=0)
        self.Qx = np.concatenate([self.Qx[keep_mask], np.asarray(new_Qx, np.float64)], axis=0)
        self.Uy = np.concatenate([self.Uy[keep_mask], np.asarray(new_Uy, np.float64)], axis=0)
        self.Qy = np.concatenate([self.Qy[keep_mask], np.asarray(new_Qy, np.float64)], axis=0)
        self.Ng = np.concatenate([self.Ng[keep_mask], np.asarray(new_Ng, np.float64)], axis=0)
        if self.exact_token_table:
            self.Nv = np.concatenate([self.Nv[keep_mask], np.asarray(new_Nv, np.float64)], axis=0)
        self.loss_sum = np.zeros(self.k, np.float64)
        self.loss_mass = np.zeros(self.k, np.float64)
        self._invalidate()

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
            pg = (self.Nv + 1e-6) / np.maximum(self.Nv.sum(axis=1, keepdims=True) + 1e-6 * max(self.hot, 1), 1e-30)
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
        self.loss_sum = np.zeros(self.k, np.float64)
        self.loss_mass = np.zeros(self.k, np.float64)
        self._invalidate()
        return len(pairs)

    def nparams(self):
        total = self.C.size + self.Ux.size + self.Qx.size + self.Uy.size + self.Qy.size + self.Ng.size
        if self.exact_token_table and self.Nv is not None:
            total += self.Nv.size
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
                self.kappa, self.group_kappa, self.token_kappa, self.target_weight, float(self.exact_token_table)
            ], np.float64),
        }
        if self.exact_token_table and self.Nv is not None:
            out[f'{prefix}Nv'] = self.Nv
            out[f'{prefix}hot'] = self.hot_ids
        return out

    @classmethod
    def from_arrays(cls, data, prefix, dim_x, dim_y, n_groups, vocabulary):
        meta = np.asarray(data[f'{prefix}meta'], np.float64)
        exact = bool(round(float(meta[4])))
        lvl = cls(dim_x, dim_y, n_groups, vocabulary, kappa=float(meta[0]),
                  group_kappa=float(meta[1]), token_kappa=float(meta[2]),
                  target_weight=float(meta[3]), exact_token_table=exact)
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
            if f'{prefix}hot' in data:
                hot_ids = np.asarray(data[f'{prefix}hot'], np.int64)
            else:                                          # a checkpoint of before: its table was the whole vocabulary
                hot_ids = np.arange(lvl.Nv.shape[1], dtype=np.int64)
            col = np.full(vocabulary, -1, np.int64)
            col[hot_ids] = np.arange(len(hot_ids), dtype=np.int64)
            lvl.use_hot(hot_ids, col)
        lvl.loss_sum = np.zeros(lvl.k, np.float64)
        lvl.loss_mass = np.zeros(lvl.k, np.float64)
        return lvl


class UnifiedCursor:
    """Streaming token-by-token cursor with exact parity against bulk evaluation."""

    def __init__(self, model, ids=()):
        self.model = model
        self.enc_state = model.encoder.initial_state()
        self.state_x = None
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
        other.keys = [k.copy() for k in self.keys]
        other.after = list(self.after)
        return other

    def observe(self, token, remember=True):
        token = int(token)
        if remember and self.model.use_cache and self.state_x is not None:
            norm = max(float(np.linalg.norm(self.state_x)), 1e-12)
            self.keys.append((self.state_x / norm).astype(np.float32))
            self.after.append(token)
        self.state_x, self.enc_state = self.model.encoder.step(token, self.enc_state)

    def distribution(self):
        if self.state_x is None:
            return self.model.unigram.copy()
        p = self.model.probabilities_from_context(self.state_x[None, :])[0]
        if self.model.use_cache and self.keys:
            p = self.model._apply_cache_single(p, self.state_x, self.keys, self.after)
        return p


class UnifiedConceptLM:
    """Pure-NumPy unified ACAN language model with full queue, introspection, and export support."""

    @staticmethod
    def _clean_limits(limits):
        raw = limits or {}
        return {k: max(0, int(raw.get(k) or 0)) for k in ('max_dim', 'max_layers', 'max_heads', 'max_concepts')}

    def __init__(self, vocabulary, eos=0, embed_dim=16, lags=3, decays=(0.5, 0.85, 0.98),
                 start_concepts=16, max_concepts=256, max_levels=3, target_weight=2.0,
                 use_cache=True, seed=0, budget_bytes=0, max_context=512, growth=True, limits=None):
        self.vocabulary = int(vocabulary)
        self.eos = int(eos)
        self.embed_dim = int(embed_dim)
        self.lags = int(lags)
        self.decays = tuple(float(d) for d in decays)
        self.start_concepts = max(2, int(start_concepts))
        self.max_concepts = max(0, int(max_concepts))     # 0: nessun tetto, la gara decide dove fermarsi
        self.max_levels = max(0, int(max_levels))         # 0: nessun tetto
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
        self.start_layers = 0      # how many levels the queue asks for at the first text (concept_start_layers)
        self.decide_on = None
        self.report = None
        self.network_done = False

        self.encoder: ContextEncoder | None = None
        self.unigram = np.full(self.vocabulary, 1.0 / self.vocabulary, np.float64)
        self.groups = np.zeros(self.vocabulary, np.int64)
        self.members_by_group = [np.arange(self.vocabulary, dtype=np.int64)]
        self.group_prior = np.ones(1, np.float64)
        self.hot_ids = np.empty(0, np.int64)   # the token types with a table of their own (see EXACT_TOKENS)
        self.hot_col = np.empty(0, np.int64)   # token -> column of that table, -1 for a type read by its group
        self.hot = 0
        self.levels: list[ConceptLevel] = []
        self.cache_temp = 6.0
        self.cache_sentinel = 8.0
        self.inv_scale = 1.0
        self.tokens_trained = 0
        self.growth_history: list[dict] = []
        self.model = None  # populated with SimpleNamespace(net=self, tables={}) once initialized

    @classmethod
    def for_queue(cls, vocabulary, eos, budget, max_context=512, growth=True, limits=None, start=None, seed=0):
        """Factory matching ``concept_trainer.run_training`` configuration options.

        The two ceilings are the ones the queue asks for, and ``0`` is none of them: a queue that names no ceiling
        grows while the held-out race keeps winning, which is what a long learning needs. What it starts from (the
        concepts of the first text) is chosen apart from the ceilings."""
        clean = cls._clean_limits(limits)
        start = dict(start or {})
        embed_dim = int(start.get('dim') or 0) or (clean['max_dim'] if 0 < clean['max_dim'] <= 32 else 16)
        embed_dim = max(4, min(embed_dim, 32))
        start_k = int(start.get('concepts') or 0) or 16
        start_l = int(start.get('layers') or 0)            # the hierarchy the queue asks for at the first text
        max_k = clean['max_concepts']                      # 0: nessun tetto
        max_l = clean['max_layers']                        # 0: nessun tetto
        if not growth:
            start_k = clean['max_concepts'] if clean['max_concepts'] > 0 else start_k
            max_k = start_k
            max_l = start_l or (clean['max_layers'] if clean['max_layers'] > 0 else 1)
            start_l = max_l
        model = cls(
            vocabulary=vocabulary, eos=eos, embed_dim=embed_dim, lags=3, decays=(0.5, 0.85, 0.98),
            start_concepts=start_k, max_concepts=max_k, max_levels=max_l, target_weight=2.0,
            use_cache=True, seed=seed, budget_bytes=budget, max_context=max_context, growth=growth, limits=clean,
        )
        model.start_layers = max(0, start_l)               # opened by the first text, before the races add more
        return model

    @property
    def config(self):
        return dict(
            architecture='unified-concepts',
            dim=self.encoder.dim if self.encoder is not None else (self.lags + len(self.decays)) * self.embed_dim,
            embed_dim=self.embed_dim,
            lags=self.lags,
            decays=list(self.decays),
            layers=len(self.levels),
            concepts=[lvl.k for lvl in self.levels],
            vocabulary=self.vocabulary,
            grouped=True,
            sentinel=self.use_cache,
        )

    @property
    def layers(self):
        return len(self.levels)

    def ceilings(self):
        """I due tetti della crescita, con ``0`` che vuol dire nessun tetto (infinito).

        Il numero di concetti e di strati non lo fissa nessuno all'inizio: la rete smette di crescere quando dividere
        un concetto o aggiungere uno strato non migliora più la lettura del testo mai visto. Un tetto chiede soltanto
        di fermarsi prima — è la capacità della macchina, non una scelta dell'algoritmo — e non scende mai sotto la
        struttura già appresa, che altrimenti il primo passo farebbe finta di niente."""
        k = int(self.limits.get('max_concepts') or 0) or int(self.max_concepts or 0)
        l = int(self.limits.get('max_layers') or 0) or int(self.max_levels or 0)
        learned_k = max((lvl.k for lvl in self.levels), default=0)
        return (float(max(k, learned_k)) if k > 0 else math.inf,
                float(max(l, len(self.levels))) if l > 0 else math.inf)

    def set_limits(self, limits):
        """I tetti che la coda chiede adesso (``0``: nessun tetto): valgono dal passo seguente, anche a metà coda."""
        self.limits = self._clean_limits(limits)
        self.max_concepts = self.limits['max_concepts']
        self.max_levels = self.limits['max_layers']

    def over_budget(self):
        """Le statistiche stanno nei byte concessi alla coda (``concept_memory_mb``).

        Una crescita che non ci sta si rifiuta e la coda continua a leggere, invece di riempire la macchina a metà
        di un apprendimento lungo. Con budget zero (nessun limite chiesto) la domanda non si pone."""
        return bool(self.budget_bytes) and self.nbytes() > self.budget_bytes

    def prepare_warm_start(self, growth=None, limits=None):
        if growth is not None:
            self.growth = bool(growth)
        if limits is not None:
            self.set_limits(limits)                        # 0: nessun tetto, come per un testo nuovo
        self.tail = np.empty(0, np.int64)
        self.read = 0
        self.trace = []
        self.races = []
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

    def _encode_pairs(self, docs):
        xs, y_toks = [], []
        for doc in docs:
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
        self._set_groups(groups)
        self._choose_hot(train_ids)
        self.encoder = ContextEncoder(emb, lags=self.lags, decays=self.decays)

    def _choose_hot(self, train_ids):
        """The token types that keep a table of their own: the most frequent ones of the text.

        A corpus of thirty-two thousand types is read for the most part with a few thousand of them, and the
        error of a prediction is decided there. Every other type is read through its group, which is what the
        model keeps for the whole vocabulary, so the width of the table never decides what the model can learn.
        """
        sample = np.asarray(train_ids, np.int64) if len(train_ids) else np.empty(0, np.int64)
        counts = np.bincount(sample, minlength=self.vocabulary).astype(np.float64)
        if 0 <= self.eos < len(counts):
            counts[self.eos] = -1.0                        # the end of a document is not a word to predict
        if self.vocabulary <= EXACT_TOKENS:                # the table is the vocabulary: the dense reading, unchanged
            self.hot_ids = np.arange(self.vocabulary, dtype=np.int64)
        else:
            seen = int((counts > 0).sum())
            hot_n = min(EXACT_TOKENS, seen) if seen >= 2 else 0
            self.hot_ids = np.empty(0, np.int64)
            if hot_n:
                order = np.sort(np.argsort(-counts, kind='stable')[:hot_n].astype(np.int64))
                self.hot_ids = order[order >= 0]
        self.hot_col = np.full(self.vocabulary, -1, np.int64)
        self.hot_col[self.hot_ids] = np.arange(len(self.hot_ids), dtype=np.int64)
        self.hot = int(len(self.hot_ids))
        for lvl in self.levels:
            lvl.use_hot(self.hot_ids, self.hot_col)

    def _equip(self, level):
        """A new level is given the columns of the exact table the text has already chosen."""
        if level is not None and self.hot:
            level.use_hot(self.hot_ids, self.hot_col)
        return level

    def _restore_table(self):
        """The columns of the exact table of a checkpoint, and a table for a checkpoint that had lost it.

        A checkpoint written before the table was bounded by frequency either had the whole vocabulary as its
        table (small vocabularies, kept column for column) or had no table at all and read every type through its
        group (a large vocabulary, which is what made a saved queue stop at one level). The second kind gets the
        table of the types that carry the text, empty, filled by the pieces that follow.
        """
        widths = [int(lvl.Nv.shape[1]) for lvl in self.levels if lvl.Nv is not None]
        if widths:
            self.hot_ids = np.arange(max(widths), dtype=np.int64)
        else:
            prior = np.asarray(self.unigram, np.float64)
            take = int(min(self.vocabulary, EXACT_TOKENS))
            self.hot_ids = np.sort(np.argsort(-prior, kind='stable')[:take].astype(np.int64)) if take else np.empty(0, np.int64)
        self.hot_col = np.full(self.vocabulary, -1, np.int64)
        self.hot_col[self.hot_ids] = np.arange(len(self.hot_ids), dtype=np.int64)
        self.hot = int(len(self.hot_ids))
        for lvl in self.levels:
            if lvl.Nv is None:                          # the table was dropped by the vocabulary, not by choice
                lvl.exact_token_table = True
                lvl.Nv = np.zeros((lvl.k, self.hot), np.float64)
            lvl.use_hot(self.hot_ids, self.hot_col)

    def _calibrate_kappas(self, x_val, y_val, level_idx=None):
        if not len(x_val) or not self.levels:
            return
        y_grp = self.groups[y_val]
        cur_x = x_val
        p_tok = self.unigram[y_val].copy()
        targets_idx = range(len(self.levels)) if level_idx is None else [level_idx]
        for idx, lvl in enumerate(self.levels):
            t = lvl.route_context(cur_x)
            if idx in targets_idx:
                best_k = lvl.token_kappa if lvl.exact_token_table else lvl.group_kappa
                best_nll = float('inf')
                for k_cand in KAPPA_GRID:
                    if lvl.exact_token_table:
                        lvl.token_kappa = float(k_cand)
                    else:
                        lvl.group_kappa = float(k_cand)
                    cand_p = lvl.target_probs(
                        t, y_val, y_grp, p_tok,
                        self.encoder.embeddings, self.members_by_group, self.unigram, self.inv_scale,
                    )
                    nll = float(-np.log(np.maximum(cand_p, 1e-300)).mean())
                    if nll < best_nll:
                        best_nll, best_k = nll, float(k_cand)
                if lvl.exact_token_table:
                    lvl.token_kappa = best_k
                else:
                    lvl.group_kappa = best_k
            p_tok = lvl.target_probs(
                t, y_val, y_grp, p_tok,
                self.encoder.embeddings, self.members_by_group, self.unigram, self.inv_scale,
            )
            cur_x, _ = lvl.residual(cur_x, t=t)

    def _calibrate_cache(self, val_docs):
        if not self.use_cache or not val_docs:
            return
        doc_data = []
        for doc in val_docs[:16]:
            if len(doc) < 3:
                continue
            x = self.encoder.encode_document(doc[:-1], normalize=True)
            base_p = self.target_probs_context(x, doc[1:])
            norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
            doc_data.append((x / norms, doc[1:], base_p))
        if not doc_data:
            return
        best_nll = float(np.mean([-np.log(np.maximum(bp, 1e-300)).mean() for _, _, bp in doc_data]))
        best_pair = (self.cache_temp, 1e6)
        for temp in (4.0, 8.0, 12.0):
            for sent in (4.0, 6.0, 8.0, 10.0, 14.0):
                losses = [-np.log(np.maximum(self._apply_cache_targets(bp, xn, nxt, temp, sent), 1e-300))
                          for xn, nxt, bp in doc_data]
                nll = float(np.concatenate(losses).mean())
                if nll < best_nll - 1e-5:
                    best_nll, best_pair = nll, (temp, sent)
        self.cache_temp, self.cache_sentinel = best_pair

    def _open_levels(self, x_tr, y_tr, y_tr_emb, y_tr_grp, x_va, y_va, rng, iters=3, check=None):
        """Open the levels the queue asked for on the first text (``concept_start_layers``), each on the residual of
        the level below, and keep them while the text never seen does not get worse.

        A hierarchy asked for is a place to grow, not a licence to read worse: a level that costs held-out error is
        removed at once. Without this the first piece was always one level alone, one level has no link to the next,
        and the page drew an elenco of concepts where a graph was promised."""
        target_levels = int(self.start_layers or 0)
        if target_levels <= 1 or not len(x_va) or not self.levels or self.encoder is None:
            return 0
        base_lp = np.log(np.maximum(self.target_probs_context(x_va, y_va), 1e-300))
        cap = int(self.max_concepts or self.start_concepts or 16)
        opened = 0
        while len(self.levels) < target_levels and not self.over_budget():
            if check is not None:
                check()
            x_next = self._inputs_at_level(x_tr, len(self.levels))
            lvl = self._equip(ConceptLevel(
                self.encoder.dim, self.embed_dim, len(self.members_by_group), self.vocabulary,
                target_weight=self.target_weight,
            ))
            lvl.initialize(x_next, y_tr_emb, y_tr_grp, y_tr, int(max(4, min(self.start_concepts, cap))), rng)
            lvl.em_update(x_next, y_tr_emb, y_tr_grp, y_tr, self.group_prior, step=1.0, iters=iters,
                          unigram=self.unigram, progress=(lambda done: check()) if check is not None else None)
            lvl.merge_redundant()
            self.levels.append(lvl)
            self._calibrate_kappas(x_va, y_va, level_idx=len(self.levels) - 1)
            new_lp = np.log(np.maximum(self.target_probs_context(x_va, y_va), 1e-300))
            if _not_worse(new_lp, base_lp):
                base_lp = new_lp
                opened += 1
                self.growth_history.append(dict(
                    event='add_level', round=0, levels=[l.k for l in self.levels],
                    val_nll=float(-base_lp.mean()),
                ))
            else:
                self.levels.pop()                          # a level that reads worse is not the one asked for
                break
        return opened

    def _run_morphogenesis(self, x_tr, y_tr, y_tr_emb, y_tr_grp, x_va, y_va, rng,
                           growth_rounds=4, split_batch=4, em_iters=3, check=None):
        """Run selective local split/merge and residual depth morphogenesis judged on held-out text."""
        if not len(x_va) or not self.levels:
            return
        allowed = self.kinds_allowed
        allow_split = allowed is None or 'concetti' in allowed
        allow_layer = allowed is None or 'strato' in allowed
        max_k, max_l = self.ceilings()                     # 0 nella coda: nessun tetto, si ferma la gara

        base_lp = np.log(np.maximum(self.target_probs_context(x_va, y_va), 1e-300))
        if not self.growth_history:
            self.growth_history.append(dict(
                event='init', levels=[l.k for l in self.levels], val_nll=float(-base_lp.mean()),
            ))

        for rnd in range(growth_rounds):
            if check is not None:
                check()
            grew = False
            cur_idx = len(self.levels) - 1
            lvl = self.levels[cur_idx]

            if allow_split and lvl.k + 2 <= max_k:
                x_tr_lvl = self._inputs_at_level(x_tr, cur_idx)
                x_va_lvl = self._inputs_at_level(x_va, cur_idx)
                t_va = lvl.route_context(x_va_lvl)
                lvl.loss_sum.fill(0.0)
                lvl.loss_mass.fill(0.0)
                lvl.record_losses(t_va, -base_lp)
                mean_k = lvl.loss_sum / np.maximum(lvl.loss_mass, 1e-9)
                priority = np.where((lvl.loss_mass >= 4.0) & (mean_k > 0.15), lvl.loss_sum, 0.0)
                ranked = [int(i) for i in np.argsort(-priority) if priority[i] > 0]
                n_split = int(min(split_batch, max(1, max_k - lvl.k)))
                batches_to_try = ([ranked[:n_split]] if len(ranked) > 1 else []) + [[s] for s in ranked[:max(n_split, 12)]]

                for batch_try in batches_to_try:
                    if not batch_try:
                        continue
                    backup = lvl.clone()
                    lvl.split_indices(batch_try, x_tr_lvl, y_tr_emb, y_tr_grp, y_tr, self.group_prior, unigram=self.unigram)
                    lvl.em_update(x_tr_lvl, y_tr_emb, y_tr_grp, y_tr, self.group_prior, step=1.0, iters=3, unigram=self.unigram)
                    merged = lvl.merge_redundant()
                    self._calibrate_kappas(x_va, y_va, level_idx=cur_idx)
                    new_lp = np.log(np.maximum(self.target_probs_context(x_va, y_va), 1e-300))
                    if _paired_better(new_lp, base_lp) and not self.over_budget():
                        ref_nll = float(-base_lp.mean())
                        base_lp = new_lp
                        grew = True
                        ev = dict(event='selective_split', round=rnd + 1, level=cur_idx,
                                  split_count=len(batch_try), merged=merged,
                                  levels=[l.k for l in self.levels], val_nll=float(-base_lp.mean()))
                        self.growth_history.append(ev)
                        self.races.append(dict(
                            tokens=int(self.tokens_trained), choice='concetti', round=rnd + 1, retained=False,
                            reference_nll=ref_nll, layer=cur_idx + 1,
                            dim=self.encoder.dim, layers=len(self.levels),
                            concepts=[l.k for l in self.levels], held_out=float(-base_lp.mean()),
                            candidates=[dict(choice='concetti', layer=cur_idx + 1,
                                             concepts=[l.k for l in self.levels], held_out=float(-base_lp.mean()),
                                             parameters=self.footprint()['parameters'])],
                        ))
                        break
                    else:
                        self.levels[cur_idx] = backup
                        lvl = backup

            if not grew and allow_layer and len(self.levels) < max_l:
                x_tr_next = self._inputs_at_level(x_tr, len(self.levels))
                next_lvl = self._equip(ConceptLevel(
                    self.encoder.dim, self.embed_dim, len(self.members_by_group), self.vocabulary,
                    target_weight=self.target_weight,
                ))
                k_next = int(max(4, min(self.start_concepts, max_k)))
                next_lvl.initialize(x_tr_next, y_tr_emb, y_tr_grp, y_tr, k_next, rng)
                next_lvl.em_update(x_tr_next, y_tr_emb, y_tr_grp, y_tr, self.group_prior, step=1.0, iters=em_iters, unigram=self.unigram,
                                   progress=(lambda done: check()) if check is not None else None)
                next_lvl.merge_redundant()
                self.levels.append(next_lvl)
                self._calibrate_kappas(x_va, y_va, level_idx=len(self.levels) - 1)
                new_lp = np.log(np.maximum(self.target_probs_context(x_va, y_va), 1e-300))
                if _paired_better(new_lp, base_lp) and not self.over_budget():
                    ref_nll = float(-base_lp.mean())
                    base_lp = new_lp
                    grew = True
                    self.growth_history.append(dict(
                        event='add_level', round=rnd + 1,
                        levels=[l.k for l in self.levels], val_nll=float(-base_lp.mean()),
                    ))
                    self.races.append(dict(
                        tokens=int(self.tokens_trained), choice='strato', round=rnd + 1, retained=False,
                        reference_nll=ref_nll, layer=len(self.levels),
                        dim=self.encoder.dim, layers=len(self.levels),
                        concepts=[l.k for l in self.levels], held_out=float(-base_lp.mean()),
                        candidates=[dict(choice='strato', layer=len(self.levels),
                                         concepts=[l.k for l in self.levels], held_out=float(-base_lp.mean()),
                                         parameters=self.footprint()['parameters'])],
                    ))
                else:
                    self.levels.pop()

            if not grew:
                break

    def fit(self, train_ids, val_ids=None, em_iters=4, growth_rounds=4, split_batch=4):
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

        lvl0 = self._equip(ConceptLevel(
            self.encoder.dim, self.embed_dim, len(self.members_by_group), self.vocabulary,
            target_weight=self.target_weight,
        ))
        lvl0.initialize(x_tr, y_tr_emb, y_tr_grp, y_tr, self.start_concepts, rng)
        lvl0.em_update(x_tr, y_tr_emb, y_tr_grp, y_tr, self.group_prior, step=1.0, iters=em_iters, unigram=self.unigram)
        self.levels = [lvl0]
        self.model = SimpleNamespace(net=self, tables={})
        self._calibrate_kappas(x_va, y_va)
        if self.growth and growth_rounds > 0:
            self._run_morphogenesis(x_tr, y_tr, y_tr_emb, y_tr_grp, x_va, y_va, rng,
                                    growth_rounds=growth_rounds, split_batch=split_batch, em_iters=em_iters)
        self._calibrate_cache(val_docs)
        return self

    # ---- queue incremental interface (replaces NetText in concept_trainer.py) ----------------------------
    def add(self, ids, train, tune, check, documents=None, starts_in_piece=None):
        """Learn one queue piece incrementally via online Natural-EM + selective morphogenesis."""
        started = time.monotonic()
        ids = np.asarray(ids, np.int64)
        if not len(ids):
            return
        if check is not None:
            check()
        self.piece = self.piece or len(ids)
        piece_docs = _split_documents(ids, self.eos, self.max_context)
        if self.decide_on is not None:
            val_docs = _split_documents(np.asarray(self.decide_on, np.int64), self.eos, self.max_context)
        else:
            val_docs = [doc for piece in (tune or ()) for doc in _split_documents(piece, self.eos, self.max_context)]
        # Cap validation slice for fast morphogenesis decisions on large corpora.
        val_docs = val_docs[:32]
        rng = np.random.default_rng(self.seed + int(self.tokens // max(self.piece, 1)))

        last_tell = [0.0, -1]

        def tell(done, **facts):
            """What the step has read so far: a piece of a million tokens takes minutes of counting, and the queue
            has to show it moving instead of waiting for its end. A report every tenth of the piece, and one per
            second while the piece is being counted (the page polls every few seconds and every report is a
            write)."""
            if self.report is None:
                return
            now = time.monotonic()
            report = (done >= last_tell[1] + max(1, int(0.1 * max(self.piece, 1)))
                      or not last_tell[0] or now - last_tell[0] >= 1.0)
            if not report:
                return
            last_tell[0], last_tell[1] = now, max(done, last_tell[1])
            elapsed = max(now - started, 1e-6)
            self.report('network', 0, elapsed, learned=int(self.read + done),
                        speed=int(done / elapsed) if done else 0, **facts)

        def encode(docs):
            """The pairs of the documents a block at a time (the same arrays, in the same order): the pause of the
            queue and the page are heard while a long piece is encoded."""
            xs, ys, done = [], [], 0
            for start in range(0, len(docs), 32):
                x, y = self._encode_pairs(docs[start:start + 32])
                if len(x):
                    xs.append(x)
                    ys.append(y)
                    done += len(x)
                if check is not None:
                    check()
                tell(done)
            if not xs:
                dim = self.encoder.dim if self.encoder is not None else (self.lags + len(self.decays)) * self.embed_dim
                return np.zeros((0, dim), np.float32), np.zeros(0, np.int64)
            return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

        if self.encoder is None:
            sample_src = np.asarray(train[:min(len(train), 4_000_000)], np.int64) if len(train) else ids
            tell(0)                                             # the step has started: the page counts its minutes
            self._fit_token_space(sample_src)
            self.encoder.fit_normalization(piece_docs)
            tell(0)                                             # the token space is ready, the text follows
            x_tr, y_tr = encode(piece_docs)
            x_va, y_va = self._encode_pairs(val_docs)
            if len(x_tr):
                y_tr_emb = self.encoder.embeddings[y_tr].astype(np.float64)
                y_tr_grp = self.groups[y_tr]
                lvl0 = self._equip(ConceptLevel(
                    self.encoder.dim, self.embed_dim, len(self.members_by_group), self.vocabulary,
                    target_weight=self.target_weight,
                ))
                lvl0.initialize(x_tr, y_tr_emb, y_tr_grp, y_tr, self.start_concepts, rng)
                lvl0.em_update(x_tr, y_tr_emb, y_tr_grp, y_tr, self.group_prior, step=1.0, iters=3, unigram=self.unigram,
                               progress=lambda done: tell(len(y_tr)))
                self.levels = [lvl0]
                self.model = SimpleNamespace(net=self, tables={})
                self._calibrate_kappas(x_va, y_va)
                self._open_levels(x_tr, y_tr, y_tr_emb, y_tr_grp, x_va, y_va, rng, iters=3, check=check)
                tell(len(y_tr))
        else:
            x_tr, y_tr = encode(piece_docs)
            x_va, y_va = self._encode_pairs(val_docs)
            if len(x_tr):
                y_tr_emb = self.encoder.embeddings[y_tr].astype(np.float64)
                y_tr_grp = self.groups[y_tr]
                # Robbins-Monro online natural-EM step size proportional to piece weight.
                rho = min(0.35, max(0.05, len(y_tr) / max(self.tokens_trained + len(y_tr), 1)))
                cur_x = x_tr
                for lvl in self.levels:
                    if check is not None:
                        check()
                    lvl.em_update(cur_x, y_tr_emb, y_tr_grp, y_tr, self.group_prior, step=rho, iters=2, unigram=self.unigram,
                                  progress=lambda done: tell(len(y_tr)))
                    lvl.merge_redundant()
                    cur_x, _ = lvl.residual(cur_x)
                    tell(len(y_tr))                        # the levels of the step are counted, one at a time
                self._calibrate_kappas(x_va, y_va)

        if len(x_tr):
            self.tokens_trained += len(y_tr)
            if self.growth and len(x_va):
                y_tr_emb = self.encoder.embeddings[y_tr].astype(np.float64)
                y_tr_grp = self.groups[y_tr]

                def between_rounds():                       # the pause of the queue, and the page, between two races
                    if check is not None:
                        check()
                    tell(len(y_tr))

                self._run_morphogenesis(x_tr, y_tr, y_tr_emb, y_tr_grp, x_va, y_va, rng,
                                        growth_rounds=3, split_batch=4, em_iters=2, check=between_rounds)
                self.races = self.races[-RACES_KEPT:]         # a long queue does not keep the history of every piece
                self.growth_history = self.growth_history[-GROWTH_KEPT:]
            self._calibrate_cache(val_docs)

        self.read += len(ids)
        self.tokens += len(ids)
        self.tail = ids[-max(self.max_context, 1):]
        if self.model is None and self.encoder is not None:
            self.model = SimpleNamespace(net=self, tables={})
        if len(x_va) and self.levels:
            # The error plotted inside a step is the same number the validation looks at — nats per token on text the
            # model did not count, with the sentinel cache — otherwise two scales share one chart and never meet.
            watched = [np.asarray(piece, np.int64) for piece in (self.watch or ()) if len(piece) >= 2][:4]
            if not watched:
                watched = [np.asarray(doc, np.int64) for doc in val_docs if len(doc) >= 2][:4]
            losses = [self.logp(piece, np.arange(1, len(piece))) for piece in watched]
            val_nll = (float(-np.concatenate(losses).mean()) if losses
                       else float(-np.log(np.maximum(self.target_probs_context(x_va, y_va), 1e-300)).mean()))
            step_pos = round(self.read / max(self.piece, 1), 3)
            self.trace.append([step_pos, val_nll])
            if self.report is not None:
                elapsed = max(time.monotonic() - started, 1e-6)
                self.report('network', 0, elapsed, learned=int(self.read), again=0,
                            held_milli=int(1000 * val_nll), speed=int(len(ids) / elapsed),
                            network=self.footprint())

    def judge(self, pieces, final=False):
        """Recalibrate hierarchical smoothing on held-out pieces when available."""
        if not self.levels or not pieces:
            return
        val_docs = [doc for piece in pieces[:8] for doc in _split_documents(piece, self.eos, self.max_context)]
        x_va, y_va = self._encode_pairs(val_docs[:24])
        if len(x_va):
            self._calibrate_kappas(x_va, y_va)
            if final:
                self._calibrate_cache(val_docs[:16])

    def _inputs_at_level(self, x, target_level):
        cur = x
        for lvl in self.levels[:target_level]:
            cur, _ = lvl.residual(cur)
        return cur

    def probabilities_from_context(self, x):
        N = len(x)
        p = np.broadcast_to(self.unigram[None, :], (N, self.vocabulary)).copy()
        cur = x
        for lvl in self.levels:
            t = lvl.route_context(cur)
            p = lvl.token_probs_full(
                t, p, self.encoder.embeddings, self.groups,
                self.members_by_group, self.unigram, self.inv_scale,
            )
            cur, _ = lvl.residual(cur, t=t)
        return p

    def target_probs_context(self, x, y_tok):
        y_tok = np.asarray(y_tok, np.int64)
        y_grp = self.groups[y_tok]
        p_tok = self.unigram[y_tok].copy()
        cur = x
        for lvl in self.levels:
            t = lvl.route_context(cur)
            p_tok = lvl.target_probs(
                t, y_tok, y_grp, p_tok,
                self.encoder.embeddings, self.members_by_group, self.unigram, self.inv_scale,
            )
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
    def _apply_cache_targets(base_p, xn, nxt, temp, sentinel):
        T = len(base_p)
        scores = (xn @ xn.T) * temp
        earlier = np.tril(np.ones((T, T), dtype=bool), -1)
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
        base_p = self.target_probs_context(x, doc[1:])
        if not self.use_cache or len(base_p) < 2:
            return base_p
        norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        return self._apply_cache_targets(base_p, x / norms, doc[1:], self.cache_temp, self.cache_sentinel)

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
        start, stop = (int(ends[-1]) + 1 if len(ends) else 0), int(len(ids))
        if start >= stop and len(ends):
            # A text that ends with the end of the document still holds that document, and the chat prompt of
            # probes.chat_prompt ends there (the question, then <|im_end|>): the cursor reads the question it closes,
            # not the empty text after it — otherwise the model answers without having read anything.
            start = int(ends[-2]) + 1 if len(ends) > 1 else 0
            stop = int(ends[-1])
        return UnifiedCursor(self, ids[start:stop])

    def cursor(self, ids=()):
        return self.prediction_cursor(ids)

    def distribution(self, ids):
        cur = self.prediction_cursor(ids)
        return cur.distribution() if cur is not None else self.unigram.copy()

    def generate(self, ids, count, stop=(), temperature=0.0, seed=0, cursor=None):
        """Continue the prompt with at most ``count`` tokens, ending at the first token of ``stop``.

        A marker cannot open the answer. A model that has not yet learned to close its turn writes the marker of the
        next one (``<|im_start|>``) as its most likely token, and stopping on it returned an empty answer — which is
        why every question was answered with nothing. The markers are left out of the first draw, so the answer has
        at least one token; from the second token on, a marker closes it as before."""
        rng = np.random.default_rng(seed)
        cur = cursor or self.prediction_cursor(ids)
        stop = {int(token) for token in stop}
        out = []
        for _ in range(int(count)):
            p = cur.distribution() if cur is not None else self.unigram
            if not out and stop:                       # the first token must say something: not that the turn is over
                masked = np.array(p, np.float64, copy=True)
                masked[[token for token in stop if 0 <= token < len(masked)]] = 0.
                if masked.sum() > 0:
                    p = masked
            if temperature and temperature > 0:
                logits = np.log(np.maximum(p, 1e-300)) / float(temperature)
                w = np.exp(logits - logits.max())
                tok = int(rng.choice(len(w), p=w / w.sum()))
            else:
                tok = int(np.argmax(p))
            if tok in stop:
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
        layer_concept_params = sum(lvl.nparams() for lvl in self.levels)
        total_params = int(emb_params + self.unigram.size + layer_concept_params)
        return dict(
            dim=int(dim),
            layers=len(self.levels),
            groups=[lvl.k for lvl in self.levels],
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
        chain = [[] for _ in self.levels]
        now, after = [], []
        for doc in documents:
            doc = np.asarray(doc, np.int64)
            if len(doc) < 2:
                continue
            cur = self.encoder.encode_document(doc[:-1], normalize=True)
            for i, lvl in enumerate(self.levels):
                t = lvl.route_context(cur)
                found[i].append(t)
                if len(t) > 1:
                    chain[i].append((t[:-1], t[1:]))       # how the concepts of a level follow one another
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
            keep = sorted([int(k) for k in np.argsort(-share)[:min(K, 24)] if share[k] >= 0.1 / max(K, 1)]) or [int(np.argmax(share))]
            kept.append((t, keep))
            for k in keep:
                w = t[:, k]
                into = np.bincount(inv_in, weights=w, minlength=len(u_in))
                out = np.bincount(inv_out, weights=w, minlength=len(u_out))
                nodes.append(dict(id=f'{i + 1}.1.{k + 1}', layer=i + 1, group=1, concept=k + 1,
                                  role=f'concetto dello strato {i + 1}', mass=float(share[k]),
                                  enters=telling(into, ev_in, u_in), follows=telling(out, ev_out, u_out)))
        for i in range(len(self.levels) - 1):
            (t1, keep1), (t2, keep2) = kept[i], kept[i + 1]
            base = t2.mean(0)
            pmass = np.maximum(t1.sum(0), 1e-12)
            cmass = np.maximum(t2.sum(0), 1e-12)
            co = t1[:, keep1].T @ t2[:, keep2]
            for a, k1 in enumerate(keep1):
                for b, k2 in enumerate(keep2):
                    w = float(co[a, b] / pmass[k1])
                    pshare = float(co[a, b] / cmass[k2])
                    lift = float(w / max(float(base[k2]), 1e-12))
                    if w > 1.0 / max(t2.shape[1], 1) and lift > 1.05:
                        edges.append(dict(source=f'{i + 1}.1.{k1 + 1}', target=f'{i + 2}.1.{k2 + 1}',
                                          weight=w, parent_share=pshare, kind='porta a',
                                          relation='specializza', lift=lift))
        if len(self.levels) == 1 and chain[0]:
            # One level has no level under it, but its concepts still follow one another in the text: that chain is
            # the graph of a network that has not needed a second level yet (one level alone drew no lines at all).
            t1, keep1 = kept[0]
            forward = np.zeros((t1.shape[1], t1.shape[1]), np.float64)
            for before, then in chain[0]:
                forward += before.T @ then
            total = float(forward.sum())
            if total > 0:
                base = forward.sum(0) / total
                for k1 in keep1:
                    row = forward[k1]
                    mass = float(row.sum())
                    if mass <= 0:
                        continue
                    for k2 in np.argsort(-row)[:max(1, int(labels))]:
                        if int(k2) == int(k1):
                            continue
                        w = float(row[k2] / mass)
                        lift = float(w / max(float(base[k2]), 1e-12))
                        if w > 0.2 and lift > 1.05:
                            edges.append(dict(source=f'1.1.{k1 + 1}', target=f'1.1.{k2 + 1}',
                                              weight=w, parent_share=w, kind='segue',
                                              relation='segue', lift=lift))
        return dict(nodes=nodes, edges=edges)

    def explain(self, prompt, produced, decode=None, top=3):
        """Token-by-token explanation of concept routing and episodic cache weight."""
        if self.encoder is None or not self.levels or not len(produced):
            return []
        prompt = [int(t) for t in prompt]
        produced = [int(t) for t in produced]
        words = [decode([t]) if decode else str(t) for t in prompt + produced]
        cur = self.prediction_cursor(prompt)
        steps = []
        for n, tok in enumerate(produced):
            p = cur.distribution()
            lp = float(np.log(max(float(p[tok]), 1e-300)))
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
                mem = dict(weight=float(1.0 - e0 / tot),
                           sources=[(int(j), float(a[j])) for j in np.argsort(-a)[:top] if a[j] > 0.01])
            levels_info = []
            x_cur = cur.state_x[None, :]
            for i, lvl in enumerate(self.levels):
                t = lvl.route_context(x_cur)[0]
                top_k = np.argsort(-t)[:2]
                levels_info.append(dict(
                    level=i + 1,
                    effect=None,
                    concepts=[dict(id=f'{i + 1}.1.{int(k) + 1}', membership=float(t[k])) for k in top_k],
                    lit=[dict(id=f'{i + 1}.1.{int(top_k[0]) + 1}', membership=float(t[top_k[0]]), held=[], looked=[])],
                ))
                x_cur, _ = lvl.residual(x_cur, t=t[None, :])
            steps.append(dict(position=len(prompt) + n, token=words[len(prompt) + n],
                              logp=lp, memory=mem, levels=levels_info))
            cur.observe(tok, remember=False)
        return dict(words=words, prompt_length=len(prompt), steps=steps)

    def concepts(self):
        return [lvl.k for lvl in self.levels]

    def context_tokens(self):
        return self.max_context if self.levels else 0

    def nbytes(self):
        return int(sum(np.asarray(v).nbytes for v in self.arrays().values()))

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
            'unified_lm.hot': np.asarray(self.hot_ids, np.int64),
            'unified_lm.tail': np.asarray(self.tail, np.int64),
        }
        if self.encoder is not None:
            data['unified_lm.embeddings'] = self.encoder.embeddings
            data['unified_lm.root_mean'] = self.encoder.root_mean
            data['unified_lm.root_std'] = self.encoder.root_std
        for idx, lvl in enumerate(self.levels):
            data.update(lvl.to_arrays(f'unified_lm.level.{idx}.'))
        return data

    @classmethod
    def from_arrays(cls, data, budget_bytes=None):
        cfg = json.loads(bytes(np.asarray(data['unified_lm.config'], np.uint8)).decode('utf-8'))
        if int(cfg['version']) not in (1, VERSION):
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
        model.inv_scale = float(cfg['inv_scale'])
        model.tokens_trained = int(cfg['tokens_trained'])
        model.tokens = int(cfg.get('tokens', model.tokens_trained))
        if 'unified_lm.tail' in data:
            model.tail = np.asarray(data['unified_lm.tail'], np.int64).copy()
        model.unigram = np.asarray(data['unified_lm.unigram'], np.float64).copy()
        model._set_groups(np.asarray(data['unified_lm.groups'], np.int64).copy())
        if 'unified_lm.embeddings' in data:
            model.encoder = ContextEncoder(
                np.asarray(data['unified_lm.embeddings'], np.float32).copy(),
                lags=cfg['lags'],
                decays=cfg['decays'],
                root_mean=np.asarray(data['unified_lm.root_mean'], np.float32).copy(),
                root_std=np.asarray(data['unified_lm.root_std'], np.float32).copy(),
            )
            n_groups = len(model.members_by_group)
            model.levels = [
                ConceptLevel.from_arrays(
                    data, f'unified_lm.level.{idx}.', model.encoder.dim, model.embed_dim, n_groups, model.vocabulary,
                )
                for idx in range(int(cfg['n_levels']))
            ]
            if model.levels:
                model.model = SimpleNamespace(net=model, tables={})
            if 'unified_lm.hot' in data:
                hot = np.asarray(data['unified_lm.hot'], np.int64)
                model.hot_ids = hot
                model.hot_col = np.full(model.vocabulary, -1, np.int64)
                model.hot_col[hot] = np.arange(len(hot), dtype=np.int64)
                model.hot = int(len(hot))
                for level in model.levels:
                    level.use_hot(model.hot_ids, model.hot_col)
            else:
                model._restore_table()                  # a project of before: the table it lost comes back
        return model
