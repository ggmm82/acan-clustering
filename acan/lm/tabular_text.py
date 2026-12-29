"""ACAN 15.0 causal text-to-table codec: dual-role association space and multi-scale causal rows.

Converts any token sequence ``(w_0, ..., w_{T-1})`` of arbitrary length into a pure numeric causal
table with one row per position ``t``:

* predictor columns ``X_t in R^D`` combine the immediate outgoing profile ``E_x^(1)[w_t]`` and
  incoming distributional role ``U_y[w_t, :d_x]`` of the current token, exact local predecessor
  lags ``E_x^(2)[w_{t-1}], E_x^(2)[w_{t-2}]`` with presence masks, salience-gated multi-scale
  memberships and reconstruction residuals with their causal trace, exponential traces ``ema_h`` over ``E_x^(2)``, the unbounded whole-prefix mean ``global_prefix``,
  ``log(1 + t)``, and the current token's informational salience ``g(w_t)``;
* the last ``L`` columns of ``encode_table`` are the bounded unit-sphere target vector
  ``Y_t = U_y[w_{t+1}]`` of the next token to predict.

Selected ordered concept blocks and within-concept cross moments extend the numeric
row. State size is independent of document length and includes a fixed matrix
of contrast-by-attribute moments. Exact symbolic lags are carried separately.
"""

from __future__ import annotations

from acan.core.composition import (
    ConceptBank, bank_binding_keys, compose_rows, concept_bank_rows,
    concept_contrasts, relation_rows, split_relevance,
)

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.sparse import csr_matrix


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


def _normalize_center_std(raw, pi):
    """Project rows onto the unit ball, center in ``pi``, and standardize to unit variance under ``pi``."""
    nrm = np.linalg.norm(raw, axis=1, keepdims=True)
    unit = np.where(nrm > 1e-8, raw / np.maximum(nrm, 1e-8), 0.0)
    unit = unit - (pi[:, None] * unit).sum(0, keepdims=True)
    sd = np.sqrt((pi[:, None] * (unit ** 2)).sum(0, keepdims=True) + 1e-6)
    return (unit / sd).astype(np.float32)


def _positive_deviance(observed, expected):
    """Positive root of the Poisson deviance for occupied cells of a contingency table.

    With fractional lag weights this is a divergence, not a significance test.
    Empty cells have zero positive residual, so the transform preserves sparsity.
    """
    delta = observed - expected
    divergence = observed * np.log(observed / expected) - delta
    return np.where(delta > 0, np.sqrt(np.maximum(2 * divergence, 0.)), 0.)


class SequenceSample:
    """Uniform reservoir of ordered pages from the same pass used for symbol profiles."""

    def __init__(self, seed, page_size=4096, capacity=16):
        if page_size <= 0 or capacity <= 0:
            raise ValueError('La capacità del campione deve essere positiva.')
        self.rng = np.random.default_rng(seed)
        self.capacity = capacity
        self.ids = np.empty(page_size, np.int32)
        self.starts = np.zeros(page_size, bool)
        self.used = self.seen = 0
        self.pages = []

    def add(self, doc):
        offset = 0
        while offset < len(doc):
            size = min(len(self.ids) - self.used, len(doc) - offset)
            self.ids[self.used:self.used + size] = doc[offset:offset + size]
            self.starts[self.used] = offset == 0 or self.used == 0
            offset += size
            self.used += size
            if self.used == len(self.ids):
                self._flush()

    def _flush(self):
        self.seen += 1
        slot = self.seen - 1 if self.seen <= self.capacity else self.rng.integers(self.seen)
        if slot < self.capacity:
            page = self.ids[:self.used].copy(), self.starts[:self.used].copy()
            if slot == len(self.pages):
                self.pages.append(page)
            else:
                self.pages[slot] = page
        self.used = 0
        self.starts.fill(False)

    def finish(self, eos):
        if self.used:
            self._flush()
        if not self.pages:
            return np.empty(0, np.int32), np.empty(0, bool)
        ids, starts = (np.concatenate(part) for part in zip(*self.pages))
        starts[1:] |= ids[:-1] == eos
        return ids, starts


def profile_events(documents, vocabulary, eos, seed, limit=2_000_000, progress=None):
    """Sample real training positions, with at least one per observed symbol.

    A row holds the target and its four predecessors (nearest first). Keep the
    lowest random priorities overall, plus the minimum within each symbol not
    retained. Conditional on the sample size per symbol, its observations are
    exchangeable. No transition is ever formed between sampled rows.
    """
    if limit < 1:
        raise ValueError('Il campione deve contenere almeno una posizione.')
    rng = np.random.default_rng(seed)
    mass = np.zeros(vocabulary, np.int64)
    best = np.full(vocabulary, np.inf)
    examples = np.zeros((vocabulary, 5), np.int32)
    rows = np.empty((0, 5), np.int32)
    keys = np.empty(0)
    threshold = np.inf
    # Stage many small documents together. No buffer references a source
    # document after it has been consumed, even when documents are views.
    capacity = min(65536, limit)
    buffer = np.empty((capacity, 5), np.int32)
    pending_rows, pending_keys = [], []
    total = used = pending = 0

    def compact():
        nonlocal rows, keys, threshold, pending
        if not pending:
            return
        rows = np.concatenate([rows] + pending_rows)
        keys = np.concatenate([keys] + pending_keys)
        pending_rows.clear()
        pending_keys.clear()
        pending = 0
        if len(keys) > limit:
            keep = np.argpartition(keys, limit - 1)[:limit]
            rows, keys = rows[keep], keys[keep]
            threshold = keys.max()

    def collect(batch):
        nonlocal total, pending
        labels = batch[:, 0]
        total += len(batch)
        mass[:] += np.bincount(labels, minlength=vocabulary)
        priorities = rng.random(len(batch))
        np.minimum.at(best, labels, priorities)
        chosen = priorities == best[labels]
        examples[labels[chosen]] = batch[chosen]
        take = priorities < threshold
        if take.any():
            pending_rows.append(batch[take])
            pending_keys.append(priorities[take])
            pending += len(pending_keys[-1])
            if pending >= limit:
                compact()
        if progress is not None:
            progress(total)

    for doc in documents:
        ids = np.asarray(doc).reshape(-1)
        if not len(ids):
            continue
        if ids.min() < 0 or ids.max() >= vocabulary:
            raise ValueError('Simbolo fuori vocabolario nella base dei profili.')
        start = 0
        while start < len(ids):
            n = min(capacity - used, len(ids) - start)
            for lag in range(5):
                pad = min(n, max(0, lag - start))
                buffer[used:used + pad, lag] = eos
                if pad < n:
                    buffer[used + pad:used + n, lag] = ids[start + pad - lag:start + n - lag]
            used += n
            start += n
            if used == capacity:
                collect(buffer)
                used = 0
    if used:
        collect(buffer[:used])
    compact()
    represented = np.bincount(rows[:, 0], minlength=vocabulary)
    missing = (mass > 0) & (represented == 0)
    if missing.any():
        rows = np.vstack((rows, examples[missing]))
    return rows, mass


def build_pmi_semantic_space(ids, vocabulary, embed_dim=64, context_dim=None, eos=0, seed=42, *, legacy=False, starts=None, events=None):
    """Build target vectors and dual context bases from evidence above independence.

    The historical function name is public. Only a pre-change partial fit needs
    the old shifted-PMI transform to replay exactly the same coordinates.

    Every vocabulary symbol ``v in {0, ..., V-1}`` receives its own exact row in both lag blocks:
    * Block 0 (lag 1) yields ``context_embeddings`` (``E_x^(1)``: immediate continuation profile of ``w_t``);
    * Block 1 (lags 2..4) yields ``far_embeddings`` (``E_x^(2)``: multi-token topical/syntactic context);
    * Right singular vectors yield ``target_embeddings`` (``U_y``: bounded unit-ball target coordinates
      and incoming syntactic/semantic role of ``w_t``).
    """
    V = max(int(vocabulary), 2)
    eos = int(eos)
    if events is None:
        ids = np.asarray(ids, np.int64).reshape(-1)
        ids = ids[(ids >= 0) & (ids < V)]
        counts = np.bincount(ids, minlength=V).astype(np.float64)
    else:
        windows, counts = events
        ids = windows[:, 0]
        included = np.bincount(ids, minlength=V)
        # Reconstruct the mass of each stratum, at the common sample scale.
        ratio = len(ids) / max(float(counts.sum()), 1.)
        multiplier = (ratio * counts / np.maximum(included, 1)).astype(np.float32)
    total = max(float(counts.sum()), 1.0)
    pi = (counts + 0.5) / (total + 0.5 * V)

    L = max(4, min(int(embed_dim), V - 1))
    d_x = max(4, min(int(context_dim) if context_dim is not None else min(56, L), L))
    rng = np.random.default_rng(int(seed))

    # A sampled corpus may contain several separate documents without EOS.
    document = None if starts is None else np.cumsum(starts, dtype=np.int32)
    rows_l, cols_l, wts_l = [], [], []
    if events is not None:
        valid = np.ones(len(ids), bool)
    for lag, weight, blk in ((1, 1.0, 0), (2, 0.5, 1), (3, 0.25, 1), (4, 0.15, 1)):
        if events is not None:
            valid &= windows[:, lag] != eos
            if valid.any():
                rows_l.append(blk * V + windows[valid, lag])
                cols_l.append(ids[valid])
                wts_l.append(weight * multiplier[ids[valid]])
            continue
        if len(ids) <= lag:
            continue
        valid = np.ones(len(ids) - lag, bool)
        if document is not None:
            valid &= document[:-lag] == document[lag:]
        for j in range(lag):
            valid &= (ids[j:len(ids) - lag + j] != eos)
        if not valid.any():
            continue
        r = blk * V + ids[:-lag][valid]
        c = ids[lag:][valid]
        rows_l.append(r.astype(np.int32))
        cols_l.append(c.astype(np.int32))
        wts_l.append(np.full(len(r), weight, np.float32))

    R = 2 * V
    has_signal = False
    if rows_l:
        cnt = csr_matrix(
            (np.concatenate(wts_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(R, V),
            dtype=np.float32,
        )
        cnt.sum_duplicates()
        nr = np.asarray(cnt.sum(axis=1)).ravel().astype(np.float64)
        nc = np.asarray(cnt.sum(axis=0)).ravel().astype(np.float64)
        w_tot = max(float(nr.sum()), 1.0)
        coo = cnt.tocoo()
        uw = coo.data.astype(np.float64)
        if legacy:
            nc_s = nc ** 0.75
            p_c_s = nc_s / max(float(nc_s.sum()), 1.0)
            p_r = nr / w_tot
            pmi = np.log(np.maximum(uw / w_tot, 1e-12) / np.maximum(p_r[coo.row] * p_c_s[coo.col], 1e-12))
            score = np.maximum(pmi - 0.5, 0.0) * np.sqrt(uw / (uw + 3.0))
        else:
            score = _positive_deviance(uw, nr[coo.row] * nc[coo.col] / w_tot)
        score = score.astype(np.float32)
        keep = score > 0
        if keep.any():
            has_signal = True
            mat = csr_matrix((score[keep], (coo.row[keep], coo.col[keep])), shape=(R, V), dtype=np.float32)
            mat_t = mat.T.tocsr()
            k_proj = min(R, V, L + 12)
            qv = rng.standard_normal((V, k_proj)).astype(np.float32)
            qv, _ = np.linalg.qr(qv)
            for _ in range(3):
                qv, _ = np.linalg.qr(mat_t @ (mat @ qv))
            b_mat = mat @ qv
            gram = (b_mat.T @ b_mat).astype(np.float64)
            gram = 0.5 * (gram + gram.T)
            evals, evecs = np.linalg.eigh(gram)
            order = np.argsort(evals)[::-1]
            sb = np.sqrt(np.maximum(evals[order], 0.0))
            v_gram = evecs[:, order]
            v_svd = _canonical_sign_columns(qv.astype(np.float64) @ v_gram)
            inv_sb = np.where(sb > 1e-8, 1.0 / np.maximum(sb, 1e-8), 0.0)
            u_svd = _canonical_sign_columns((b_mat.astype(np.float64) @ v_gram) * inv_sb[None, :])

            got = min(v_svd.shape[1], L)
            raw_y = v_svd[:, :got] * np.sqrt(np.maximum(sb[:got], 1e-6))[None, :]
            if got < L:
                raw_y = np.hstack([raw_y, rng.standard_normal((V, L - got)) * 0.05])
            got_x = min(u_svd.shape[1], d_x)
            scale_x = np.sqrt(np.maximum(sb[:got_x], 1e-6))[None, :]
            raw_x1 = u_svd[:V, :got_x] * scale_x
            raw_x2 = u_svd[V:, :got_x] * scale_x
            if got_x < d_x:
                raw_x1 = np.hstack([raw_x1, rng.standard_normal((V, d_x - got_x)) * 0.05])
                raw_x2 = np.hstack([raw_x2, rng.standard_normal((V, d_x - got_x)) * 0.05])
        else:
            raw_y = rng.standard_normal((V, L))
            raw_x1 = rng.standard_normal((V, d_x))
            raw_x2 = rng.standard_normal((V, d_x))
    else:
        raw_y = rng.standard_normal((V, L))
        raw_x1 = rng.standard_normal((V, d_x))
        raw_x2 = rng.standard_normal((V, d_x))

    if events is not None:
        # A rank-deficient QR completion can leave nonzero coordinates on
        # empty rows. The training frequencies, not roundoff, define support.
        absent = counts == 0 if has_signal else np.ones(V, dtype=bool)
        for raw in (raw_y, raw_x1, raw_x2):
            raw[absent] = 0.
    nrm_y = np.linalg.norm(raw_y, axis=1, keepdims=True)
    u_y = np.where(nrm_y > 1e-8, raw_y / np.maximum(nrm_y, 1e-8), 0.0)
    u_y = (u_y - (pi[:, None] * u_y).sum(0, keepdims=True)).astype(np.float32)

    e_x1 = _normalize_center_std(raw_x1, pi)
    e_x2 = _normalize_center_std(raw_x2, pi)
    if events is not None:
        # Without evidence a category contributes no semantic prediction.
        # Distinguish such inputs with the projection of their unit vectors
        # only AFTER fitting the empirical axes. Never tilt their output
        # probability using a direction the corpus did not support.
        empty = ((np.linalg.norm(raw_x1, axis=1) <= 1e-8)
                 & (np.linalg.norm(raw_x2, axis=1) <= 1e-8)
                 & (nrm_y[:, 0] <= 1e-8))
        if empty.any():
            projection = np.random.default_rng(seed).standard_normal((int(empty.sum()), d_x))
            e_x1[empty] = projection / np.linalg.norm(projection, axis=1, keepdims=True)

    gates = token_salience_gates(pi, eos=eos)
    return dict(
        target_embeddings=u_y,
        context_embeddings=e_x1,
        far_embeddings=e_x2,
        counts=counts,
        pi=pi,
        salience=gates,
    )


class MultiViewTabularEncoder:
    """Encode a token sequence of *any* length into a pure numeric multi-scale causal table.

    At every position ``t``, the causal prefix ``w_{0:t}`` is mapped to a fixed-width numeric row
    combining:
    1. immediate lag-0 outgoing continuation vector ``E_x^(1)[w_t]`` and incoming role ``U_y[w_t, :d_x]``,
    2. exact predecessor lags ``E_x^(2)[w_{t-1}], ..., E_x^(2)[w_{t-m+1}]`` with presence masks,
    3. salience-gated exponential traces ``ema_h`` over ``E_x^(2)``,
    4. unbounded whole-prefix salience-weighted mean ``global_prefix`` over ``E_x^(2)``,
    5. current concept coordinates and their exclusive trace,
    6. ``log(1 + t)`` and the current token's informational salience ``g(w_t)``.

    ``encode_table`` appends the ``L`` target columns ``Y_t = U_y[w_{t+1}]`` at the right end of
    every row. ``features_document`` and ``step`` agree causally at every position.
    """

    def __init__(self, vocabulary, target_embeddings, context_embeddings=None, far_embeddings=None,
                 salience=None, ema_horizons=(8, 64, 512), max_local_order=3, eos=0, coordinates=None,
                 layers=(), selected=None, contrasts=None, concept_bank=None):
        self.vocabulary = int(vocabulary)
        self.eos = int(eos)
        self.target_embeddings = np.asarray(target_embeddings, np.float32)
        if self.target_embeddings.ndim != 2 or self.target_embeddings.shape[0] != self.vocabulary:
            raise ValueError('target_embeddings deve avere forma (vocabulary, L).')
        self.target_dim = int(self.target_embeddings.shape[1])
        if context_embeddings is None:
            d_ctx = min(56, self.target_dim)
            nrm = np.linalg.norm(self.target_embeddings[:, :d_ctx], axis=1, keepdims=True)
            med = max(float(np.median(nrm)), 1e-6)
            context_embeddings = self.target_embeddings[:, :d_ctx] / np.maximum(nrm, 1e-6) * np.tanh(nrm / med)
        self.context_embeddings = np.asarray(context_embeddings, np.float32)
        self.context_dim = int(self.context_embeddings.shape[1])
        self.far_embeddings = (self.context_embeddings if far_embeddings is None
                               else np.asarray(far_embeddings, np.float32))
        if self.far_embeddings.shape != self.context_embeddings.shape:
            raise ValueError('far_embeddings deve avere la stessa forma di context_embeddings.')
        self.role_dim = min(self.context_dim, self.target_dim)
        if salience is None:
            salience = np.ones(self.vocabulary, np.float32)
            if 0 <= self.eos < self.vocabulary:
                salience[self.eos] = 0.0
        self.salience = np.asarray(salience, np.float32)
        self.max_local_order = max(1, int(max_local_order))
        self.ema_horizons = tuple(sorted({int(h) for h in ema_horizons if int(h) >= 2}))
        # Rows contain [T, R] for the training dictionary. A checkpoint
        # predating composition has no such columns.
        self.coordinates = (np.empty((self.vocabulary, 0), np.float32) if coordinates is None
                            else np.asarray(coordinates, np.float32))
        if (self.coordinates.ndim != 2 or self.coordinates.shape[0] != self.vocabulary
                or (self.coordinates.shape[1] and self.coordinates.shape[1] <= self.context_dim)):
            raise ValueError('Coordinate concettuali incompatibili.')
        self.concept_dim = max(0, self.coordinates.shape[1] - self.context_dim)
        if concept_bank is not None:
            if not isinstance(concept_bank, ConceptBank) or len(concept_bank.slot_of) != self.vocabulary:
                raise ValueError('Banca multi-concetto incompatibile con il vocabolario.')
        self.concept_bank = concept_bank
        self.contrasts = contrasts
        max_c_dim = max(self.context_dim, self.bank_width, 64)
        if contrasts is not None and (
                contrasts.ndim != 2 or contrasts.shape[0] != self.vocabulary
                or not 0 < contrasts.shape[1] <= max_c_dim
                or not np.isfinite(contrasts).all() or np.any(contrasts[self.eos])):
            raise ValueError('Contrasti concettuali non validi.')
        self.layers = tuple(layers)
        self.selected = tuple(range(len(layers))) if selected is None else tuple(selected)
        if (any(type(i) is not int or i < 0 or i >= len(layers) for i in self.selected)
                or self.selected != tuple(sorted(set(self.selected)))):
            raise ValueError('Scale di composizione non valide.')
        width = self.coordinates.shape[1]
        for layer in self.layers:
            if layer.mean.size != 2 * width:
                raise ValueError('Dimensioni dei concetti incompatibili tra livelli.')
            width = len(layer.mass)
        self._names, self._slices = self._build_schema()

    contrasts = None
    concept_bank = None
    selected = ()
    layers = ()  # checkpoints predating ordered composition

    @property
    def bank_width(self):
        return 0 if self.concept_bank is None else int(self.concept_bank.width)

    @property
    def relation_width(self):
        if self.contrasts is None:
            return 0
        if self.vocabulary <= self.role_dim + 1:
            return self.vocabulary
        if self.concept_bank is not None:
            return int(self.contrasts.shape[1])
        return self.role_dim

    def _relations(self, ids, state):
        # A category can be a useful *value* even if its own concept has no
        # siblings to contrast. Encode values in the full outcome space for small V,
        # or in the orthogonal intra-concept contrast space for large V with ConceptBank
        # so distributionally similar attributes (e.g. rosso vs nero) stay separable.
        if self.vocabulary <= self.role_dim + 1:
            attributes = np.eye(self.vocabulary, dtype=np.float32)[ids]
            attributes -= 1. / self.vocabulary
        elif self.concept_bank is not None:
            attributes = self.contrasts[ids]
        else:
            attributes = self.target_embeddings[ids, :self.role_dim]
        return relation_rows(self.contrasts[ids], attributes, state, salience=self.salience[ids])

    @property
    def pair_width(self):
        return (sum(len(self.layers[i].mass) for i in self.selected)
                + self.relation_width
                + self.bank_width)

    @property
    def memory_tail_width(self):
        if self.concept_bank is not None:
            return int(self.relation_width + self.bank_width)
        return int(self.pair_width)

    relevance = None

    @property
    def has_prefix(self):
        return self.relevance is not None

    def fit_relevance(self, ids, starts, local, seed):
        if not self.concept_dim and self.concept_bank is None:
            return
        boundaries = np.where(np.r_[starts[1:], True], np.arange(len(ids)), len(ids))
        end = np.minimum.accumulate(boundaries[::-1])[::-1]
        # Draw one supervised outcome per occurrence beyond the exact local columns.
        i = np.flatnonzero(end > np.arange(len(ids)) + local)
        if not len(i):
            return
        span = 2**len(self.layers) if self.layers else 32
        first = i + local + 1
        stop = np.minimum(end[i] + 1, first + span)
        j = np.random.default_rng(seed).integers(first, stop)
        if self.concept_bank is not None:
            slot_of = self.concept_bank.slot_of
            valid_m = slot_of[ids[i]] >= 0
            if valid_m.any():
                gain = np.zeros(self.concept_bank.n_slots, dtype=np.float64)
                for k, score in split_relevance(
                        slot_of[ids[i[valid_m]]], ids[i[valid_m]], ids[j[valid_m]], self.vocabulary).items():
                    if 0 <= int(k) < len(gain):
                        gain[int(k)] = score
                if np.any(gain):
                    rel = np.zeros(self.vocabulary, dtype=np.float32)
                    assigned = slot_of >= 0
                    rel[assigned] = gain[slot_of[assigned]].astype(np.float32)
                    rel[self.eos] = 0.0
                    self.relevance = rel
            d_key = 32 if self.vocabulary > 512 else max(self.context_dim, min(self.bank_width, 64))
            self.contrasts = bank_binding_keys(self.concept_bank, d_key=d_key, seed=seed)
            if self.contrasts is not None:
                self.contrasts[self.eos] = 0.0
            self._names, self._slices = self._build_schema()
            return
        parent = self.coordinates[:, :self.concept_dim].argmax(1)
        gain = np.zeros(self.concept_dim)
        for k, score in split_relevance(parent[ids[i]], ids[i], ids[j], self.vocabulary).items():
            gain[k] = score
        if np.any(gain):
            self.relevance = gain[parent].astype(np.float32)
            self.relevance[self.eos] = 0.
            useful = (self.relevance > 0) & (np.bincount(ids, minlength=self.vocabulary) > 0)
            self.contrasts = concept_contrasts(parent, useful, self.coordinates[:, self.concept_dim:])
            self._names, self._slices = self._build_schema()

    def prefix_columns(self, lags, previous=None):
        """One representative of the most informative category beyond the local columns."""
        best = -1 if previous is None else previous
        a = 0
        for b in np.append(np.flatnonzero(lags[:, 0] == self.eos) + 1, len(lags)):
            if a == b:
                continue
            candidates = lags[a:b, -1]
            score = np.where(candidates >= 0, self.relevance[candidates], 0.)
            prior = self.relevance[best] if best >= 0 else 0.
            peaks = np.maximum.accumulate(np.r_[prior, score])
            improved = score > peaks[:-1]
            picks = np.maximum.accumulate(np.where(improved, np.arange(len(score)), -1))
            candidates[:] = np.where(picks < 0, best, candidates[picks])
            best = -1 if lags[b - 1, 0] == self.eos else candidates[-1]
            a = b
        return lags, best

    def composition_arrays(self):
        arrays = {f'enc.pair.{i}.{k}': v for i, layer in enumerate(self.layers)
                  for k, v in vars(layer).items()}
        if self.contrasts is not None:
            arrays['enc.contrasts'] = self.contrasts
        if self.concept_bank is not None:
            arrays.update(self.concept_bank.arrays())
        if self.has_prefix:
            arrays['enc.relevance'] = self.relevance
        return arrays

    def _build_schema(self):
        names, slices = [], {}
        start = 0
        names += [f'local_lag0_{j}' for j in range(self.context_dim)]
        names += [f'local_role0_{j}' for j in range(self.role_dim)]
        for lag in range(1, self.max_local_order):
            names += [f'local_lag{lag}_{j}' for j in range(self.context_dim)]
        names += [f'local_mask_{lag}' for lag in range(1, self.max_local_order)]
        if self.concept_dim:
            axes = ([f'concept_{j}' for j in range(self.concept_dim)]
                    + [f'residual_{j}' for j in range(self.context_dim)])
            names += axes + ['ema_8_' + name for name in axes]
        slices['local'] = (start, len(names))

        for h in self.ema_horizons:
            s0 = len(names)
            names += [f'ema_{h}_{j}' for j in range(self.context_dim)]
            slices[f'ema_{h}'] = (s0, len(names))

        s_glob = len(names)
        names += [f'global_prefix_{j}' for j in range(self.context_dim)]
        names += ['log_prefix_length', 'salience_0']
        for index in self.selected:
            layer = self.layers[index]
            names.extend(f'concept_pair_{2**(index+1)}_{i}' for i in range(len(layer.mass)))
        if self.contrasts is not None:
            names.extend(f'concept_relation_{i}' for i in range(self.relation_width))
        if self.concept_bank is not None:
            for s_i in range(self.concept_bank.n_slots):
                dim_s = int(self.concept_bank.offsets[s_i + 1] - self.concept_bank.offsets[s_i])
                names.extend(f'concept_bank_{s_i}_{j}' for j in range(dim_s))
        slices['global'] = (s_glob, len(names))
        return names, slices

    @property
    def feature_names(self):
        return list(self._names)

    @property
    def compact_feature_names(self):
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
    def compact_width(self):
        return len(self._names)

    @property
    def view_slices(self):
        return dict(self._slices)

    @staticmethod
    def _trace(x, h, initial):
        """Exclusive exponential trace and carry, in the same precision as step_views."""
        alpha = 1. / h
        initial = np.asarray(initial, np.float64).reshape(1, -1)
        inclusive, _ = lfilter([alpha], [1., alpha - 1.], x, axis=0, zi=(1. - alpha) * initial)
        return np.vstack((initial, inclusive[:-1])).astype(np.float32), inclusive[-1].copy()

    def _segment_views(self, seg, state=None):
        """Carry the sufficient statistics across blocks of an EOS-free segment."""
        if state is None:
            state = self.initial_state()
        T = len(seg)
        ex2 = self.far_embeddings[seg]
        gs = self.salience[seg][:, None]
        w_ex2 = gs * ex2
        pos = state['pos_in_doc']
        history = state['history']
        recent = np.concatenate((np.asarray(history, np.int64), seg))
        lag_blocks = [self.context_embeddings[seg], self.target_embeddings[seg, :self.role_dim]]
        masks = []
        for lag in range(1, self.max_local_order):
            start = max(lag - len(history), 0)
            blk = np.zeros_like(ex2)
            mask = np.zeros((T, 1), np.float32)
            if T > start:
                blk[start:] = self.far_embeddings[recent[len(history) + start - lag:len(recent) - lag]]
                mask[start:] = 1.
            lag_blocks.append(blk)
            masks.append(mask)
        state['history'] = recent[-self.max_local_order:].tolist()
        lag_blocks.extend(masks)
        if self.concept_dim:
            z = self.coordinates[seg]
            past, state['previous'] = self._trace(z, 8, state['previous'])
            lag_blocks.extend((z, past))
        ema_views = {}
        for h in self.ema_horizons:
            num, state['ema_num'][h] = self._trace(w_ex2, h, state['ema_num'][h])
            den, carry = self._trace(gs, h, state['ema_den'][h])
            state['ema_den'][h] = float(carry[0])
            ema_views[h] = num / np.maximum(den, 1e-6)

        wc = np.cumsum(np.vstack((state['glob_den'], gs)), axis=0, dtype=np.float32)
        ec = np.cumsum(np.vstack((state['glob_num'], w_ex2)), axis=0, dtype=np.float32)
        state.update(glob_den=wc[-1, 0], glob_num=ec[-1].copy(), pos_in_doc=pos + T)
        glob_arr = ec[:-1] / np.maximum(wc[:-1], 1e-6)
        log_pos = np.log1p(np.arange(pos, pos + T).astype(np.float32))[:, None]
        global_x = np.hstack([glob_arr, log_pos, gs])
        if self.selected:
            pairs, state['pairs'] = compose_rows(z, self.layers, state['pairs'], self.selected)
            global_x = np.column_stack((global_x, pairs))
        if self.contrasts is not None:
            relation, state['relation'] = self._relations(seg, state['relation'])
            global_x = np.column_stack((global_x, relation))
        if self.concept_bank is not None:
            bank_arr, state['bank'] = concept_bank_rows(seg, self.concept_bank, state.get('bank'), eos=self.eos)
            global_x = np.column_stack((global_x, bank_arr))
        return dict(local_x=np.hstack(lag_blocks), ema_views=ema_views, global_x=global_x)

    def blocks(self, ids, size=8192, *, state=None):
        """Yield bounded views. Exhausting the iterator advances the supplied cursor state."""
        ids = np.asarray(ids, np.int64).reshape(-1)
        if state is None:
            state = self.initial_state()
        for start in range(0, len(ids), size):
            block = ids[start:start + size]
            if block.min() < 0 or block.max() >= self.vocabulary:
                raise ValueError('Token fuori vocabolario nella sequenza.')
            cuts = np.flatnonzero(block == self.eos) + 1
            if not len(cuts):
                yield start, self._segment_views(block, state)
                continue
            offset = 0
            for stop in cuts:
                yield start + offset, self._segment_views(block[offset:stop], state)
                state.update(self.initial_state())
                offset = stop
            if offset < len(block):
                yield start + offset, self._segment_views(block[offset:], state)

    def extract_views(self, ids):
        """Extract causal view arrays across ``ids``, resetting causal state right after every ``eos``."""
        ids = np.asarray(ids, np.int64).reshape(-1)
        T = len(ids)
        if not T:
            return dict(
                local_x=np.zeros((0, self._slices['local'][1] - self._slices['local'][0]), np.float32),
                ema_views={h: np.zeros((0, self.context_dim), np.float32) for h in self.ema_horizons},
                global_x=np.zeros((0, self.context_dim + 2 + self.pair_width), np.float32),
            )
        parts = [views for _, views in self.blocks(ids)]
        if len(parts) == 1:
            return parts[0]
        return dict(
            local_x=np.vstack([p['local_x'] for p in parts]),
            ema_views={h: np.vstack([p['ema_views'][h] for p in parts]) for h in self.ema_horizons},
            global_x=np.vstack([p['global_x'] for p in parts]),
        )

    def compact_features_from_views(self, views, positions=None):
        """Assemble the pure numeric predictor matrix ``X in R^{P x width}`` for ``ConceptModel``."""
        lx = views['local_x']
        if not len(lx):
            return np.zeros((0, self.width), np.float32)
        sl = slice(None) if positions is None else np.asarray(positions, np.int64)
        blocks = [lx[sl]]
        for h in self.ema_horizons:
            blocks.append(views['ema_views'][h][sl])
        blocks.append(views['global_x'][sl])
        return np.hstack(blocks).astype(np.float32)

    def compact_row_from_snap(self, snap):
        """Assemble the single numeric predictor row ``x in R^{width}`` matching ``compact_features_from_views``."""
        parts = [snap['local_x']]
        for h in self.ema_horizons:
            parts.append(snap['ema_views'][h])
        parts.append(snap['global_x'])
        return np.concatenate(parts).astype(np.float32)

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
        order = np.argsort(pos, kind='stable')
        ordered = pos[order]
        out = np.empty((len(pos), self.width), np.float32)
        for start, views in self.blocks(ids[:pos.max() + 1]):
            lo, hi = np.searchsorted(ordered, [start, start + len(views['local_x'])])
            take = order[lo:hi]
            if len(take):
                out[take] = self.compact_features_from_views(views, pos[take] - start)
        return out

    def encode(self, ids, position=None):
        ids = np.asarray(ids, np.int64).reshape(-1)
        if not len(ids):
            return np.zeros(self.width, np.float32)
        at = len(ids) - 1 if position is None else int(position)
        rows = self.features_document(ids, [at])
        return rows[0] if len(rows) else np.zeros(self.width, np.float32)

    def encode_table(self, ids, include_target=True):
        """Encode ``ids`` of any length ``T >= 2`` into ``(T - 1)`` rows whose last ``L`` columns are ``U_y[w_{t+1}]``."""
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
            previous=np.zeros(self.coordinates.shape[1], np.float64),
            ema_num={h: np.zeros(self.context_dim, np.float64) for h in self.ema_horizons},
            ema_den={h: 0.0 for h in self.ema_horizons},
            glob_num=np.zeros(self.context_dim, np.float32),
            glob_den=np.float32(0.),
            relation=None,
            bank=None,
            pairs=[(None, np.zeros(len(layer.mass), np.float32)) for layer in self.layers],
            pos_in_doc=0,
        )

    def step_views(self, state, token, record=True):
        """Advance one symbol with work independent of the total prefix length."""
        token = int(token)
        if token < 0 or token >= self.vocabulary:
            raise ValueError('Token fuori vocabolario nello stato streaming.')

        hist = list(state['history'])
        ema_num = {h: v.copy() for h, v in state['ema_num'].items()}
        ema_den = dict(state['ema_den'])
        glob_num = state['glob_num'].copy()
        glob_den = np.float32(state['glob_den'])
        pos = int(state['pos_in_doc'])

        ex1_t = self.context_embeddings[token]
        ex2_t = self.far_embeddings[token]
        role0_t = self.target_embeddings[token, :self.role_dim]
        g_t = float(self.salience[token])

        hist.append(token)
        lag_blocks = [ex1_t, role0_t]
        masks = []
        for lag in range(1, self.max_local_order):
            if len(hist) > lag:
                lag_blocks.append(self.far_embeddings[hist[-1 - lag]])
                masks.append(np.float32(1.0))
            else:
                lag_blocks.append(np.zeros(self.context_dim, np.float32))
                masks.append(np.float32(0.0))
        local_x = np.concatenate(lag_blocks + ([np.asarray(masks, np.float32)] if masks else [])).astype(np.float32)

        previous = state['previous']
        if self.concept_dim:
            z = self.coordinates[token]
            local_x = np.concatenate((local_x, z, previous.astype(np.float32)))
            previous = 0.875 * previous + 0.125 * z.astype(np.float64)

        # Match _segment_views at every rounding boundary. lfilter holds
        # float64 state, then casts each trace before the division. Prefix
        # sums and the salience-weighted input are float32 in the table.
        floor = np.float32(1e-6)
        ema_views = {h: ema_num[h].astype(np.float32) / max(np.float32(ema_den[h]), floor)
                     for h in self.ema_horizons}
        glob_vec = glob_num / max(glob_den, floor)
        global_x = np.concatenate([glob_vec, np.array([np.log1p(np.float32(pos)), g_t], np.float32)])

        carry = state.get('pairs', ())
        if self.selected:
            pairs, carry = compose_rows(z[None, :], self.layers, carry, self.selected)
            global_x = np.concatenate((global_x, pairs[0]))
        relation_state = state.get('relation')
        if self.contrasts is not None:
            relation, relation_state = self._relations(np.array([token]), relation_state)
            global_x = np.concatenate((global_x, relation[0]))
        bank_state = state.get('bank')
        if self.concept_bank is not None:
            bank_arr, bank_state = concept_bank_rows(np.array([token]), self.concept_bank, bank_state, eos=self.eos)
            global_x = np.concatenate((global_x, bank_arr[0]))
        if token == self.eos:
            next_state = self.initial_state()
        else:
            w_ex2 = np.float32(g_t) * ex2_t
            filtered = w_ex2.astype(np.float64)
            for h in self.ema_horizons:
                alpha = 1.0 / float(h)
                ema_num[h] = (1.0 - alpha) * ema_num[h] + alpha * filtered
                ema_den[h] = (1.0 - alpha) * ema_den[h] + alpha * g_t
            glob_num = glob_num + w_ex2
            glob_den = glob_den + np.float32(g_t)
            next_state = dict(
                history=hist[-self.max_local_order:],
                previous=previous,
                ema_num=ema_num,
                ema_den=ema_den,
                glob_num=glob_num,
                glob_den=glob_den,
                pairs=carry, relation=relation_state, bank=bank_state,
                pos_in_doc=pos + 1,
            )

        return dict(local_x=local_x, ema_views=ema_views, global_x=global_x), next_state

    def step(self, state, token):
        """Advance causal state by one ``token`` and return ``(feature_row, next_state)``."""
        snap, next_state = self.step_views(state, token)
        return self.compact_row_from_snap(snap), next_state


CausalTabularTextEncoder = MultiViewTabularEncoder
