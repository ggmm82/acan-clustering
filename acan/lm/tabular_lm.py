"""Unified Tabular Next-Token Language Model powered directly by ``acan.core.concepts.ConceptModel``.

Every token sequence ``(w_0, ..., w_{T-1})`` of arbitrary length ``T`` is represented solely as a
causal table with one row per position ``t``:

* the predictor columns encode what precedes ``t + 1`` across immediate local lags, salience-gated
  temporal exponential traces, the unbounded whole-document prefix, discrete predecessor keys, and
  per-document salient episodic cues — updated causally in ``O(1)`` streaming state per token;
* the **last ``L`` columns** of row ``t`` hold the canonical ``L^2(pi)``-orthonormal semantic vector
  ``Y_t = e_{w_{t+1}} in R^L`` of the next token to predict.

No external mixture or ad-hoc meta-model is introduced: ``self.model`` is a native
:class:`acan.core.concepts.ConceptModel` that discovers a multi-level directed acyclic graph (DAG)
of general and residual concepts via :mod:`acan.core.scan` (``reader_cost``, ``pair_criterion``),
grows and merges concepts and deeper residual layers incrementally across streaming chunks by paired
1-SE out-of-sample selection, and reads next-token probabilities through a single probability-preserving
chain of :func:`acan.concept_algebra.categorical_reading` and
:class:`acan.core.conditional.ConditionalReading` stages.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from acan.concept_algebra import natural_em_parameters
from acan.core.category_table import Table
from acan.core.concepts import ConceptModel
from acan.core.conditional import ConditionalReading
from .tabular_text import (
    CausalTabularTextEncoder,
    MultiViewTabularEncoder,
    WindowFeatureEncoder,
    build_canonical_semantic_space,
    token_salience_gates,
)


def _draw_token(probabilities, temperature=0.0, seed=0, rng=None):
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    probs = np.maximum(probs, 0.0)
    total = float(probs.sum())
    if total <= 0.0 or not np.isfinite(total):
        probs = np.full(len(probs), 1.0 / max(len(probs), 1), dtype=np.float64)
    else:
        probs /= total
    temp = float(temperature or 0.0)
    if temp <= 1e-6:
        return int(np.argmax(probs))
    if temp != 1.0:
        log_p = np.log(np.maximum(probs, 1e-300)) / temp
        log_p -= log_p.max()
        probs = np.exp(log_p)
        probs /= probs.sum()
    gen = np.random.default_rng(int(seed)) if rng is None else rng
    return int(gen.choice(len(probs), p=probs))


def _softmax_rows(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-300)


def _split_large_groups(classes, freq, limit):
    group = np.zeros(len(classes), dtype=np.int64)
    gid = 0
    for k in np.unique(classes):
        members = np.flatnonzero(classes == k)
        members = members[np.argsort(-freq[members], kind='stable')]
        for start in range(0, len(members), limit):
            group[members[start:start + limit]] = gid
            gid += 1
    return group


def _discover_lexical_groups(target_embeddings, counts, vocabulary, seed=0):
    """Partition the vocabulary into balanced semantic lexical groups via ``natural_em_parameters``."""
    V = int(vocabulary)
    counts = np.asarray(counts, dtype=np.float64)
    alpha_u = min(0.5, 1.0 / math.sqrt(max(V, 1))) if V > 256 else 1.0
    freq = counts + alpha_u
    seen_idx = np.flatnonzero(counts > 0)
    target_g = max(2, min(160, int(round(math.sqrt(max(V, 4))))))
    n_clusters = max(1, min(target_g, max(len(seen_idx) // 2, 1)))
    if n_clusters < 2 or len(seen_idx) < 4:
        size = max(1, int(math.ceil(V / max(target_g, 1))))
        rank = np.empty(V, dtype=np.int64)
        rank[np.argsort(-freq, kind='stable')] = np.arange(V, dtype=np.int64)
        return rank // size

    em_dim = min(int(target_embeddings.shape[1]), 16)
    x_seen = np.asarray(target_embeddings[seen_idx, :em_dim], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    picks = np.linspace(0, len(seen_idx) - 1, n_clusters, dtype=int)
    g = x_seen[picks].copy() + rng.normal(0.0, 1e-3, size=(n_clusters, em_dim))
    root_v = np.maximum(x_seen.var(axis=0, keepdims=True), 1e-3)
    log_s = 0.5 * np.log(np.repeat(root_v, n_clusters, axis=0))
    log_c = np.full(n_clusters, -math.log(n_clusters), dtype=np.float64)
    token_w = np.log1p(counts[seen_idx])

    for _ in range(6):
        inv_v = np.exp(-2.0 * log_s)
        quad = (x_seen * x_seen) @ inv_v.T - 2.0 * x_seen @ (g * inv_v).T + (g * g * inv_v).sum(-1)[None, :]
        logits = log_c[None, :] - 0.5 * quad - log_s.sum(-1)[None, :]
        w_resp = _softmax_rows(logits) * token_w[:, None]
        bc = w_resp.sum(0)
        bu = w_resp.T @ x_seen
        bq = w_resp.T @ (x_seen * x_seen)
        log_c, g, log_s = natural_em_parameters(log_c, g, log_s, bc, bu, bq, root_v, 1e-2, 1.0, np)
        log_s = np.clip(log_s, -4.0, 3.0)

    inv_v = np.exp(-2.0 * log_s)
    quad_all = (x_seen * x_seen) @ inv_v.T - 2.0 * x_seen @ (g * inv_v).T + (g * g * inv_v).sum(-1)[None, :]
    logits_all = log_c[None, :] - 0.5 * quad_all - log_s.sum(-1)[None, :]
    classes = np.full(V, n_clusters, dtype=np.int64)
    classes[seen_idx] = logits_all.argmax(axis=1)
    limit = max(12, int(math.ceil(1.25 * math.sqrt(max(V, 4)))))
    return _split_large_groups(classes, freq, limit=limit)


def _cap_sequences(sequences, max_tokens=8192):
    kept, total = [], 0
    limit = max(64, int(max_tokens))
    for seq in (sequences or ()):
        arr = np.asarray(seq, dtype=np.int64).reshape(-1)
        if len(arr) < 2:
            continue
        rem = limit - total
        if rem <= 0:
            break
        if len(arr) - 1 > rem:
            arr = arr[:rem + 1]
        kept.append(arr)
        total += len(arr) - 1
        if total >= limit:
            break
    return kept


class _CausalTabularCursor:
    """``O(1)`` per-token causal streaming cursor querying ``ConceptModel.streaming_distribution``."""

    def __init__(self, model, ids=()):
        self.model = model
        self.encoder = model.causal_encoder
        self.state = self.encoder.initial_state() if self.encoder is not None else None
        self.ids = []
        self.snap = None
        for token in ids:
            self.observe(int(token), remember=True)

    def observe(self, token, remember=True):
        token = int(token)
        if self.encoder is None:
            self.ids.append(token)
            return
        snap, next_state = self.encoder.step_views(self.state, token, record=remember)
        self.snap = snap
        self.state = next_state
        self.ids.append(token)

    def distribution(self):
        V = self.model.vocabulary
        if self.encoder is None or self.snap is None or not getattr(self.model.model, '_stream_levels', None):
            pi = getattr(self.model.model, '_stream_pi', None)
            if pi is not None and len(pi) == V:
                return pi.copy()
            return np.full(V, 1.0 / max(V, 1), dtype=np.float64)
        x_row = self.encoder.compact_row_from_snap(self.snap)
        d_keys = self.encoder.discrete_keys_from_snap(self.snap)
        return self.model.model.streaming_distribution(
            x_row,
            discrete_keys=d_keys,
            ep_followers=self.snap.get('ep_follow'),
            ep_count=float(self.snap.get('ep_count', 0.0)),
            ep_distinct=float(self.snap.get('ep_distinct', 0.0)),
            temperature=self.model.decode_temperature,
        )


class _TabularCursor:
    """Streaming cursor for the explicit ``WindowFeatureEncoder`` tabular baseline."""

    def __init__(self, model, ids=()):
        self.model = model
        self.encoder = model.encoder
        self.state = self.encoder.initial_state()
        self.ids = []
        self.row = None
        for token in ids:
            self._step(token)

    def _step(self, token):
        self.row, self.state = self.encoder.step(self.state, int(token))
        self.ids.append(int(token))

    def distribution(self):
        if self.row is None:
            return np.full(int(self.encoder.vocabulary), 1.0 / max(int(self.encoder.vocabulary), 1))
        return np.asarray(self.model.probabilities(self.row)[0]).reshape(-1)

    def observe(self, token, remember=False):
        self._step(token)


class TabularNextTokenModel:
    """Unified tabular next-token language model built directly on :class:`ConceptModel`."""

    EMA_HORIZONS = (8, 64, 512)

    def __init__(self, vocabulary, groups=None, token_vocab=None, ngram_vocab=None,
                 segments=32, window=1_048_576, eos=0, factorized=False,
                 max_concepts=4096, seed=0, semantic=False, embeddings=None,
                 decode_temperature=1.0, embed_dim=32, multiview=None, auto_dim=True,
                 **concept_options):
        self.vocabulary = int(vocabulary)
        self.eos = int(eos)
        self.factorized = bool(factorized)
        self.semantic = bool(semantic)
        self.embeddings = None if embeddings is None else np.asarray(embeddings, np.float64)
        self.decode_temperature = max(float(decode_temperature), 1e-6)
        self.max_concepts = int(max_concepts)
        self.seed = int(seed)
        self.embed_dim = int(embed_dim)
        self.auto_dim = bool(auto_dim)
        self.concept_options = dict(concept_options)

        if multiview is None:
            use_causal_table = (not self.factorized) and (
                token_vocab is None and ngram_vocab is None and groups is None
            )
        else:
            use_causal_table = bool(multiview)
        self.multiview = use_causal_table

        self.causal_encoder: CausalTabularTextEncoder | None = None
        self._lexical_groups: np.ndarray | None = None
        self._unit_embeddings: np.ndarray | None = None
        self._doc_p90 = 0.0

        if self.multiview:
            c_opts = dict(max_concepts=self.max_concepts, seed=self.seed, covariance=False)
            c_opts.update(self.concept_options)
            self.model = ConceptModel(**c_opts)
            self.encoder = WindowFeatureEncoder(
                vocabulary, groups=groups, token_vocab=token_vocab, ngram_vocab=ngram_vocab,
                segments=segments, window=window, eos=eos,
            )
        else:
            if self.semantic and self.embeddings is None:
                raise ValueError('Per il target semantico a finestra fissa servono gli embedding dei token.')
            self.encoder = WindowFeatureEncoder(
                vocabulary, groups=groups, token_vocab=token_vocab, ngram_vocab=ngram_vocab,
                segments=segments, window=window, eos=eos,
            )
            self.model = None
        self.group_model = None
        self.token_models = {}
        self.embed_labels = []

    @property
    def multi_view_encoder(self):
        return self.causal_encoder

    def _options(self):
        base = dict(max_concepts=self.max_concepts, seed=self.seed, covariance=True)
        base.update(self.concept_options)
        return base

    def _target_width(self):
        if self.embeddings is not None:
            return max(1, min(int(self.embeddings.shape[1]), max(self.vocabulary - 1, 1)))
        req = max(4, int(self.embed_dim))
        if self.auto_dim:
            return max(4, min(self.vocabulary - 1, max(16, min(req, 32))))
        return max(4, min(req, max(self.vocabulary - 1, 4)))

    def _ensure_causal_encoder(self, sequences):
        doc_lens = [len(s) for s in sequences if len(s) >= 2]
        if doc_lens:
            self._doc_p90 = float(np.percentile(doc_lens, 90))
        if self.causal_encoder is not None:
            return self.causal_encoder

        non_empty = [np.asarray(s, np.int64).reshape(-1) for s in sequences if len(s) > 0]
        sample = np.concatenate(non_empty) if non_empty else np.zeros(0, dtype=np.int64)
        sample = sample[(sample >= 0) & (sample < self.vocabulary)]

        L = self._target_width()
        d_ctx = min(L, max(8, min(16, L // 2 if L >= 24 else L)))

        if self.embeddings is not None:
            counts = np.bincount(sample, minlength=self.vocabulary).astype(np.float64) if len(sample) else np.zeros(self.vocabulary)
            pi = (counts + 0.5) / max(float(counts.sum()) + 0.5 * self.vocabulary, 1.0)
            raw = np.asarray(self.embeddings[:, :L], dtype=np.float64)
            raw = raw - (pi[:, None] * raw).sum(0, keepdims=True)
            q_mat, _ = np.linalg.qr(np.sqrt(pi)[:, None] * raw)
            e_y = (q_mat[:, :L] / np.sqrt(pi)[:, None]).astype(np.float32)
            sal = token_salience_gates(pi, eos=self.eos)
            e_x = None
        else:
            space = build_canonical_semantic_space(
                sample, self.vocabulary, embed_dim=L, context_dim=d_ctx, eos=self.eos, seed=self.seed,
            )
            e_y = space['target_embeddings']
            e_x = space['context_embeddings']
            counts = space['counts']
            sal = space['salience']

        norms = np.maximum(np.linalg.norm(e_y.astype(np.float64), axis=1, keepdims=True), 1e-8)
        self._unit_embeddings = (e_y.astype(np.float64) / norms)
        seen_norms = norms[counts > 2]
        med_norm = max(float(np.median(seen_norms)) if len(seen_norms) else float(np.median(norms)), 1e-6)
        e_y_table = (self._unit_embeddings * (2.5 * med_norm * np.tanh(norms / (2.5 * med_norm)))).astype(np.float32)
        self._lexical_groups = _discover_lexical_groups(e_y_table, counts, self.vocabulary, seed=self.seed)
        self.causal_encoder = CausalTabularTextEncoder(
            self.vocabulary,
            target_embeddings=e_y_table,
            context_embeddings=e_x,
            salience=sal,
            ema_horizons=self.EMA_HORIZONS,
            max_local_order=3,
            anchor_dim=min(16, d_ctx),
            eos=self.eos,
            episodic=True,
        )
        self.encoder = self.causal_encoder
        return self.causal_encoder

    def _encode_causal_table(self, sequences, sample_limit=None, include_target=True):
        enc = self.causal_encoder
        x_parts, y_sem_parts, y_parts = [], [], []
        n_orders = enc.max_local_order
        dk_parts = [[] for _ in range(n_orders)]
        ec_parts, eh_parts, ed_parts = [], [], []

        for seq in (sequences or ()):
            arr = np.asarray(seq, dtype=np.int64).reshape(-1)
            if len(arr) < 2:
                continue
            views = enc.extract_views(arr)
            if sample_limit is not None:
                steps = min(int(sample_limit), len(arr) - 1)
                tgt_pos = np.unique(np.linspace(1, len(arr) - 1, steps).round().astype(np.int64))
                src_pos = tgt_pos - 1
            else:
                src_pos = np.arange(len(arr) - 1, dtype=np.int64)
                tgt_pos = src_pos + 1
            if not len(src_pos):
                continue

            x_parts.append(enc.compact_features_from_views(views, src_pos))
            y_tok = arr[tgt_pos]
            y_parts.append(y_tok)
            if include_target:
                y_sem_parts.append(enc.target_embeddings[y_tok])
            dks = enc.discrete_keys_from_views(views, src_pos)
            for j in range(n_orders):
                dk_parts[j].append(dks[j])
            ec, eh, ed = enc.ep_stats_from_views(views, src_pos)
            ec_parts.append(ec)
            eh_parts.append(eh)
            ed_parts.append(ed)

        if not x_parts:
            empty_y = np.zeros(0, dtype=np.int64)
            return dict(
                X=np.zeros((0, enc.compact_width), dtype=np.float32),
                Y=np.zeros((0, enc.target_dim), dtype=np.float32) if include_target else None,
                y=empty_y,
                discrete_keys=[np.zeros(0, dtype=np.uint64) for _ in range(n_orders)],
                ep=(np.zeros(0, np.float64), np.zeros(0, np.float64), np.zeros(0, np.float64)),
            )

        return dict(
            X=np.vstack(x_parts),
            Y=np.vstack(y_sem_parts) if include_target else None,
            y=np.concatenate(y_parts),
            discrete_keys=[np.concatenate(col) for col in dk_parts],
            ep=(np.concatenate(ec_parts), np.concatenate(eh_parts), np.concatenate(ed_parts)),
        )

    def _rows(self, sequences, max_rows=None, progress=None):
        enc = self.causal_encoder if self.causal_encoder is not None else self.encoder
        counts = [max(len(seq) - 1, 0) for seq in sequences]
        total = sum(counts)
        if max_rows and total > int(max_rows):
            chosen = []
            for count in counts:
                if not count:
                    chosen.append(np.empty(0, np.int64))
                    continue
                take = max(1, int(round(int(max_rows) * count / total)))
                take = min(take, count)
                chosen.append(np.unique(np.linspace(0, count - 1, take).round().astype(np.int64)))
        else:
            chosen = [np.arange(count, dtype=np.int64) for count in counts]
        wanted = sum(len(positions) for positions in chosen)
        done = 0
        rows, labels = [], []
        for seq, positions in zip(sequences, chosen):
            seq = np.asarray(seq, np.int64)
            if not len(positions):
                continue
            rows.append(enc.features_document(seq, positions=positions))
            labels.append(seq[positions + 1])
            done += len(positions)
            if progress is not None:
                progress(dict(phase='rows', rows=done, total=wanted))
        if not rows:
            return np.zeros((0, enc.width), np.float32), np.zeros(0, np.int64)
        return np.vstack(rows), np.concatenate(labels)

    def _fit_incremental(self, model, frame, labels, progress, bootstrap=20_000, chunk=20_000):
        model.report = progress
        first = min(len(frame), bootstrap)
        model.fit(frame.iloc[:first], labels)
        for start in range(first, len(frame), chunk):
            rho = min(0.5, max(0.05, len(frame.iloc[start:start + chunk]) / max(start + chunk, 1)))
            model.partial_fit(frame.iloc[start:start + chunk], labels, rho)
            if progress is not None:
                progress(dict(phase='update', rows=start, total=len(frame)))
        return model

    def prepare_eval_batch(self, sequences, limit=2048):
        if self.multiview and self.causal_encoder is not None:
            return self._encode_causal_table(sequences, sample_limit=limit, include_target=False)
        return None

    def eval_batch_nll(self, batch, kinds=None, state=None):
        if self.multiview and batch is not None and len(batch['y']):
            probs = self.model.streaming_target_probs(
                batch['X'], batch['y'], discrete_keys=batch['discrete_keys'], ep_stats=batch['ep'],
            )
            lp = np.log(np.maximum(probs, 1e-300))
            if kinds is not None and state is not None:
                from .media import error_by_kind
                state['nll_by_kind'] = error_by_kind(lp, batch['y'], kinds)
            return float(-lp.mean())
        return float(math.log(max(self.vocabulary, 2)))

    @staticmethod
    def _trim_causal_sequences(sequences, max_rows):
        if not max_rows:
            return sequences
        total = sum(max(len(s) - 1, 0) for s in sequences)
        if total <= int(max_rows):
            return sequences
        trimmed = []
        for s in sequences:
            if len(s) < 2:
                continue
            take = max(2, int(round(int(max_rows) * (len(s) - 1) / total)) + 1)
            trimmed.append(np.asarray(s, np.int64)[:min(len(s), take)])
        return trimmed

    def _cached_cal_table(self, calibration_sequences):
        if not calibration_sequences:
            return None
        key = (id(calibration_sequences), len(calibration_sequences))
        if getattr(self, '_cal_seq_key', None) == key and getattr(self, '_cal_seq_table', None) is not None:
            return self._cal_seq_table
        cal_enc = self._encode_causal_table(_cap_sequences(calibration_sequences, max_tokens=8192), include_target=True)
        if not len(cal_enc['y']):
            return None
        self._cal_seq_key = key
        self._cal_seq_table = cal_enc
        return cal_enc

    def fit(self, sequences, max_rows=None, progress=None, calibration_sequences=None, space_sequences=None):
        if self.multiview:
            seqs = self._trim_causal_sequences(sequences, max_rows)
            self._ensure_causal_encoder(space_sequences if space_sequences is not None else seqs)
            tr = self._encode_causal_table(seqs, include_target=True)
            if not len(tr['y']):
                self._clear_reports()
                return self
            if progress is not None:
                progress(dict(phase='rows', rows=len(tr['y']) // 2, total=len(tr['y'])))
            cal = self._cached_cal_table(calibration_sequences)
            max_lv_k = max(16, min(192, self.max_concepts // 4 if self.max_concepts >= 64 else self.max_concepts))
            self.model.fit_streaming_table(
                tr['X'], tr['Y'], tr['y'],
                vocabulary=self.vocabulary,
                groups=self._lexical_groups,
                unit_embeddings=self._unit_embeddings,
                discrete_keys=tr['discrete_keys'],
                ep_stats=tr['ep'],
                cal_table=cal,
                max_level_concepts=max_lv_k,
                immediate_cols=self.causal_encoder.immediate_width,
                progress=progress,
            )
            if progress is not None:
                progress(dict(phase='done', rows=len(tr['y']), total=len(tr['y']), concepts=self.concepts()))
            self._clear_reports()
            return self

        X, y = self._rows(sequences, max_rows=max_rows, progress=progress)
        frame = pd.DataFrame(X, columns=self.encoder.feature_names)
        self.graph_rows = frame.iloc[:2048].copy()
        if self.semantic:
            vectors = self.embeddings[y]
            self.embed_labels = [f'e{j}' for j in range(vectors.shape[1])]
            for j, label in enumerate(self.embed_labels):
                frame[label] = vectors[:, j]
            self.model = self._fit_incremental(ConceptModel(**self._options()), frame, self.embed_labels, progress)
            self._clear_reports()
            return self
        if not self.factorized or self.encoder.groups is None:
            frame['y'] = [f't{int(t)}' for t in y]
            self.model = self._fit_incremental(ConceptModel(**self._options()), frame, ['y'], progress)
            self._clear_reports()
            return self
        groups = self.encoder.groups[y]
        group_frame = frame.copy()
        group_frame['y'] = [f'g{int(g)}' for g in groups]
        self.group_model = ConceptModel(**self._options())
        self.group_model.report = progress
        self.group_model.fit(group_frame, ['y'])
        for gid in np.unique(groups):
            index = np.flatnonzero(groups == gid)
            subset = frame.iloc[index].copy()
            subset['y'] = [f't{int(t)}' for t in y[index]]
            model = ConceptModel(**self._options())
            model.report = progress
            model.fit(subset, ['y'])
            self.token_models[int(gid)] = model
        self._clear_reports()
        return self

    def partial_fit(self, sequences, max_rows=None, step=.5, progress=None, calibration_sequences=None):
        """Online additive streaming update on a new block of text without forgetting previous steps."""
        if self.multiview:
            if self.causal_encoder is None or not getattr(self.model, '_stream_levels', None):
                return self.fit(sequences, max_rows=max_rows, progress=progress, calibration_sequences=calibration_sequences)
            seqs = self._trim_causal_sequences(sequences, max_rows)
            tr = self._encode_causal_table(seqs, include_target=True)
            if not len(tr['y']):
                self._clear_reports()
                return self
            if progress is not None:
                progress(dict(phase='rows', rows=len(tr['y']) // 2, total=len(tr['y'])))
            cal = self._cached_cal_table(calibration_sequences)
            if cal is None and getattr(self.model, '_stream_cal_cache', None) is None and len(tr['y']) >= 64:
                n_cal = max(16, min(len(tr['y']) // 10, 4096))
                cut = len(tr['y']) - n_cal
                cal = dict(
                    X=tr['X'][cut:], Y=tr['Y'][cut:], y=tr['y'][cut:],
                    discrete_keys=[k[cut:] for k in tr['discrete_keys']],
                    ep=tuple(e[cut:] for e in tr['ep']),
                )
                self.model._stream_cal_cache = cal
                tr = dict(
                    X=tr['X'][:cut], Y=tr['Y'][:cut], y=tr['y'][:cut],
                    discrete_keys=[k[:cut] for k in tr['discrete_keys']],
                    ep=tuple(e[:cut] for e in tr['ep']),
                )
            self.model.update_streaming_table(
                tr['X'], tr['Y'], tr['y'],
                discrete_keys=tr['discrete_keys'],
                cal_table=cal,
                allow_growth=True,
                progress=progress,
            )
            if progress is not None:
                progress(dict(phase='done', rows=len(tr['y']), total=len(tr['y']), concepts=self.concepts()))
            self._clear_reports()
            return self

        X, y = self._rows(sequences, max_rows=max_rows, progress=progress)
        frame = pd.DataFrame(X, columns=self.encoder.feature_names)
        self.graph_rows = frame.iloc[:2048].copy()
        if self.semantic:
            vectors = self.embeddings[y]
            self.embed_labels = [f'e{j}' for j in range(vectors.shape[1])]
            for j, label in enumerate(self.embed_labels):
                frame[label] = vectors[:, j]
            if self.model is None:
                self.model = ConceptModel(**self._options())
                self.model.report = progress
                self.model.fit(frame, self.embed_labels)
            else:
                self.model.report = progress
                self.model.partial_fit(frame, self.embed_labels, step)
            self._clear_reports()
            return self
        if not self.factorized or self.encoder.groups is None:
            frame['y'] = [f't{int(t)}' for t in y]
            if self.model is None:
                self.model = ConceptModel(**self._options())
                self.model.report = progress
                self.model.fit(frame, ['y'])
            else:
                self.model.report = progress
                self.model.partial_fit(frame, ['y'], step)
            self._clear_reports()
            return self
        groups = self.encoder.groups[y]
        group_frame = frame.copy()
        group_frame['y'] = [f'g{int(g)}' for g in groups]
        if self.group_model is None:
            self.group_model = ConceptModel(**self._options())
            self.group_model.report = progress
            self.group_model.fit(group_frame, ['y'])
        else:
            self.group_model.report = progress
            self.group_model.partial_fit(group_frame, ['y'], step)
        for gid in np.unique(groups):
            index = np.flatnonzero(groups == gid)
            subset = frame.iloc[index].copy()
            subset['y'] = [f't{int(t)}' for t in y[index]]
            model = self.token_models.get(int(gid))
            if model is None:
                model = ConceptModel(**self._options())
                model.report = progress
                model.fit(subset, ['y'])
                self.token_models[int(gid)] = model
            else:
                model.report = progress
                model.partial_fit(subset, ['y'], step)
        self._clear_reports()
        return self

    def probabilities(self, row):
        if self.multiview:
            enc = self.causal_encoder
            if enc is None or not getattr(self.model, '_stream_levels', None):
                p = np.full(self.vocabulary, 1.0 / max(self.vocabulary, 1), np.float64)
                return p, np.arange(self.vocabulary)
            r = np.asarray(row, np.float32).reshape(-1)
            if len(r) == enc.compact_width:
                x_compact = r
            else:
                sl = enc.view_slices
                ema_v = {int(k.split('_')[1]): r[a:b] for k, (a, b) in sl.items() if k.startswith('ema_')}
                g_a, g_b = sl['global']
                snap_tmp = dict(local_x=r[sl['local'][0]:sl['local'][1]], ema_views=ema_v, global_x=r[g_a:g_b])
                x_compact = enc.compact_row_from_snap(snap_tmp)
            ex0 = x_compact[:enc.context_dim]
            tok0 = int(np.argmin(((enc.context_embeddings - ex0[None, :]) ** 2).sum(1)))
            d_keys = [np.uint64(tok0 + 1)] + [np.uint64(0)] * (enc.max_local_order - 1)
            dist = self.model.streaming_distribution(
                x_compact, discrete_keys=d_keys, temperature=self.decode_temperature,
            )
            return dist, np.arange(self.vocabulary)

        frame = pd.DataFrame([row], columns=self.encoder.feature_names)
        if self.semantic:
            vector = np.asarray([float(self.model.predict(frame, label)[0]) for label in self.embed_labels])
            distance = ((self.embeddings - vector[None, :]) ** 2).sum(axis=1)
            logits = -distance / (2.0 * self.decode_temperature ** 2)
            logits -= logits.max()
            probability = np.exp(logits)
            probability /= probability.sum()
            return probability, np.arange(self.encoder.vocabulary)
        if self.model is not None:
            probability, classes = self.model.predict_proba(frame, 'y')
            full = np.full(self.encoder.vocabulary, 1e-12, np.float64)
            idx = np.asarray([int(str(c)[1:]) for c in classes], np.int64)
            full[idx] = np.asarray(probability[0], np.float64)
            full /= full.sum()
            return full, np.arange(self.encoder.vocabulary)
        if self.group_model is None:
            probability = np.full(self.encoder.vocabulary, 1.0 / max(self.encoder.vocabulary, 1), np.float64)
            return probability, np.arange(self.encoder.vocabulary)
        group_p, group_classes = self.group_model.predict_proba(frame, 'y')
        probability = np.zeros(self.encoder.vocabulary, np.float64)
        for j, gid in enumerate(group_classes):
            g = int(str(gid)[1:])
            model = self.token_models.get(g)
            if model is None:
                continue
            p, classes = model.predict_proba(frame, 'y')
            probability[np.asarray([int(str(c)[1:]) for c in classes], np.int64)] += group_p[0, j] * p[0]
        probability = np.maximum(probability, 1e-12)
        probability /= probability.sum()
        return probability, np.arange(self.encoder.vocabulary)

    def predict_proba(self, sequence):
        """Return ``(probability, token_ids)`` for the next token after ``sequence``."""
        seq = np.asarray(sequence, np.int64).reshape(-1)
        if not len(seq):
            raise ValueError('Per predire il prossimo token serve almeno un token.')
        if self.multiview:
            cur = self.cursor(seq)
            return cur.distribution(), np.arange(self.vocabulary, dtype=np.int64)
        return self.probabilities(self.encoder.encode(seq, len(seq) - 1))

    def next_token(self, sequence):
        probability, classes = self.predict_proba(sequence)
        return int(np.asarray(classes)[int(np.argmax(probability))])

    def distribution(self, ids):
        probability, _ = self.predict_proba(np.asarray(ids, np.int64))
        return np.asarray(probability, np.float64).reshape(-1)

    def logp(self, ids, positions=None):
        """Return log-probabilities ``log p(ids[pos] | ids[:pos]) <= 0`` for each requested position."""
        ids = np.asarray(ids, np.int64).reshape(-1)
        pos = np.arange(1, len(ids), dtype=np.int64) if positions is None else np.asarray(positions, np.int64)
        pos = pos[(pos > 0) & (pos < len(ids))]
        if not len(pos):
            return np.zeros(0, np.float64)

        if self.multiview:
            if self.causal_encoder is None or not getattr(self.model, '_stream_levels', None):
                return np.full(len(pos), -math.log(max(self.vocabulary, 2)), dtype=np.float64)
            enc = self.causal_encoder
            views = enc.extract_views(ids)
            src_pos = pos - 1
            X = enc.compact_features_from_views(views, src_pos)
            dks = enc.discrete_keys_from_views(views, src_pos)
            ep = enc.ep_stats_from_views(views, src_pos)
            probs = self.model.streaming_target_probs(X, ids[pos], discrete_keys=dks, ep_stats=ep)
            return np.log(np.maximum(probs, 1e-300))

        rows = self.encoder.features_document(ids, positions=pos - 1)
        if self.model is not None and not self.semantic:
            frame = pd.DataFrame(rows, columns=self.encoder.feature_names)
            probs, classes = self.model.predict_proba(frame, 'y')
            col_map = {int(str(c)[1:]): j for j, c in enumerate(classes)}
            out = np.empty(len(pos), np.float64)
            floor = 1e-12 / max(self.vocabulary, 1)
            for r_i, at in enumerate(pos):
                c_j = col_map.get(int(ids[at]))
                p_val = float(probs[r_i, c_j]) if c_j is not None else floor
                out[r_i] = math.log(max(p_val, 1e-300))
            return out

        values = []
        for row, at in zip(rows, pos):
            probability = np.asarray(self.probabilities(row)[0]).reshape(-1)
            values.append(math.log(max(float(probability[int(ids[at])]), 1e-300)))
        return np.asarray(values, np.float64)

    def cursor(self, ids=()):
        if self.multiview:
            return _CausalTabularCursor(self, ids)
        return _TabularCursor(self, ids)

    prediction_cursor = cursor

    @staticmethod
    def _penalised(distribution, seen, penalty=1.0, ngram=0, stop_set=()):
        """Rewrite a distribution before the draw: repeated symbols weigh ``1/penalty``, repeated n-grams are barred.

        The short tables of a trained checkpoint are self-reinforcing: reading the symbols it has just
        written, the argmax can lock into a loop of two or three words. ``penalty`` damps every symbol
        already in the context and ``ngram`` (0 = off) removes the continuation that would repeat an
        n-gram already emitted, never removing a stop symbol.
        """
        probs = np.maximum(np.asarray(distribution, dtype=np.float64).reshape(-1), 0.0).copy()
        if penalty > 1.0 and seen:
            repeats = np.unique(np.asarray(seen, np.int64))
            repeats = repeats[(repeats >= 0) & (repeats < len(probs))]
            probs[repeats] /= penalty
        if ngram > 0 and len(seen) >= ngram:
            tail = tuple(seen[-(ngram - 1):]) if ngram > 1 else ()
            banned = {
                int(seen[i + ngram - 1])
                for i in range(len(seen) - ngram + 1)
                if tuple(seen[i:i + ngram - 1]) == tail
            }
            banned -= {int(t) for t in (stop_set or ()) if t is not None}
            if banned:
                allowed = np.ones(len(probs), bool)
                allowed[np.asarray(sorted(banned), np.int64)] = False
                if allowed.any() and float(probs[allowed].sum()) > 0.0:
                    probs[~allowed] = 0.0
        total = float(probs.sum())
        if total <= 0.0 or not np.isfinite(total):
            return distribution
        return probs / total

    def generate(self, prompt, count=None, *, steps=None, stop=(), temperature=0.0, seed=0, cursor=None,
                 repetition_penalty=1.15, no_repeat_ngram=3):
        """Generate tokens causally.

        * ``generate(ids, count, stop=..., temperature=..., seed=...)`` (service / OpenAI / probe contract):
          returns **only** the newly generated token IDs (up to ``count``, stopping on ``stop``).
        * ``generate(prompt, steps=N)`` or ``generate(prompt)`` (tabular unit-test contract):
          returns ``list(prompt) + new_tokens``.

        ``repetition_penalty`` (1.0 = off) damps the symbols already in the context and ``no_repeat_ngram``
        (0 = off) bars the n-grams that were already emitted, so that the deterministic argmax of a
        checkpoint does not lock into the self-reinforcing loops of its short tables.
        """
        return_with_prompt = count is None
        n_new = int(8 if steps is None else steps) if count is None else int(count)
        stop_set = {int(t) for t in (stop or ()) if t is not None}
        temp = float(temperature) if temperature is not None else 0.0
        rng = np.random.default_rng(int(seed))
        penalty = max(float(repetition_penalty or 1.0), 1.0)
        ngram = max(int(no_repeat_ngram or 0), 0)

        prompt_list = [int(t) for t in prompt]
        cur = self.cursor(prompt_list) if cursor is None else cursor
        produced = []
        seen = list(prompt_list)
        for _ in range(max(0, n_new)):
            dist = cur.distribution()
            if penalty > 1.0 or ngram:
                dist = self._penalised(dist, seen, penalty, ngram, stop_set)
            tok = _draw_token(dist, temperature=temp, rng=rng)
            if stop_set and tok in stop_set:
                break
            produced.append(tok)
            seen.append(tok)
            cur.observe(tok, remember=False)
        return (prompt_list + produced) if return_with_prompt else produced

    def concepts(self):
        if self.multiview:
            return [int(lv['concepts']) for lv in getattr(self.model, 'levels', ()) or ()]
        if self.model is not None and hasattr(self.model, 'statistics'):
            return [int(len(self.model.statistics.get('C', ())))]
        return []

    def context_tokens(self):
        if self.multiview:
            return 1_048_576
        return int(getattr(self.encoder, 'window', 1_048_576))

    @staticmethod
    def _entropic_gate(mass):
        m = np.asarray(mass, dtype=np.float64)
        m = m[m > 1e-12]
        if len(m) <= 1:
            return 1.0
        m = m / m.sum()
        h = float(-(m * np.log(m)).sum())
        return float(min(1.0, math.exp(h) / len(mass)))

    def describe(self, decode=None):
        """Structured telemetry of the hierarchical ``ConceptModel`` for the training UI and checkpoints."""
        if not self.multiview or self.causal_encoder is None or not getattr(self.model, 'levels', None):
            c_list = self.concepts()
            return dict(
                concepts_per_level=c_list,
                concepts_used=[float(c) for c in c_list],
                layer_gates=[1.0] * len(c_list),
                network_races=[],
                network=dict(
                    bytes=self.nbytes(),
                    parameters=int(sum(c_list) * max(getattr(self.encoder, 'width', 1), 1)),
                    layers=len(c_list),
                    groups=[(1, c) for c in c_list],
                    dim=int(getattr(self.encoder, 'width', 0)),
                ),
            )

        enc = self.causal_encoder
        lvs = self.model.levels
        c_list = [int(lv['concepts']) for lv in lvs]
        used_list = [float(lv.get('in_use', lv['concepts'])) for lv in lvs]
        gates = [round(self._entropic_gate(lv['mass']), 4) for lv in lvs]
        horizons = (
            [f'lag_0..{enc.max_local_order - 1}']
            + [f'ema_{h}' for h in enc.ema_horizons]
            + ['prefisso_intero', 'memoria_episodica']
        )
        target_dim = int(enc.target_dim)
        pred_cols = int(enc.compact_width)
        table_cols = pred_cols + target_dim
        ep_active = bool(np.isfinite(getattr(self.model, '_stream_ep_kappa', np.inf)))
        disc_active = int(sum(1 for w in getattr(self.model, '_stream_cw', ()) if np.isfinite(w)))
        concept_params = int(sum(c_list) * (2 * table_cols + getattr(self.model, '_stream_n_groups', 1)))
        space_params = int(self.vocabulary * (target_dim + enc.context_dim))
        return dict(
            concepts_per_level=c_list,
            concepts_used=used_list,
            layer_gates=gates,
            horizon_names=horizons,
            view_names=horizons,
            network_races=list(getattr(self.model, 'stream_events', ())),
            network=dict(
                bytes=self.nbytes(),
                parameters=space_params + concept_params,
                layer_parameters=concept_params,
                layer_concept_parameters=concept_params,
                layers=len(lvs),
                groups=[(1, c) for c in c_list],
                dim=target_dim,
                predictor_columns=pred_cols,
                table_columns=table_cols,
                horizon_names=horizons,
                episodic_active=ep_active,
                discrete_orders_active=disc_active,
                doc_p90=round(float(self._doc_p90), 1),
            ),
        )

    def _decode_token_label(self, tok_id, decode):
        if decode is None:
            return f't{int(tok_id)}'
        try:
            txt = str(decode([int(tok_id)])).replace('\n', '↵').strip()
            return txt if txt else f'#{int(tok_id)}'
        except Exception:
            return f't{int(tok_id)}'

    def _concept_token_labels(self, level_idx, concept_idx, decode, k_words=3):
        enc = self.causal_encoder
        slv = self.model._stream_levels[level_idx]
        s = slv['s']
        c_val = max(float(s['C'][concept_idx]), 1e-12)
        d_ctx = enc.context_dim
        dx = self.model._stream_dx

        # Context tokens recognized by this concept (nearest in lag-0 context space)
        mu_x0 = (s['U'][concept_idx, :d_ctx] / c_val) * self.model._stream_std[:d_ctx]
        if level_idx == 0:
            mu_x0 = mu_x0 + self.model._stream_mean[:d_ctx]
        ctx_scores = enc.context_embeddings @ mu_x0.astype(np.float32)
        if 0 <= self.eos < len(ctx_scores):
            ctx_scores = ctx_scores.copy()
            ctx_scores[self.eos] = -np.inf
        enter_ids = np.argsort(-ctx_scores)[:k_words]
        enters = [self._decode_token_label(int(i), decode) for i in enter_ids]

        # Predicted next tokens from concept's categorical follower statistics / target semantic centre
        Nv = slv.get('Nv')
        if Nv is not None and float(Nv[concept_idx].sum()) > 1e-3:
            pi = getattr(self.model, '_stream_pi', None)
            row_nv = Nv[concept_idx].astype(np.float64)
            score_v = row_nv / np.maximum(pi, 1e-6) ** 0.35 if pi is not None else row_nv
            if 0 <= self.eos < len(score_v):
                score_v[self.eos] = -np.inf
            fol_ids = np.argsort(-score_v)[:k_words]
        else:
            mu_y = (s['U'][concept_idx, dx:] / c_val) * self.model._stream_std[dx:]
            if level_idx == 0:
                mu_y = mu_y + self.model._stream_mean[dx:]
            score_v = enc.target_embeddings @ mu_y.astype(np.float32)
            if 0 <= self.eos < len(score_v):
                score_v[self.eos] = -np.inf
            fol_ids = np.argsort(-score_v)[:k_words]
        follows = [self._decode_token_label(int(i), decode) for i in fol_ids]
        return enters, follows

    def graph(self, top=64, decode=None):
        """Build the inspectable multi-level DAG of general & residual concepts directly from ``ConceptModel.levels``."""
        if self.multiview:
            lvs = getattr(self.model, 'levels', None) or []
            if not lvs or self.causal_encoder is None or not getattr(self.model, '_stream_levels', None):
                return {}
            n_layers = len(lvs)
            per_layer = max(6, min(16, max(int(top) // max(n_layers, 1), 6)))
            nodes = []
            edges = []
            selected_by_layer = {}

            for li, lv in enumerate(lvs):
                layer = int(lv['depth'])
                masses = np.asarray(lv['mass'], dtype=np.float64)
                if not len(masses):
                    continue
                chosen = np.argsort(-masses)[:min(per_layer, len(masses))]
                selected_by_layer[layer] = {int(k) for k in chosen}
                role = 'concetto generale' if layer == 1 else f'concetto residuo L{layer}'
                for k in chosen:
                    k_int = int(k)
                    enters, follows = self._concept_token_labels(li, k_int, decode)
                    nodes.append(dict(
                        id=f'L{layer}_C{k_int}',
                        group=1,
                        layer=layer,
                        concept=k_int,
                        mass=float(masses[k_int]),
                        role=role,
                        enters=enters,
                        follows=follows,
                        examples=enters[:2] + follows[:2],
                        heads=1,
                    ))

                # Intra-layer hesitation edges from ConceptModel._edges
                for a, b, w in (lv.get('edges') or ()):
                    a, b = int(a), int(b)
                    if a in selected_by_layer[layer] and b in selected_by_layer[layer] and a != b and float(w) > 1e-3:
                        edges.append(dict(
                            source=f'L{layer}_C{a}',
                            target=f'L{layer}_C{b}',
                            weight=float(w),
                            kind='legge',
                        ))

                # Inter-layer multi-parent specialization edges from ConceptModel.levels[li]['parents']
                parents = lv.get('parents')
                if layer > 1 and parents is not None and (layer - 1) in selected_by_layer:
                    p_mat = np.asarray(parents, dtype=np.float64)
                    parent_masses = np.asarray(lvs[li - 1]['mass'], dtype=np.float64)
                    prev_sel = selected_by_layer[layer - 1]
                    for c_int in selected_by_layer[layer]:
                        col = p_mat[:, c_int]
                        top_p = np.argsort(-col)
                        added_for_child = 0
                        for p_idx in top_p:
                            p_int = int(p_idx)
                            if p_int not in prev_sel:
                                continue
                            share = float(col[p_int])
                            if share < 0.06 and added_for_child >= 1:
                                break
                            if share <= 1e-3:
                                break
                            lift = share / max(float(parent_masses[p_int]), 1e-6)
                            edges.append(dict(
                                source=f'L{layer - 1}_C{p_int}',
                                target=f'L{layer}_C{c_int}',
                                weight=float(share * masses[c_int]),
                                parent_share=share,
                                lift=float(lift),
                                kind='porta a',
                            ))
                            added_for_child += 1
                            if added_for_child >= 4:
                                break

            total_concepts = int(sum(int(lv['concepts']) for lv in lvs))
            return dict(nodes=nodes, edges=edges, shown=len(nodes), total=total_concepts)

        if self.model is None or not hasattr(self.model, 'statistics') or not hasattr(self.model, 'assignments'):
            return {}
        s = self.model.statistics
        masses = np.asarray(s['C'], np.float64)
        if not len(masses):
            return {}
        limit = max(2, min(int(top), len(masses)))
        chosen = np.argsort(-masses)[:limit]
        rank = {int(index): place for place, index in enumerate(chosen)}
        names = list(getattr(self, 'graph_rows', None).columns) if getattr(self, 'graph_rows', None) is not None else []
        usable = [j for j, name in enumerate(names) if name not in self.embed_labels and name != 'y']
        nodes = []
        for place, index in enumerate(chosen):
            centres = np.asarray(s['U'][index], np.float64)
            features = [names[j] for j in sorted(usable, key=lambda j: -abs(centres[j]))[:5]] if names else []
            nodes.append(dict(id=f'c{int(index)}', group=1, layer=int(place // 8) + 1, concept=int(index),
                              mass=float(masses[index] / max(masses.sum(), 1e-12)),
                              role='concetto', enters=features[:2], follows=features[2:4], examples=features, heads=1))
        edges = []
        sample = getattr(self, 'graph_rows', None)
        if sample is not None and len(sample):
            try:
                t = self.model.assignments(sample)
                low, high, weight = self.model._edges(t)
                for a, b, w in zip(low, high, weight):
                    a, b = int(a), int(b)
                    if a in rank and b in rank and a != b:
                        edges.append(dict(source=f'c{a}', target=f'c{b}', weight=float(w), kind='legge insieme'))
            except Exception:
                edges = []
        return dict(nodes=nodes, edges=edges, shown=len(nodes), total=int(len(masses)))

    def explain(self, prompt_ids, produced_ids, decode):
        """Trace each generated token across the discovered ``ConceptModel`` layers and per-document episodic cues."""
        if not self.multiview or self.causal_encoder is None or not getattr(self.model, '_stream_levels', None):
            return None
        prompt_list = [int(t) for t in prompt_ids]
        prod_list = [int(t) for t in produced_ids]
        if not prompt_list or not prod_list:
            return None
        full = np.asarray(prompt_list + prod_list, dtype=np.int64)
        enc = self.causal_encoder
        views = enc.extract_views(full, include_sources=True)
        words = [str(decode([int(t)])) for t in full]
        g_info = self.graph(top=64, decode=decode)
        names = {
            n['id']: f"{', '.join((n.get('enters') or ())[:2])} → {', '.join((n.get('follows') or ())[:2])}"
            for n in (g_info.get('nodes') or ())
        }

        ep_kappa = float(getattr(self.model, '_stream_ep_kappa', np.inf))
        pi = self.model._stream_pi
        steps_out = []

        all_dkeys = enc.discrete_keys_from_views(views)
        for step_idx in range(len(prod_list)):
            pos = len(prompt_list) + step_idx
            src = pos - 1
            tok = int(full[pos])
            x_row = enc.compact_features_from_views(views, np.array([src], dtype=np.int64))[0]
            d_keys = [arr[src] for arr in all_dkeys]
            ep_fol = views['ep_follow'][src] if views.get('ep_follow') else None
            ep_cnt = float(views['ep_count'][src])
            ep_dist = float(views['ep_distinct'][src])
            dist, walk = self.model.streaming_distribution(
                x_row,
                discrete_keys=d_keys,
                ep_followers=ep_fol,
                ep_count=ep_cnt,
                ep_distinct=ep_dist,
                temperature=1.0,
                return_walk=True,
            )

            # Salient causal prefix positions read at src
            cand_pos = []
            for lag_off, w_base in ((0, 1.0), (1, 0.7), (2, 0.45)):
                j = src - lag_off
                if j >= 0:
                    cand_pos.append((j, w_base))
            if src > 3:
                early = full[:src - 2]
                sal_scores = enc.salience[early]
                for idx_s in np.argsort(-sal_scores)[:3]:
                    cand_pos.append((int(idx_s), float(0.35 * sal_scores[idx_s])))
            tot_w = max(sum(w for _, w in cand_pos), 1e-6)
            looked = [[int(j), round(float(w / tot_w), 4)] for j, w in cand_pos[:6]]

            levels_out = []
            prev_p_tok = float(pi[tok])
            for w_lv in walk:
                l_num = int(w_lv['level'])
                t1 = w_lv['t']
                p_lv = w_lv['dist']
                best_k = int(np.argmax(t1))
                cid = f'L{l_num}_C{best_k}'
                if cid not in names:
                    ent, fol = self._concept_token_labels(l_num - 1, best_k, decode)
                    names[cid] = f"{', '.join(ent[:2])} → {', '.join(fol[:2])}"
                top3 = np.argsort(-p_lv)[:3]
                says = [(str(decode([int(ti)])), float(p_lv[int(ti)])) for ti in top3]
                cur_p_tok = float(p_lv[tok])
                effect = float(math.log(max(cur_p_tok, 1e-300)) - math.log(max(prev_p_tok, 1e-300)))
                prev_p_tok = cur_p_tok
                levels_out.append(dict(
                    level=l_num,
                    says=says,
                    effect=effect,
                    lit=[dict(
                        id=cid,
                        membership=float(t1[best_k]),
                        looked=looked,
                        held=looked[:2],
                    )],
                ))

            srcs = views['ep_sources'][src] if views.get('ep_sources') and views['ep_sources'][src] else []
            if ep_cnt > 0.0 and np.isfinite(ep_kappa) and srcs:
                w_ep = ep_kappa * max(ep_dist, 1.0)
                mem_weight = float(ep_cnt / max(ep_cnt + w_ep, 1e-12))
                src_pairs = [[int(j), round(1.0 / len(srcs), 4)] for j in srcs[:6]]
            else:
                mem_weight = 0.0
                src_pairs = []

            steps_out.append(dict(
                position=pos,
                token=tok,
                logp=float(math.log(max(float(dist[tok]), 1e-300))),
                levels=levels_out,
                memory=dict(weight=mem_weight, sources=src_pairs),
            ))

        return dict(words=words, prompt_length=len(prompt_list), steps=steps_out, names=names)

    def _to_safetensors_dict(self):
        cm = self.model
        enc = self.causal_encoder
        fitted = enc is not None and bool(getattr(cm, '_stream_levels', None))
        meta = dict(
            format='acan-unified-tabular-concept-model/v2',
            vocabulary=self.vocabulary,
            eos=self.eos,
            max_concepts=self.max_concepts,
            seed=self.seed,
            embed_dim=self.embed_dim,
            auto_dim=self.auto_dim,
            decode_temperature=self.decode_temperature,
            concept_options=self.concept_options,
            fitted=fitted,
            doc_p90=float(self._doc_p90),
        )
        tensors = {}
        if fitted:
            meta.update(
                ema_horizons=list(enc.ema_horizons),
                max_local_order=int(enc.max_local_order),
                anchor_dim=int(enc.anchor_dim),
                episodic=bool(enc.episodic),
                rows=int(cm.rows),
                dx=int(cm._stream_dx),
                dy=int(cm._stream_dy),
                max_k=int(cm._stream_max_k),
                cw=[None if not np.isfinite(w) else float(w) for w in cm._stream_cw],
                ep_kappa=None if not np.isfinite(cm._stream_ep_kappa) else float(cm._stream_ep_kappa),
                last_cal_nll=cm._stream_last_cal_nll,
                n_levels=len(cm._stream_levels),
                n_tables=len(cm._stream_tables),
                level_params=[
                    dict(
                        gk=float(lv['gk']),
                        tk=float(lv['tk']),
                        inv_scale=float(lv['inv_scale']),
                        eta=float(lv['eta']),
                        has_nv=bool(lv.get('Nv') is not None),
                        pair_criterion=float(cm.levels[i]['pair_criterion']) if i < len(cm.levels) else 0.0,
                        in_use=float(cm.levels[i]['in_use']) if i < len(cm.levels) else float(len(lv['s']['C'])),
                        edges=list(cm.levels[i]['edges']) if i < len(cm.levels) else [],
                    )
                    for i, lv in enumerate(cm._stream_levels)
                ],
                stream_events=list(getattr(cm, 'stream_events', ())),
            )
            tensors['enc.target_embeddings'] = np.ascontiguousarray(enc.target_embeddings, dtype=np.float32)
            tensors['enc.context_embeddings'] = np.ascontiguousarray(enc.context_embeddings, dtype=np.float32)
            tensors['enc.salience'] = np.ascontiguousarray(enc.salience, dtype=np.float32)
            tensors['cm.tok_counts'] = np.ascontiguousarray(cm._stream_tok_counts, dtype=np.float64)
            tensors['cm.groups'] = np.ascontiguousarray(cm._stream_groups, dtype=np.int64)
            tensors['cm.mean'] = np.ascontiguousarray(cm._stream_mean, dtype=np.float64)
            tensors['cm.std'] = np.ascontiguousarray(cm._stream_std, dtype=np.float64)
            tensors['cm.w_obs'] = np.ascontiguousarray(cm._stream_w_obs, dtype=np.float64)
            tensors['cm.w_train'] = np.ascontiguousarray(cm._stream_w_train, dtype=np.float64)
            if cm._stream_unit_emb is not None:
                tensors['cm.unit_emb'] = np.ascontiguousarray(cm._stream_unit_emb, dtype=np.float64)

            for i, lv in enumerate(cm._stream_levels):
                for key in ('C', 'U', 'Q', 'PV'):
                    tensors[f'lv.{i}.{key}'] = np.ascontiguousarray(lv['s'][key], dtype=np.float64)
                tensors[f'lv.{i}.Ng'] = np.ascontiguousarray(lv['Ng'], dtype=np.float32)
                if lv.get('Nv') is not None:
                    tensors[f'lv.{i}.Nv'] = np.ascontiguousarray(lv['Nv'], dtype=np.float32)
                if i < len(cm.levels) and cm.levels[i].get('parents') is not None:
                    tensors[f'lv.{i}.parents'] = np.ascontiguousarray(cm.levels[i]['parents'], dtype=np.float64)

            for idx, tab in enumerate(cm._stream_tables):
                tensors[f'tab.{idx}.keys_i64'] = np.ascontiguousarray(tab.keys.view(np.int64), dtype=np.int64)
                tensors[f'tab.{idx}.C'] = np.ascontiguousarray(tab.C)
                tensors[f'tab.{idx}.cells'] = np.ascontiguousarray(tab.cells, dtype=np.int64)
                tensors[f'tab.{idx}.counts'] = np.ascontiguousarray(tab.counts)

        meta_bytes = json.dumps(meta, ensure_ascii=False).encode('utf-8')
        tensors['tabular_concept_model.meta'] = np.frombuffer(meta_bytes, dtype=np.uint8).copy()
        return tensors

    @classmethod
    def _from_safetensors_dict(cls, tensors):
        meta_arr = tensors['tabular_concept_model.meta'] if 'tabular_concept_model.meta' in tensors else tensors['meta_json']
        meta = json.loads(meta_arr.tobytes().decode('utf-8'))
        obj = cls(
            int(meta['vocabulary']),
            eos=int(meta.get('eos', 0)),
            max_concepts=int(meta.get('max_concepts', 4096)),
            seed=int(meta.get('seed', 0)),
            semantic=True,
            embed_dim=int(meta.get('embed_dim', 32)),
            decode_temperature=float(meta.get('decode_temperature', 1.0)),
            multiview=True,
            auto_dim=bool(meta.get('auto_dim', True)),
            **(meta.get('concept_options') or {}),
        )
        obj._doc_p90 = float(meta.get('doc_p90', 0.0))
        if not meta.get('fitted'):
            return obj

        enc = CausalTabularTextEncoder(
            obj.vocabulary,
            target_embeddings=tensors['enc.target_embeddings'],
            context_embeddings=tensors['enc.context_embeddings'],
            salience=tensors['enc.salience'],
            ema_horizons=tuple(meta.get('ema_horizons') or cls.EMA_HORIZONS),
            max_local_order=int(meta.get('max_local_order', 3)),
            anchor_dim=int(meta.get('anchor_dim', 16)),
            eos=obj.eos,
            episodic=bool(meta.get('episodic', True)),
        )
        obj.causal_encoder = enc
        obj.encoder = enc

        cm = obj.model
        V = obj.vocabulary
        cm.rows = int(meta.get('rows', 0))
        cm._stream_vocab = V
        cm._stream_dx = int(meta['dx'])
        cm._stream_dy = int(meta['dy'])
        cm._stream_dtot = cm._stream_dx + cm._stream_dy
        cm._stream_max_k = int(meta.get('max_k', 96))
        cm._stream_cal_cache = None
        cm.stream_events = list(meta.get('stream_events') or ())

        groups = tensors['cm.groups'].astype(np.int64)
        obj._lexical_groups = groups
        cm._stream_groups = groups
        cm._stream_n_groups = int(groups.max()) + 1
        cm._stream_members = [np.flatnonzero(groups == g) for g in range(cm._stream_n_groups)]
        cm._stream_grp_order = np.argsort(groups, kind='stable')
        sorted_g = groups[cm._stream_grp_order]
        chg = np.flatnonzero(np.r_[True, sorted_g[1:] != sorted_g[:-1]])
        cm._stream_grp_cuts = chg
        cm._stream_grp_nonempty = sorted_g[chg]
        cm._stream_unit_emb = tensors.get('cm.unit_emb')
        obj._unit_embeddings = cm._stream_unit_emb

        cm._stream_tok_counts = tensors['cm.tok_counts'].astype(np.float64)
        cm._stream_sync_unigram(np.empty(0, dtype=np.int64))
        cm._stream_mean = tensors['cm.mean'].astype(np.float64)
        cm._stream_std = tensors['cm.std'].astype(np.float64)
        cm._stream_rec_mask = np.zeros(cm._stream_dtot, dtype=bool)
        cm._stream_rec_mask[:cm._stream_dx] = True
        cm._stream_w_obs = tensors['cm.w_obs'].astype(np.float64)
        cm._stream_w_train = tensors['cm.w_train'].astype(np.float64)
        cm._stream_cw = [np.inf if w is None else float(w) for w in (meta.get('cw') or ())]
        ep_k = meta.get('ep_kappa')
        cm._stream_ep_kappa = np.inf if ep_k is None else float(ep_k)
        cm._stream_last_cal_nll = meta.get('last_cal_nll')

        cm._stream_levels = []
        cm.levels = []
        for i, lp in enumerate(meta.get('level_params') or ()):
            s = {key: tensors[f'lv.{i}.{key}'].astype(np.float64) for key in ('C', 'U', 'Q', 'PV')}
            Ng = tensors[f'lv.{i}.Ng'].astype(np.float32)
            Nv = tensors[f'lv.{i}.Nv'].astype(np.float32) if lp.get('has_nv') and f'lv.{i}.Nv' in tensors else None
            lv_dict = dict(
                s=s, Ng=Ng, Nv=Nv,
                gk=float(lp['gk']), tk=float(lp['tk']),
                inv_scale=float(lp['inv_scale']), eta=float(lp['eta']),
            )
            cm._stream_levels.append(lv_dict)
            tot_c = max(float(s['C'].sum()), 1e-12)
            parents = tensors[f'lv.{i}.parents'].astype(np.float64) if f'lv.{i}.parents' in tensors else None
            edges = [(int(e[0]), int(e[1]), float(e[2])) for e in (lp.get('edges') or ())]
            cm.levels.append(dict(
                depth=i + 1,
                concepts=int(len(s['C'])),
                pair_criterion=float(lp.get('pair_criterion', 0.0)),
                score=float(-cm._stream_last_cal_nll) if cm._stream_last_cal_nll is not None else 0.0,
                mass=s['C'] / tot_c,
                in_use=float(lp.get('in_use', len(s['C']))),
                parents=parents,
                edges=edges,
                statistics=s,
                gk=lv_dict['gk'],
                tk=lv_dict['tk'],
                inv_scale=lv_dict['inv_scale'],
                eta=lv_dict['eta'],
            ))
        if cm._stream_levels:
            cm.statistics = cm._stream_levels[-1]['s']
            cm.edges = cm.levels[-1]['edges']

        cm._stream_tables = []
        for idx in range(int(meta.get('n_tables', 0))):
            keys_u64 = tensors[f'tab.{idx}.keys_i64'].astype(np.int64).view(np.uint64).copy()
            c_arr = tensors[f'tab.{idx}.C'].astype(np.int64)
            cells = tensors[f'tab.{idx}.cells'].astype(np.int64)
            cnts = tensors[f'tab.{idx}.counts'].astype(np.int64)
            cm._stream_tables.append(Table(keys_u64, c_arr, cells, cnts, V))

        reading = ConditionalReading(V)
        reading.prior = cm._stream_pi.copy()
        for idx, (tab, kw) in enumerate(zip(cm._stream_tables, cm._stream_cw)):
            if np.isfinite(kw) and len(tab.keys):
                reading.levels.append((f'k{idx + 1}', tab, float(kw)))
        cm.category_regions = {'y': reading}
        return obj

    def nbytes(self):
        if self.multiview:
            tensors = self._to_safetensors_dict()
            return int(sum(np.asarray(v).nbytes for v in tensors.values()))
        import pickle
        self._clear_reports()
        return len(pickle.dumps(self, protocol=pickle.HIGHEST_PROTOCOL))

    def _clear_reports(self):
        for model in (self.model, self.group_model, *self.token_models.values()):
            if model is not None and hasattr(model, 'report'):
                model.report = None

    @staticmethod
    def _save_safetensors_native(tensors, path):
        import struct
        np_to_st = {
            np.dtype('uint8'): 'U8', np.dtype('int8'): 'I8',
            np.dtype('uint16'): 'U16', np.dtype('int16'): 'I16',
            np.dtype('int32'): 'I32', np.dtype('int64'): 'I64',
            np.dtype('uint32'): 'U32', np.dtype('uint64'): 'U64',
            np.dtype('float32'): 'F32', np.dtype('float64'): 'F64',
            np.dtype('bool'): 'BOOL',
        }
        header = {}
        chunks = []
        offset = 0
        for name in sorted(tensors.keys()):
            arr = np.ascontiguousarray(tensors[name])
            st_dt = np_to_st.get(arr.dtype.newbyteorder('='))
            if st_dt is None:
                arr = np.ascontiguousarray(arr, dtype=np.float64)
                st_dt = 'F64'
            if arr.dtype.byteorder == '>' or (arr.dtype.byteorder == '=' and struct.pack('<H', 1) != struct.pack('=H', 1)):
                arr = arr.astype(arr.dtype.newbyteorder('<'))
            raw = arr.tobytes()
            end = offset + len(raw)
            header[name] = {'dtype': st_dt, 'shape': list(arr.shape), 'data_offsets': [offset, end]}
            chunks.append(raw)
            offset = end
        hdr_bytes = json.dumps(header, separators=(',', ':')).encode('utf-8')
        pad = (-len(hdr_bytes)) % 8
        if pad:
            hdr_bytes += b' ' * pad
        if (len(hdr_bytes) & 0xFF) == 0x80:
            hdr_bytes += b'        '
        with open(path, 'wb') as stream:
            stream.write(struct.pack('<Q', len(hdr_bytes)))
            stream.write(hdr_bytes)
            for raw in chunks:
                stream.write(raw)

    @staticmethod
    def _load_safetensors_native(path):
        import struct
        st_to_np = {
            'U8': '<u1', 'I8': '<i1', 'U16': '<u2', 'I16': '<i2', 'I32': '<i4', 'I64': '<i8',
            'U32': '<u4', 'U64': '<u8', 'F32': '<f4', 'F64': '<f8', 'BOOL': '|b1',
        }
        with open(path, 'rb') as stream:
            n_hdr = struct.unpack('<Q', stream.read(8))[0]
            header = json.loads(stream.read(n_hdr).decode('utf-8'))
            body = stream.read()
        out = {}
        for name, info in header.items():
            if name == '__metadata__':
                continue
            beg, end = info['data_offsets']
            dt = np.dtype(st_to_np[info['dtype']])
            count = (end - beg) // dt.itemsize
            out[name] = np.frombuffer(body, dtype=dt, offset=beg, count=count).reshape(info['shape']).copy()
        return out

    def save(self, path):
        self._clear_reports()
        if self.multiview:
            tensors = self._to_safetensors_dict()
            self._save_safetensors_native(tensors, path)
            return path
        import pickle
        with open(path, 'wb') as stream:
            pickle.dump(self, stream, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as stream:
            head = stream.read(9)
        is_safetensors = (
            len(head) == 9
            and head[8:9] == b'{'
            and 2 <= int.from_bytes(head[:8], 'little') <= 64_000_000
        )
        if is_safetensors:
            try:
                from safetensors.numpy import load_file
                tensors = load_file(str(path))
            except ImportError:
                tensors = cls._load_safetensors_native(path)
            return cls._from_safetensors_dict(tensors)
        import pickle
        with open(path, 'rb') as stream:
            return pickle.load(stream)


def train_tabular_next_token(sequences, vocabulary, embed_dim=32, semantic=True, max_rows=None,
                             progress=None, calibration_sequences=None, space_sequences=None, **options):
    """Train the unified ``ConceptModel`` tabular next-token model on ``sequences``."""
    options = dict(options)
    use_causal = (
        options.get('multiview') is True
        or (
            semantic
            and options.get('multiview') is not False
            and not options.get('factorized')
            and options.get('token_vocab') is None
            and options.get('ngram_vocab') is None
            and options.get('groups') is None
        )
    )
    if use_causal:
        for legacy_key in ('token_vocab', 'ngram_vocab', 'segments', 'window', 'groups'):
            options.pop(legacy_key, None)
        model = TabularNextTokenModel(
            vocabulary, semantic=True, embed_dim=embed_dim, multiview=True, **options,
        )
        model.fit(
            sequences, max_rows=max_rows, progress=progress,
            calibration_sequences=calibration_sequences, space_sequences=space_sequences,
        )
        return model

    from .unified_concept_lm import build_token_space
    train_ids = np.concatenate([np.asarray(seq, np.int64) for seq in sequences])
    embeddings = build_token_space(train_ids, vocabulary, embed_dim, eos=0)[0] if semantic else None
    model = TabularNextTokenModel(vocabulary, semantic=semantic, embeddings=embeddings, embed_dim=embed_dim, **options)
    model.fit(sequences, max_rows=max_rows, progress=progress)
    return model
