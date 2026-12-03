"""A tabular encoding of a variable-length token sequence.

The tabular model sees rows of features, not sequences.  This module turns a sequence into one
fixed row that keeps both the global content and the local/structured order:

* hashed token and group counts (what the sequence talks about);
* hashed n-gram counts (the local order);
* a fixed number of contiguous segments, in order, each summarized by the mean token embedding,
  the mean local context state of ``UnifiedConceptLM`` and (optionally) the mean concept
  responsibilities;
* the global mean embedding, local state and concept responsibilities;
* a few document statistics.

The row has the same length for 10 tokens and for 1,000,000 tokens, so it can feed the tabular
``ConceptModel`` directly.  The encoding is lossy by construction: it keeps local and segment-level
order, not the position of every token; a dependency on an arbitrary position needs a sequence
encoder (attention/SSM/retrieval), not this module.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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

