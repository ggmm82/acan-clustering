"""A pure tabular next-token model: text window -> row -> tabular concept model.

There is no local encoder, no ConceptLevel, no lexical/episodic memory and no morphogenesis:
for every position the prefix is converted into a fixed tabular row by
:class:`acan.lm.tabular_text.WindowFeatureEncoder`, and the tabular ``ConceptModel`` learns
``p(next token | row)``.  With ``factorized=True`` the target is split into the lexical group and
then the token inside the group, so the tabular model remains practical with a 32k vocabulary.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from acan.core.concepts import ConceptModel
from .tabular_text import WindowFeatureEncoder


class _TabularCursor:
    """Minimal streaming cursor: the row is rebuilt from the prefix at each step."""

    def __init__(self, model, ids=()):
        self.model = model
        self.ids = [int(t) for t in ids]

    def distribution(self):
        return self.model.distribution(self.ids)

    def observe(self, token, remember=False):
        self.ids.append(int(token))


class TabularNextTokenModel:
    """Pure tabular language model: one row per position, target the next token."""

    def __init__(self, vocabulary, groups=None, token_vocab=None, ngram_vocab=None,
                 segments=16, window=1_000_000, eos=0, factorized=False,
                 max_concepts=256, seed=0, semantic=False, embeddings=None,
                 decode_temperature=1.0, **concept_options):
        self.encoder = WindowFeatureEncoder(
            vocabulary, groups=groups, token_vocab=token_vocab, ngram_vocab=ngram_vocab,
            segments=segments, window=window, eos=eos,
        )
        self.factorized = bool(factorized)
        self.semantic = bool(semantic)
        self.embeddings = None if embeddings is None else np.asarray(embeddings, np.float64)
        self.decode_temperature = max(float(decode_temperature), 1e-6)
        if self.semantic and self.embeddings is None:
            raise ValueError('Per il target semantico servono gli embedding dei token.')
        self.max_concepts = int(max_concepts)
        self.seed = int(seed)
        self.concept_options = dict(concept_options)
        self.model = None
        self.group_model = None
        self.token_models = {}
        self.embed_labels = []

    def _options(self):
        base = dict(max_concepts=self.max_concepts, seed=self.seed, covariance=True)
        base.update(self.concept_options)
        return base

    def _rows(self, sequences):
        rows, labels = [], []
        for seq in sequences:
            features = self.encoder.features_document(seq)
            rows.append(features[:-1])
            labels.append(np.asarray(seq, np.int64)[1:])
        return np.vstack(rows), np.concatenate(labels)

    def fit(self, sequences):
        X, y = self._rows(sequences)
        frame = pd.DataFrame(X, columns=self.encoder.feature_names)
        if self.semantic:
            vectors = self.embeddings[y]
            self.embed_labels = [f'e{j}' for j in range(vectors.shape[1])]
            for j, label in enumerate(self.embed_labels):
                frame[label] = vectors[:, j]
            self.model = ConceptModel(**self._options())
            self.model.fit(frame, self.embed_labels)
            return self
        if not self.factorized or self.encoder.groups is None:
            frame['y'] = [f't{int(t)}' for t in y]
            self.model = ConceptModel(**self._options())
            self.model.fit(frame, ['y'])
            return self
        groups = self.encoder.groups[y]
        group_frame = frame.copy()
        group_frame['y'] = [f'g{int(g)}' for g in groups]
        self.group_model = ConceptModel(**self._options())
        self.group_model.fit(group_frame, ['y'])
        for gid in np.unique(groups):
            index = np.flatnonzero(groups == gid)
            subset = frame.iloc[index].copy()
            subset['y'] = [f't{int(t)}' for t in y[index]]
            model = ConceptModel(**self._options())
            model.fit(subset, ['y'])
            self.token_models[int(gid)] = model
        return self

    def predict_proba(self, sequence):
        row = self.encoder.encode(sequence)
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
            return probability, np.asarray([int(str(c)[1:]) for c in classes])
        if self.group_model is None:
            probability = np.zeros(self.encoder.vocabulary)
            probability[int(sequence[-1])] = 1.0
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
        return probability, np.arange(self.encoder.vocabulary)

    def next_token(self, sequence):
        probability, classes = self.predict_proba(sequence)
        return int(np.asarray(classes)[int(np.argmax(probability))])

    def distribution(self, ids):
        probability, _ = self.predict_proba(np.asarray(ids, np.int64))
        return probability

    def logp(self, ids, positions=None):
        ids = np.asarray(ids, np.int64)
        pos = np.arange(1, len(ids)) if positions is None else np.asarray(positions, np.int64)
        values = []
        for at in pos:
            if at <= 0 or at >= len(ids):
                continue
            values.append(-np.log(max(float(self.distribution(ids[:at])[int(ids[at])]), 1e-300)))
        return np.asarray(values, np.float64)

    def nbytes(self):
        import pickle
        return len(pickle.dumps(self, protocol=pickle.HIGHEST_PROTOCOL))

    def concepts(self):
        return []

    def cursor(self, ids):
        return _TabularCursor(self, ids)

    def generate(self, prompt, steps=8):
        sequence = [int(t) for t in prompt]
        for _ in range(max(0, int(steps))):
            sequence.append(self.next_token(sequence))
        return sequence

    def save(self, path):
        import pickle
        with open(path, 'wb') as stream:
            pickle.dump(self, stream, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @classmethod
    def load(cls, path):
        import pickle
        with open(path, 'rb') as stream:
            return pickle.load(stream)


def train_tabular_next_token(sequences, vocabulary, embed_dim=16, semantic=True, **options):
    """Train the pure tabular model locally: PPMI token space, rows per position, semantic target."""
    from .unified_concept_lm import build_token_space
    train_ids = np.concatenate([np.asarray(seq, np.int64) for seq in sequences])
    embeddings = build_token_space(train_ids, vocabulary, embed_dim, eos=0)[0] if semantic else None
    model = TabularNextTokenModel(vocabulary, semantic=semantic, embeddings=embeddings, **options)
    model.fit(sequences)
    return model
