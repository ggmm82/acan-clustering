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
    """Streaming cursor: one encoder step per token, so generation does not re-read the prefix."""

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
    """Pure tabular language model: one row per position, target the next token."""

    def __init__(self, vocabulary, groups=None, token_vocab=None, ngram_vocab=None,
                 segments=32, window=1_048_576, eos=0, factorized=False,
                 max_concepts=4096, seed=0, semantic=False, embeddings=None,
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

    def _rows(self, sequences, max_rows=None, progress=None):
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
            rows.append(self.encoder.features_document(seq, positions=positions))
            labels.append(seq[positions + 1])
            done += len(positions)
            if progress is not None:
                progress(dict(phase='rows', rows=done, total=wanted))
        return np.vstack(rows), np.concatenate(labels)

    def _fit_incremental(self, model, frame, labels, progress, bootstrap=20_000, chunk=20_000):
        """Fit a small first table, then update the same concepts on the remaining rows."""
        model.report = progress
        first = min(len(frame), bootstrap)
        model.fit(frame.iloc[:first], labels)
        for start in range(first, len(frame), chunk):
            model.partial_fit(frame.iloc[start:start+chunk], labels, .5)
            if progress is not None:
                progress(dict(phase='update', rows=start, total=len(frame)))
        return model

    def fit(self, sequences, max_rows=None, progress=None):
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

    def probabilities(self, row):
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

    def partial_fit(self, sequences, max_rows=None, step=.5, progress=None):
        """One online step on a new block of text: the table learner keeps the concepts learned so far."""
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

    def predict_proba(self, sequence):
        """The next-token distribution from the row of the last token of ``sequence``."""
        if not len(sequence):
            raise ValueError('Per predire il prossimo token serve almeno un token.')
        return self.probabilities(self.encoder.encode(sequence, len(sequence) - 1))

    def next_token(self, sequence):
        probability, classes = self.predict_proba(sequence)
        return int(np.asarray(classes)[int(np.argmax(probability))])

    def distribution(self, ids):
        probability, _ = self.predict_proba(np.asarray(ids, np.int64))
        return np.asarray(probability).reshape(-1)

    def logp(self, ids, positions=None):
        ids = np.asarray(ids, np.int64)
        pos = np.arange(1, len(ids)) if positions is None else np.asarray(positions, np.int64)
        pos = pos[(pos > 0) & (pos < len(ids))]
        if not len(pos):
            return np.zeros(0, np.float64)
        rows = self.encoder.features_document(ids, positions=pos - 1)
        values = []
        for row, at in zip(rows, pos):
            probability = np.asarray(self.probabilities(row)[0]).reshape(-1)
            values.append(-np.log(max(float(probability[int(ids[at])]), 1e-300)))
        return np.asarray(values, np.float64)

    def nbytes(self):
        import pickle
        self._clear_reports()
        return len(pickle.dumps(self, protocol=pickle.HIGHEST_PROTOCOL))

    def graph(self, top=64):
        """A small graph of the tabular concepts: the heaviest nodes and the edges between them, not all 4000."""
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
            nodes.append(dict(id=f'c{int(index)}', group=1, layer=int(place // 8), concept=int(index),
                              mass=float(masses[index] / max(masses.sum(), 1e-12)),
                              role='concetto', examples=features, heads=1))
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

    def concepts(self):
        return []

    def cursor(self, ids):
        return _TabularCursor(self, ids)

    def generate(self, prompt, steps=8):
        sequence = [int(t) for t in prompt]
        cursor = self.cursor(sequence)
        for _ in range(max(0, int(steps))):
            token = int(np.argmax(cursor.distribution()))
            sequence.append(token)
            cursor.observe(token)
        return sequence

    def _clear_reports(self):
        for model in (self.model, self.group_model, *self.token_models.values()):
            if model is not None and hasattr(model, 'report'):
                model.report = None

    def save(self, path):
        import pickle
        self._clear_reports()
        with open(path, 'wb') as stream:
            pickle.dump(self, stream, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @classmethod
    def load(cls, path):
        import pickle
        with open(path, 'rb') as stream:
            return pickle.load(stream)


def train_tabular_next_token(sequences, vocabulary, embed_dim=32, semantic=True, max_rows=None, progress=None, **options):
    """Train the pure tabular model locally: PPMI token space, rows per position, semantic target."""
    from .unified_concept_lm import build_token_space
    train_ids = np.concatenate([np.asarray(seq, np.int64) for seq in sequences])
    embeddings = build_token_space(train_ids, vocabulary, embed_dim, eos=0)[0] if semantic else None
    model = TabularNextTokenModel(vocabulary, semantic=semantic, embeddings=embeddings, **options)
    model.fit(sequences, max_rows=max_rows, progress=progress)
    return model
