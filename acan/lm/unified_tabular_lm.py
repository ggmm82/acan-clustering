"""Text as a table: one engine, the tabular ``ConceptModel``.

A document becomes a causal table (one row per position, the compact predictor columns of
``MultiViewTabularEncoder``). ``ConceptModel`` learns its geometry with ``fit_chunks`` (the same scan,
pair criterion, path and EM used on tabular datasets), its lexical head with ``fit_observed_target``
(the same ``categorical_reading`` with the smoothing chosen on held-out rows) and it reads with
``predict_proba``. There is no second engine and no table of n-grams.

The head is a ``concepts x vocabulary`` table: with a bounded ``max_concepts`` the model stays within a
few hundred megabytes at V = 32.000.
"""
import json

import numpy as np
import pandas as pd

from acan.core.concepts import ConceptModel, Encoder
from .tabular_lm import TabularNextTokenModel, _draw_token
from .tabular_text import CausalTabularTextEncoder

STAT_KEYS = ('C', 'Cm', 'U', 'Q', 'PV', 'PP', 'PG')


class _TableCursor:
    """Causal cursor: the encoder advances the row, the tabular model reads the distribution."""

    def __init__(self, lm, ids=()):
        self.lm = lm
        self.encoder = lm.encoder
        self.state = self.encoder.initial_state()
        self.snap = None
        self.ids = []
        for token in ids:
            self.observe(int(token), remember=True)

    def observe(self, token, remember=True):
        self.snap, self.state = self.encoder.step_views(self.state, int(token), record=remember)
        self.ids.append(int(token))

    def distribution(self):
        return self.lm.distribution_row(self.encoder.compact_row_from_snap(self.snap))


class UnifiedTabularLM:
    """Text as a causal table for the single tabular ``ConceptModel``."""

    EMA_HORIZONS = TabularNextTokenModel.EMA_HORIZONS

    def __init__(self, vocabulary, eos=0, embed_dim=32, seed=0, max_concepts=512,
                 decode_temperature=1.0, covariance=False, chunk_rows=8192, **concept_options):
        self.vocabulary = int(vocabulary)
        self.eos = int(eos)
        self.embed_dim = int(embed_dim)
        self.seed = int(seed)
        self.max_concepts = int(max_concepts)
        self.decode_temperature = max(float(decode_temperature), 1e-6)
        self.covariance = bool(covariance)
        self.chunk_rows = max(int(chunk_rows), 128)
        self.concept_options = dict(concept_options)
        self._space = TabularNextTokenModel(
            self.vocabulary, eos=self.eos, embed_dim=self.embed_dim, seed=self.seed,
            max_concepts=self.max_concepts, decode_temperature=self.decode_temperature,
            multiview=True, **self.concept_options,
        )
        self.encoder = None
        self.model = None
        self._names = []

    # ---- text -> table -------------------------------------------------------------
    def _table(self, ids, positions=None):
        ids = np.asarray(ids, np.int64).reshape(-1)
        if len(ids) < 2 or self.encoder is None:
            return pd.DataFrame(columns=self._names)
        views = self.encoder.extract_views(ids)
        pos = np.arange(len(ids) - 1, dtype=np.int64) if positions is None else np.asarray(positions, np.int64)
        pos = pos[(pos >= 0) & (pos < len(ids))]
        if not len(pos):
            return pd.DataFrame(columns=self._names)
        return pd.DataFrame(self.encoder.compact_features_from_views(views, pos), columns=self._names)

    @staticmethod
    def _pack(frames, targets, with_targets):
        frame = pd.concat(frames, ignore_index=True)
        return (frame, np.concatenate(targets)) if with_targets else frame

    def _frames(self, documents, with_targets=False):
        frames, targets, pending = [], [], 0
        for ids in documents:
            table = self._table(ids)
            if not len(table):
                continue
            frames.append(table)
            targets.append(np.asarray(ids, np.int64)[1:])
            pending += len(table)
            if pending >= self.chunk_rows:
                yield self._pack(frames, targets, with_targets)
                frames, targets, pending = [], [], 0
        if frames:
            yield self._pack(frames, targets, with_targets)

    def _documents(self, sequences):
        documents = []
        for seq in sequences or ():
            ids = np.asarray(seq, np.int64).reshape(-1)
            if len(ids) >= 2:
                documents.append(ids)
        return documents

    # ---- learning -------------------------------------------------------------------
    def fit(self, sequences, progress=None, validation_sequences=None):
        documents = self._documents(sequences)
        if not documents:
            raise ValueError('Servono documenti di almeno due simboli.')
        validation = self._documents(validation_sequences)
        if not validation:
            cut = max(1, len(documents) // 10)
            if len(documents) > 2:
                documents, validation = documents[:-cut], documents[-cut:]
            else:
                validation = documents
        self._space._ensure_causal_encoder(documents)
        self.encoder = self._space.causal_encoder
        self._names = list(self.encoder.compact_feature_names)

        model = ConceptModel(max_concepts=self.max_concepts, seed=self.seed,
                             covariance=self.covariance, **self.concept_options)
        model.fit_chunks(lambda: self._frames(documents), labels=(), progress=progress)
        categories = [f't{v}' for v in range(self.vocabulary)]
        model.fit_observed_target('y', categories, self._frames(documents, with_targets=True),
                                  [next(self._frames(validation, with_targets=True))])
        self.model = model
        return self

    # ---- reading --------------------------------------------------------------------
    def distribution_row(self, row):
        frame = pd.DataFrame(np.asarray(row, np.float32).reshape(1, -1), columns=self._names)
        probability, _ = self.model.predict_proba(frame, 'y')
        return np.asarray(probability[0], np.float64)

    def distribution(self, ids):
        ids = np.asarray(ids, np.int64).reshape(-1)
        if not len(ids) or self.model is None:
            return np.full(self.vocabulary, 1.0 / self.vocabulary)
        frame = self._table(ids, positions=np.array([len(ids) - 1], np.int64))
        probability, _ = self.model.predict_proba(frame, 'y')
        return np.asarray(probability[0], np.float64)

    def predict_proba(self, sequence):
        ids = np.asarray(sequence, np.int64).reshape(-1)
        if not len(ids):
            raise ValueError('Per predire il prossimo token serve almeno un token.')
        return self.distribution(ids), np.arange(self.vocabulary, dtype=np.int64)

    def next_token(self, sequence):
        probability, _ = self.predict_proba(sequence)
        return int(np.argmax(probability))

    def logp(self, ids, positions=None):
        ids = np.asarray(ids, np.int64).reshape(-1)
        pos = np.arange(1, len(ids), dtype=np.int64) if positions is None else np.asarray(positions, np.int64)
        pos = pos[(pos > 0) & (pos < len(ids))]
        out = np.empty(len(pos), np.float64)
        for start in range(0, len(pos), 64):
            block = pos[start:start + 64]
            frame = self._table(ids, positions=block - 1)
            probability, _ = self.model.predict_proba(frame, 'y')
            chosen = probability[np.arange(len(block)), ids[block]]
            out[start:start + 64] = np.log(np.maximum(chosen, 1e-300))
        return out

    def cursor(self, ids=()):
        return _TableCursor(self, ids)

    def generate(self, prompt, count=None, *, steps=None, stop=(), temperature=0.0, seed=0, cursor=None,
                 repetition_penalty=1.15, no_repeat_ngram=3):
        return_with_prompt = count is None
        n_new = int(8 if steps is None else steps) if count is None else int(count)
        stop_set = {int(t) for t in (stop or ()) if t is not None}
        temp = float(temperature) if temperature is not None else 0.0
        rng = np.random.default_rng(int(seed))
        penalty = max(float(repetition_penalty or 1.0), 1.0)
        ngram = max(int(no_repeat_ngram or 0), 0)
        prompt_list = [int(t) for t in prompt]
        cur = self.cursor(prompt_list) if cursor is None else cursor
        produced, seen = [], list(prompt_list)
        for _ in range(max(0, n_new)):
            dist = cur.distribution()
            if penalty > 1.0 or ngram:
                dist = TabularNextTokenModel._penalised(dist, seen, penalty, ngram, stop_set)
            token = _draw_token(dist, temperature=temp, rng=rng)
            if stop_set and token in stop_set:
                break
            produced.append(token)
            seen.append(token)
            cur.observe(token, remember=False)
        return (prompt_list + produced) if return_with_prompt else produced

    # ---- persistence ----------------------------------------------------------------
    def _tensors(self):
        enc = self.encoder
        cm = self.model
        head = cm.observed_targets['y']
        standard = list(head['categories']) == [f't{v}' for v in range(self.vocabulary)]
        meta = dict(
            format='acan-unified-tabular-concept-model/v3',
            vocabulary=self.vocabulary,
            eos=self.eos,
            embed_dim=self.embed_dim,
            seed=self.seed,
            max_concepts=self.max_concepts,
            decode_temperature=self.decode_temperature,
            covariance=self.covariance,
            concept_options=self.concept_options,
            feature_names=self._names,
            ema_horizons=list(enc.ema_horizons),
            max_local_order=int(enc.max_local_order),
            anchor_dim=int(enc.anchor_dim),
            episodic=bool(enc.episodic),
            doc_p90=float(self._space._doc_p90),
            standard_categories=standard,
            categories=None if standard else list(head['categories']),
            kappa=float(cm.kappa),
            head_kappa=float(head['kappa']),
            above=cm.above is not None,
        )
        tensors = {
            'meta': np.frombuffer(json.dumps(meta, ensure_ascii=False).encode('utf-8'), np.uint8).copy(),
            'enc.target_embeddings': np.ascontiguousarray(enc.target_embeddings, np.float32),
            'enc.context_embeddings': np.ascontiguousarray(enc.context_embeddings, np.float32),
            'enc.salience': np.ascontiguousarray(enc.salience, np.float32),
            'cm.mean': np.ascontiguousarray(cm.encoder.mean, np.float64),
            'cm.std': np.ascontiguousarray(cm.encoder.std, np.float64),
            'cm.root_p': np.ascontiguousarray(cm.root_p, np.float64),
            'cm.root_g': np.ascontiguousarray(cm.root_g, np.float64),
            'cm.resolution': np.ascontiguousarray(cm.resolution, np.float64),
            'head.probability': np.ascontiguousarray(head['probability'], np.float32),
        }
        for key in STAT_KEYS:
            if key in cm.statistics:
                tensors[f'st.{key}'] = np.ascontiguousarray(cm.statistics[key], np.float64)
            if cm.above is not None and key in cm.above:
                tensors[f'ab.{key}'] = np.ascontiguousarray(cm.above[key], np.float64)
        return tensors

    def save(self, path):
        TabularNextTokenModel._save_safetensors_native(self._tensors(), path)
        return path

    @classmethod
    def load(cls, path):
        tensors = TabularNextTokenModel._load_safetensors_native(str(path))
        meta = json.loads(tensors['meta'].tobytes().decode('utf-8'))
        obj = cls(
            meta['vocabulary'], eos=meta.get('eos', 0), embed_dim=meta.get('embed_dim', 32),
            seed=meta.get('seed', 0), max_concepts=meta.get('max_concepts', 512),
            decode_temperature=meta.get('decode_temperature', 1.0), covariance=meta.get('covariance', False),
            **(meta.get('concept_options') or {}),
        )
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
        obj.encoder = enc
        obj._space.causal_encoder = enc
        obj._space.encoder = enc
        obj._space._doc_p90 = float(meta.get('doc_p90', 0.0))
        obj._names = list(meta['feature_names'])

        cm = ConceptModel(max_concepts=obj.max_concepts, seed=obj.seed,
                          covariance=obj.covariance, **obj.concept_options)
        encoder = Encoder()
        encoder.numeric = list(obj._names)
        encoder.categorical, encoder.categories, encoder.offsets, encoder.width = [], {}, {}, 0
        encoder.mean = tensors['cm.mean'].astype(np.float64)
        encoder.std = tensors['cm.std'].astype(np.float64)
        cm.encoder = encoder
        cm.labels = []
        cm.category_regions = {}
        cm.levels = []
        cm.weights = cm.train_weights = cm._weights(0.)
        cm.kappa = float(meta['kappa'])
        cm.distinct = True
        cm.root_p = tensors['cm.root_p'].astype(np.float64)
        cm.root_g = tensors['cm.root_g'].astype(np.float64)
        cm.resolution = tensors['cm.resolution'].astype(np.float64)
        cm.cross = None
        cm.cov = np.zeros(0, int)
        cm.statistics = {key: tensors[f'st.{key}'].astype(np.float64) for key in STAT_KEYS if f'st.{key}' in tensors}
        cm.statistics.setdefault('N', np.zeros((len(cm.statistics['C']), 0), np.float64))
        cm.above = (
            {key: tensors[f'ab.{key}'].astype(np.float64) for key in STAT_KEYS if f'ab.{key}' in tensors}
            if meta.get('above') else None
        )
        if cm.above is not None:
            cm.above.setdefault('N', np.zeros((len(cm.above['C']), 0), np.float64))
        categories = meta.get('categories') or [f't{v}' for v in range(obj.vocabulary)]
        cm.observed_targets = {'y': dict(
            categories=list(categories),
            kappa=float(meta['head_kappa']),
            probability=tensors['head.probability'].astype(np.float64),
        )}
        if cm.encoder.mean.shape[0] != len(obj._names):
            raise ValueError('Checkpoint incoerente con le colonne della tabella.')
        obj.model = cm
        return obj
