"""ACAN 12 unified tabular next-token model: a text is a causal table for ``ConceptModel``.

There is one engine only. A document becomes a causal table (one row per position, the compact
predictor columns of :class:`MultiViewTabularEncoder`); the tabular ``ConceptModel`` learns its geometry
with ``fit_chunks`` (scan, pair criterion, generalization path, EM — the same code of the tabular
datasets), its lexical head with ``fit_observed_target`` (the same ``categorical_reading``, smoothing
chosen on held-out rows) and it reads with ``predict_proba``. No n-gram table, no second model.
"""
import json
import math

import numpy as np
import pandas as pd

from acan.core.concepts import ConceptModel, Encoder
from .tabular_text import (
    CausalTabularTextEncoder,
    build_canonical_semantic_space,
    build_pmi_semantic_space,
    token_salience_gates,
)

STAT_KEYS = ('C', 'Cm', 'U', 'Q', 'PV', 'PP', 'PG')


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


def _cap_sequences(sequences, max_tokens=8192):
    kept, total = [], 0
    for sequence in sequences or ():
        ids = np.asarray(sequence, np.int64).reshape(-1)
        if len(ids) < 2:
            continue
        kept.append(ids)
        total += len(ids)
        if total >= max_tokens:
            break
    return kept


class _CausalTableCursor:
    """Causal cursor: the encoder advances one table row, the tabular model reads the distribution."""

    def __init__(self, model, ids=()):
        self.model = model
        self.encoder = model.causal_encoder
        self.state = self.encoder.initial_state() if self.encoder is not None else None
        self.snap = None
        self.ids = []
        for token in ids:
            self.observe(int(token), remember=True)

    def observe(self, token, remember=True):
        self.snap, self.state = self.encoder.step_views(self.state, int(token), record=remember)
        self.ids.append(int(token))

    def distribution(self):
        return self.model.distribution_row(self.encoder.compact_row_from_snap(self.snap),
                                           self.ids[-1] if self.ids else None)


class TabularNextTokenModel:
    """Unified ACAN 12 model: the tabular ``ConceptModel`` applied to the causal table of a text."""

    EMA_HORIZONS = (8, 64, 512)
    REVIEW_ROWS = 200_000                 # rows between two proposals of union of the graph
    HEAD_ROWS = 200_000                   # rows between two live readings of the target's head
    ANSWERS_ROWS = 5_000_000              # rows between two live answers to the probe questions

    def __init__(self, vocabulary, groups=None, token_vocab=None, ngram_vocab=None,
                 segments=32, window=1_048_576, eos=0, factorized=False,
                 max_concepts=512, seed=0, semantic=False, embeddings=None,
                 decode_temperature=1.0, embed_dim=32, multiview=None, auto_dim=True,
                 covariance=False, chunk_rows=16384, growth_every=200_000, episodic=False,
                 identity=False, decode=None, answers=None, **concept_options):
        self.vocabulary = int(vocabulary)
        self.eos = int(eos)
        self.semantic = bool(semantic)
        self.factorized = bool(factorized)
        self.embeddings = None if embeddings is None else np.asarray(embeddings, np.float64)
        self.decode_temperature = max(float(decode_temperature), 1e-6)
        self.max_concepts = int(max_concepts)
        self.seed = int(seed)
        self.embed_dim = int(embed_dim)
        self.auto_dim = bool(auto_dim)
        self.covariance = bool(covariance)
        self.episodic = bool(episodic)
        self.identity = bool(identity)
        self.decode = decode                           # token ids -> text, for the graph while it learns
        self.answers = answers                         # called with (model, rows, live_nll) to record answers live
        self.segments = max(1, int(segments))          # phase of the position inside a segment
        self.chunk_rows = max(int(chunk_rows), 128)
        self.growth_every = max(0, int(growth_every))
        self.concept_options = dict(concept_options, growth_every=self.growth_every)
        self.multiview = True if multiview is None else bool(multiview)
        if not self.multiview:
            raise ValueError('Il modello unico è tabulare: multiview deve restare attivo.')
        self.causal_encoder = None
        self.encoder = None
        self.model = None
        self.group_model = None
        self.token_models = {}
        self.embed_labels = []
        self._names = []
        self._doc_p90 = 0.0

    def _target_width(self):
        if self.embeddings is not None:
            return max(1, min(int(self.embeddings.shape[1]), max(self.vocabulary - 1, 1)))
        req = max(4, int(self.embed_dim))
        if self.auto_dim:
            if req >= 32 and self.vocabulary >= 16000:
                req = max(req, 128)
            elif req >= 32 and self.vocabulary >= 4096:
                req = max(req, 64)
            return max(4, min(self.vocabulary - 1, max(16, min(req, 256))))
        return max(4, min(req, max(self.vocabulary - 1, 4)))

    @staticmethod
    def _source(sequences, max_rows=None):
        """A callable that returns a fresh iterator of documents: a list is one, a corpus is read lazily.

        The whole corpus never has to live in memory: a big corpus is passed as a callable that yields
        its documents one by one (from a bundle of tokens), and every pass asks it again.
        """
        if not callable(sequences):
            documents = list(sequences)
            if max_rows:
                documents = TabularNextTokenModel._trim_causal_sequences(documents, max_rows)
            return lambda: iter(documents)

        def read():
            rows = 0
            for doc in sequences():
                ids = np.asarray(doc, np.int64).reshape(-1)
                if len(ids) < 2:
                    continue
                if max_rows:
                    room = int(max_rows) - rows
                    if room < 2:
                        return
                    ids = ids[:room + 1]
                rows += len(ids) - 1
                yield ids

        return read

    @staticmethod
    def _sample_tokens(source, limit=2_000_000):
        """The first ``limit`` tokens of the corpus, read once: the statistics of the codec, not the corpus."""
        parts, total = [], 0
        for doc in source():
            arr = np.asarray(doc, np.int64).reshape(-1)
            if not len(arr):
                continue
            room = limit - total
            parts.append(arr[:room])
            total += min(len(arr), room)
            if total >= limit:
                break
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)

    def _ensure_causal_encoder(self, sequences):
        doc_lens = [len(s) for s in (sequences() if callable(sequences) else sequences) if len(s) >= 2]
        if doc_lens:
            self._doc_p90 = float(np.percentile(doc_lens, 90))
        if self.causal_encoder is not None:
            return self.causal_encoder
        if callable(sequences):
            sample = self._sample_tokens(self._source(sequences))
        else:
            non_empty = [np.asarray(s, np.int64).reshape(-1) for s in sequences if len(s) > 0]
            sample = np.concatenate(non_empty) if non_empty else np.zeros(0, dtype=np.int64)
            sample = sample[:2_000_000]
        sample = sample[(sample >= 0) & (sample < self.vocabulary)]
        L = self._target_width()
        d_ctx = min(L, max(8, min(48, L // 2 if L >= 24 else L)))
        if self.embeddings is not None:
            counts = np.bincount(sample, minlength=self.vocabulary).astype(np.float64) if len(sample) else np.zeros(self.vocabulary)
            pi = (counts + 0.5) / max(float(counts.sum()) + 0.5 * self.vocabulary, 1.0)
            raw = np.asarray(self.embeddings[:, :L], dtype=np.float64)
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            unit = np.where(norms > 1e-8, raw / np.maximum(norms, 1e-8), 0.0)
            e_y = (unit - (pi[:, None] * unit).sum(0, keepdims=True)).astype(np.float32)
            sal = token_salience_gates(pi, eos=self.eos)
            e_x = None
        else:
            space = build_pmi_semantic_space(
                sample, self.vocabulary, embed_dim=L, context_dim=d_ctx, eos=self.eos, seed=self.seed,
            )
            e_y = space['target_embeddings']
            e_x = space['context_embeddings']
            sal = space['salience']
        self.causal_encoder = CausalTabularTextEncoder(
            self.vocabulary,
            target_embeddings=e_y,
            context_embeddings=e_x,
            profile_embeddings=None,
            salience=sal,
            ema_horizons=self.EMA_HORIZONS,
            max_local_order=3,
            anchor_dim=min(16, d_ctx),
            eos=self.eos,
            segments=self.segments,
            episodic=self.episodic,
            identity=self.identity,
        )
        self.encoder = self.causal_encoder
        self._names = list(self.causal_encoder.compact_feature_names)
        return self.causal_encoder

    # ---- text -> causal table ------------------------------------------------------
    def _numeric_rows(self, ids, positions=None):
        ids = np.asarray(ids, np.int64).reshape(-1)
        if len(ids) < 2 or self.causal_encoder is None:
            return np.zeros((0, len(self._names)), dtype=np.float32)
        views = self.causal_encoder.extract_views(ids)
        pos = np.arange(len(ids) - 1, dtype=np.int64) if positions is None else np.asarray(positions, np.int64)
        pos = pos[(pos >= 0) & (pos < len(ids))]
        if not len(pos):
            return np.zeros((0, len(self._names)), dtype=np.float32)
        return self.causal_encoder.compact_features_from_views(views, pos)

    def _table(self, ids, positions=None):
        ids = np.asarray(ids, np.int64).reshape(-1)
        if len(ids) < 2 or self.causal_encoder is None:
            return pd.DataFrame(columns=self._names)
        views = self.causal_encoder.extract_views(ids)
        pos = np.arange(len(ids) - 1, dtype=np.int64) if positions is None else np.asarray(positions, np.int64)
        pos = pos[(pos >= 0) & (pos < len(ids))]
        if not len(pos):
            return pd.DataFrame(columns=self._names)
        numeric = self.causal_encoder.compact_features_from_views(views, pos)
        frame = pd.DataFrame(numeric, columns=self._names[:numeric.shape[1]])
        if self.causal_encoder.identity:
            buckets = self.causal_encoder.identity_values(ids[pos])
            for j, name in enumerate(self.causal_encoder.IDENTITY_NAMES):
                frame[name] = buckets[:, j].astype(str)
        return frame

    def _row_frame(self, row, token=None):
        """One row as the table gives it: numeric causal columns (plus identity columns only if enabled)."""
        row = np.asarray(row, np.float32).reshape(1, -1)
        frame = pd.DataFrame(row, columns=self._names[:row.shape[1]])
        if token is not None and self.causal_encoder is not None and self.causal_encoder.identity:
            values = self.causal_encoder.identity_values([int(token)])[0]
            for j, name in enumerate(self.causal_encoder.IDENTITY_NAMES):
                frame[name] = str(values[j])
        return frame

    @staticmethod
    def _pack(frames, targets, with_targets):
        frame = pd.concat(frames, ignore_index=True)
        return (frame, np.concatenate(targets)) if with_targets else frame

    def _frames(self, documents, with_targets=False, skip=0):
        frames, targets, pending, seen = [], [], 0, 0
        for ids in documents:
            rows = max(len(ids) - 1, 0)
            if seen + rows <= skip:                             # a pass that goes on from where it stopped
                seen += rows
                continue
            offset = max(int(skip) - seen, 0)
            seen += rows
            pos = np.arange(offset, rows, dtype=np.int64)
            table = self._table(ids, positions=pos)
            if not len(table):
                continue
            frames.append(table)
            targets.append(np.asarray(ids, np.int64)[pos + 1])
            pending += len(table)
            if pending >= self.chunk_rows:
                yield self._pack(frames, targets, with_targets)
                frames, targets, pending = [], [], 0
        if frames:
            yield self._pack(frames, targets, with_targets)

    def _numeric_batches(self, documents, with_targets=False, skip=0):
        """Zero-overhead numeric array streaming for pure-numeric causal tables (falls back to DataFrames if identity)."""
        if self.causal_encoder is not None and self.causal_encoder.identity:
            yield from self._frames(documents, with_targets=with_targets, skip=skip)
            return
        mats, targets, pending, seen = [], [], 0, 0
        for ids in documents:
            rows = max(len(ids) - 1, 0)
            if seen + rows <= skip:
                seen += rows
                continue
            offset = max(int(skip) - seen, 0)
            seen += rows
            pos = np.arange(offset, rows, dtype=np.int64)
            mat = self._numeric_rows(ids, positions=pos)
            if not len(mat):
                continue
            mats.append(mat)
            targets.append(np.asarray(ids, np.int64)[pos + 1])
            pending += len(mat)
            if pending >= self.chunk_rows:
                block = np.vstack(mats)
                yield (block, np.concatenate(targets)) if with_targets else block
                mats, targets, pending = [], [], 0
        if mats:
            block = np.vstack(mats)
            yield (block, np.concatenate(targets)) if with_targets else block

    def _collect_calibration(self, validation, limit=4096):
        """Collect up to ``limit`` held-out causal rows for structure review and head calibration."""
        parts_x, parts_y, total = [], [], 0
        for bx, by in self._numeric_batches(validation, with_targets=True):
            room = int(limit) - total
            if room <= 0:
                break
            if len(by) > room:
                bx = bx.iloc[:room] if hasattr(bx, 'iloc') else bx[:room]
                by = by[:room]
            parts_x.append(bx)
            parts_y.append(by)
            total += len(by)
        if not parts_x:
            return next(self._numeric_batches(validation, with_targets=True))
        x_all = (pd.concat(parts_x, ignore_index=True) if hasattr(parts_x[0], 'iloc')
                 else np.vstack(parts_x))
        return x_all, np.concatenate(parts_y)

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
            trimmed.append(s[:min(len(s), take)])
        return trimmed

    def _documents(self, sequences, max_rows=None):
        documents = []
        for seq in self._trim_causal_sequences(list(sequences or ()), max_rows):
            ids = np.asarray(seq, np.int64).reshape(-1)
            if len(ids) >= 2:
                documents.append(ids)
        return documents

    # ---- learning ------------------------------------------------------------------
    def fit(self, sequences, max_rows=None, progress=None, calibration_sequences=None, space_sequences=None,
            resume=None, checkpoint=None, checkpoint_rows=0, learned=None):
        """Learn from a corpus as the tabular model learns from a table: one call, two passes.

        ``resume`` is a state saved by ``checkpoint(phase, state)``: the passes it names are not run
        again; ``learned`` is the model already found in those passes (levels and statistics).
        """
        source = self._source(sequences, max_rows)
        validation = self._documents(calibration_sequences)
        if not validation:
            documents = self._documents(list(source()) if callable(sequences) else sequences, max_rows)
            if not documents:
                self._clear_reports()
                return self
            cut = max(1, len(documents) // 10)
            documents, validation = (documents[:-cut], documents[-cut:]) if len(documents) > 2 else (documents, documents)
            source = lambda: iter(documents)
        enc = self._ensure_causal_encoder(space_sequences if space_sequences is not None else source)
        if progress is not None:                       # the shape of the codec, known before the first row
            progress(dict(phase='scale', rows=0, total=0, columns=len(self._names), dim=int(enc.target_dim),
                          horizons=[f'ema_{h}' for h in enc.ema_horizons] + ['prefisso_intero'],
                          segments=int(enc.segments), episodic=bool(enc.episodic)))
        model = learned if learned is not None else ConceptModel(max_concepts=self.max_concepts, seed=self.seed,
                                                                 covariance=self.covariance, **self.concept_options)
        model.report = progress
        if resume and resume.get('encoder') is not None:
            model.encoder = resume['encoder']
        held = self._collect_calibration(validation, limit=4096)
        answered = {'rows': -10**12}

        def head_progress(event):
            # while the head counts: the reading so far, the graph, the answers, then the event
            reading = event.get('reading')
            if reading is not None:
                model.observed_targets['y'] = reading
            if self.decode is not None:
                try:
                    event['graph'] = self.graph(top=64, decode=self.decode)
                except Exception:                      # the graph is a view: never stop a fit for it
                    pass
            if self.answers is not None and event.get('rows', 0) - answered['rows'] >= self.ANSWERS_ROWS:
                answered['rows'] = event.get('rows', 0)
                try:
                    self.answers(self, int(event.get('rows', 0)), event.get('live_nll'))
                except Exception:
                    pass
            if progress is not None:
                progress(event)

        self.model = model                                      # the graph of the levels is drawn while reading
        graph_shown = {'levels': None}

        def learn_progress(event):
            # the graph as soon as the levels exist or grow, the curve as the outcome is counted, the answers
            if progress is None:
                return
            lv_key = tuple(event.get('levels') or ())
            if lv_key and lv_key != graph_shown['levels'] and self.decode is not None:
                graph_shown['levels'] = lv_key
                try:
                    event['graph'] = self.graph(top=64, decode=self.decode)
                except Exception:                      # the graph is a view: never stop a fit for it
                    pass
            if (event.get('live_nll') is not None and self.answers is not None
                    and int(event.get('rows', 0)) - answered['rows'] >= self.ANSWERS_ROWS):
                answered['rows'] = int(event.get('rows', 0))
                try:
                    self.answers(self, int(event.get('rows', 0)), event.get('live_nll'))
                except Exception:
                    pass
            progress(event)

        model.report = learn_progress                           # every event passes from here
        try:
            model.fit_chunks(lambda skip=0: self._numeric_batches(source(), with_targets=True, skip=skip), labels=(),
                             progress=learn_progress,
                             resume=resume, checkpoint=checkpoint, checkpoint_rows=checkpoint_rows,
                             calibration=held[0], review_rows=self.REVIEW_ROWS, outcome=self.vocabulary,
                             calibration_outcome=held[1], embeddings=enc.target_embeddings)
            if not enc.identity and len(model.encoder.numeric) == len(self._names):
                model.encoder.numeric = list(self._names)
            categories = [f't{v}' for v in range(self.vocabulary)]
            self.model = model
            if 'y' not in getattr(model, 'observed_targets', {}):
                counted = getattr(model, 'outcome', None)
                ready = (counted and counted.get('counts') and counted.get('categories') == self.vocabulary
                         and float(sum(float(np.asarray(c).sum()) for c in counted['counts'])) > 0)
                if ready:
                    model.finish_outcome('y', categories, [held],
                                         embeddings=self.causal_encoder.target_embeddings)
                else:
                    model.fit_observed_target('y', categories, self._numeric_batches(source(), with_targets=True),
                                              [held], hierarchical=True,
                                              embeddings=self.causal_encoder.target_embeddings,
                                              progress=head_progress, every_rows=self.HEAD_ROWS,
                                              total=int(getattr(model, 'rows', 0) or 0))
            else:
                model.select_target_kappa('y', [held])
        finally:
            model.report = None
        self.model = model
        if progress is not None:
            rows = int(getattr(model, 'rows', 0))
            progress(dict(phase='done', rows=rows, total=rows, concepts=self.concepts()))
        self._clear_reports()
        return self

    # ---- reading -------------------------------------------------------------------
    def distribution_row(self, row, token=None):
        if self.causal_encoder is not None and not self.causal_encoder.identity:
            arr = np.asarray(row, np.float32).reshape(1, -1)
            probability, _ = self.model.predict_proba(arr, 'y')
            return np.asarray(probability[0], np.float64)
        probability, _ = self.model.predict_proba(self._row_frame(row, token), 'y')
        return np.asarray(probability[0], np.float64)

    def distribution(self, ids):
        ids = np.asarray(ids, np.int64).reshape(-1)
        if self.model is None or len(ids) < 1:
            return np.full(self.vocabulary, 1.0 / max(self.vocabulary, 1))
        if self.causal_encoder is not None and not self.causal_encoder.identity:
            arr = self._numeric_rows(ids, positions=np.array([len(ids) - 1], np.int64))
            if not len(arr):
                return np.full(self.vocabulary, 1.0 / max(self.vocabulary, 1))
            probability, _ = self.model.predict_proba(arr, 'y')
            return np.asarray(probability[0], np.float64)
        frame = self._table(ids, positions=np.array([len(ids) - 1], np.int64))
        if not len(frame):
            return np.full(self.vocabulary, 1.0 / max(self.vocabulary, 1))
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
        if self.model is None:
            return np.full(len(pos), -math.log(max(self.vocabulary, 2)))
        fast = self.causal_encoder is not None and not self.causal_encoder.identity
        views = self.causal_encoder.extract_views(ids) if fast else None
        step = 256 if fast else 64
        for start in range(0, len(pos), step):
            block = pos[start:start + step]
            rows = (self.causal_encoder.compact_features_from_views(views, block - 1) if fast
                    else self._table(ids, positions=block - 1))
            probability, _ = self.model.predict_proba(rows, 'y')
            chosen = probability[np.arange(len(block)), ids[block]]
            out[start:start + step] = np.log(np.maximum(chosen, 1e-300))
        return out

    def prepare_eval_batch(self, sequences, limit=2048):
        documents = self._documents(sequences)
        if not documents or self.model is None:
            return None
        counts = [len(doc) - 1 for doc in documents]
        total = max(sum(counts), 1)
        fast = self.causal_encoder is not None and not self.causal_encoder.identity
        frames, targets = [], []
        for doc, count in zip(documents, counts):
            take = max(1, int(round(int(limit) * count / total)))
            positions = np.unique(np.linspace(1, len(doc) - 1, min(take, count)).round().astype(np.int64))
            frames.append(self._numeric_rows(doc, positions=positions - 1) if fast
                          else self._table(doc, positions=positions - 1))
            targets.append(doc[positions])
        packed = np.vstack(frames) if fast else pd.concat(frames, ignore_index=True)
        return dict(frame=packed, y=np.concatenate(targets))

    def eval_batch_nll(self, batch, kinds=None, state=None):
        if self.model is None or not batch or not len(batch.get('y', [])):
            return float(math.log(max(self.vocabulary, 2)))
        frame, targets = batch['frame'], batch['y']
        losses = np.empty(len(targets), np.float64)
        is_df = hasattr(frame, 'iloc')
        step = 64 if is_df else 256
        for start in range(0, len(targets), step):
            part = frame.iloc[start:start + step] if is_df else frame[start:start + step]
            probability, _ = self.model.predict_proba(part, 'y')
            chosen = probability[np.arange(len(probability)), targets[start:start + step]]
            losses[start:start + step] = np.log(np.maximum(chosen, 1e-300))
        if kinds is not None and state is not None:
            from .media import error_by_kind
            state['nll_by_kind'] = error_by_kind(losses, targets, kinds)
        return float(-losses.mean())

    def cursor(self, ids=()):
        return _CausalTableCursor(self, ids)

    prediction_cursor = cursor

    def generate(self, prompt, count=None, *, steps=None, stop=(), temperature=0.0, seed=0, cursor=None):
        """Decode the tokens of the distribution the model reads: only the draw, no guards."""
        return_with_prompt = count is None
        n_new = int(8 if steps is None else steps) if count is None else int(count)
        stop_set = {int(t) for t in (stop or ()) if t is not None}
        temp = float(temperature) if temperature is not None else 0.0
        rng = np.random.default_rng(int(seed))
        prompt_list = [int(t) for t in prompt]
        cur = self.cursor(prompt_list) if cursor is None else cursor
        produced = []
        for _ in range(max(0, n_new)):
            dist = cur.distribution()
            token = _draw_token(dist, temperature=temp, rng=rng)
            if stop_set and token in stop_set:
                break
            produced.append(token)
            cur.observe(token, remember=False)
        return (prompt_list + produced) if return_with_prompt else produced

    def concepts(self):
        levels = getattr(self.model, 'levels', None) or []
        if levels:
            return [int(lv.get('concepts', 0)) for lv in levels]
        if self.model is not None and hasattr(self.model, 'statistics'):
            return [int(len(self.model.statistics.get('C', ())))]
        return []

    def context_tokens(self):
        return 1_048_576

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
        """Telemetry of the tabular ``ConceptModel`` on the causal table, for the UI and checkpoints."""
        levels = list(getattr(self.model, 'levels', None) or ()) if self.model is not None else []
        c_list = [int(lv.get('concepts', 0)) for lv in levels]
        if not c_list and self.model is not None:
            c_list = [int(len(self.model.statistics.get('C', ())))]
        used = [float(lv.get('in_use', lv.get('concepts', 0))) for lv in levels]
        gates = [round(self._entropic_gate(lv.get('mass', ())), 4) for lv in levels]
        enc = self.causal_encoder
        horizons = ([f'lag_0..{enc.max_local_order - 1}'] if enc else []) \
            + ([f'ema_{h}' for h in enc.ema_horizons] if enc else []) + ['prefisso_intero']
        pred_cols = int(enc.compact_width) if enc else 0
        target_dim = int(enc.target_dim) if enc else 0
        space = int(self.vocabulary * ((target_dim + enc.context_dim) if enc else 0))
        head = (self.model.observed_targets.get('y') if self.model is not None else None) or {}
        head_params = int(np.asarray(head.get('probability')).size) if head else 0
        cond = head.get('conditional') if head else None
        if cond is not None and cond.get('W') is not None:
            head_params += int(np.asarray(cond['W']).size)
        concept_params = int(sum(c_list) * 2 * pred_cols)
        return dict(
            concepts_per_level=c_list,
            concepts_used=used,
            layer_gates=gates,
            horizon_names=horizons,
            view_names=horizons,
            network_races=[],
            engine='ConceptModel',
            network=dict(
                bytes=self.nbytes(),
                parameters=space + concept_params + head_params,
                layer_parameters=concept_params,
                layer_concept_parameters=concept_params,
                layers=len(c_list),
                groups=[(1, c) for c in c_list],
                dim=target_dim,
                predictor_columns=pred_cols,
                table_columns=pred_cols + target_dim,
                horizon_names=horizons,
                discrete_orders_active=0,
                tabular=True,
                head_parameters=head_params,
                doc_p90=round(float(self._doc_p90), 1),
            ),
        )

    # ---- inspection ---------------------------------------------------------------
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
        levels = getattr(self.model, 'levels', None) or []
        d_ctx = enc.context_dim
        if 0 <= level_idx < len(levels):
            lv = levels[level_idx]
            table = lv.get('table')
            statistics = table if (table is not None and table['U'].shape[1] >= d_ctx) else lv['statistics']
        else:
            statistics = self.model.statistics
        c_val = max(float(statistics['C'][concept_idx]), 1e-12)
        if statistics['U'].shape[1] >= d_ctx:
            mean, std = self.model.encoder.mean, self.model.encoder.std
            mu_x0 = (statistics['U'][concept_idx, :d_ctx] / c_val) * std[:d_ctx] + mean[:d_ctx]
            ctx_scores = enc.context_embeddings @ mu_x0.astype(np.float32)
            if 0 <= self.eos < len(ctx_scores):
                ctx_scores = ctx_scores.copy()
                ctx_scores[self.eos] = -np.inf
            enters = [self._decode_token_label(int(i), decode) for i in np.argsort(-ctx_scores)[:k_words]]
        else:
            enters = []
        head = self.model.observed_targets.get('y')
        fol_ids = np.zeros(0, np.int64)
        if head is not None:
            shallow = head.get('shallow') or []
            if 0 <= level_idx < len(shallow) and concept_idx < len(shallow[level_idx]['counts']):
                row = np.asarray(shallow[level_idx]['counts'][concept_idx], np.float64).copy()
            elif concept_idx < len(head['probability']):
                row = np.asarray(head['probability'][concept_idx], np.float64).copy()
            else:
                row = None
            if row is not None:
                if 0 <= self.eos < len(row):
                    row[self.eos] = -1.0
                fol_ids = np.argsort(-row)[:k_words]
        follows = [self._decode_token_label(int(i), decode) for i in fol_ids]
        return enters, follows

    def graph(self, top=64, decode=None):
        """The inspectable multi-level graph of ``ConceptModel.levels``: nodes, hesitation and parent edges."""
        lvs = list(getattr(self.model, 'levels', None) or ())
        if not lvs or self.causal_encoder is None:
            return {}
        n_layers = len(lvs)
        per_layer = max(6, min(16, max(int(top) // max(n_layers, 1), 6)))
        nodes, edges, selected = [], [], {}
        last_layer = int(lvs[-1].get('depth', n_layers))
        for li, lv in enumerate(lvs):
            layer = int(lv.get('depth', li + 1))
            masses = np.asarray(lv.get('mass', ()), dtype=np.float64)
            if not len(masses):
                continue
            chosen = np.argsort(-masses)[:min(per_layer, len(masses))]
            selected[layer] = {int(k) for k in chosen}
            role = 'concetto generale' if layer == 1 else f'concetto del livello {layer}'
            for k in chosen:
                enters, follows = self._concept_token_labels(li, int(k), decode)
                nodes.append(dict(
                    id=f'L{layer}_C{int(k)}', group=1, layer=layer, concept=int(k),
                    mass=float(masses[int(k)]), role=role, enters=enters, follows=follows,
                    examples=enters[:2] + follows[:2], heads=1,
                ))
            if layer == last_layer:
                for a, b, w in (getattr(self.model, 'edges', None) or ()):
                    a, b = int(a), int(b)
                    if a in selected[layer] and b in selected[layer] and a != b and float(w) > 1e-3:
                        edges.append(dict(source=f'L{layer}_C{a}', target=f'L{layer}_C{b}',
                                          weight=float(w), kind='legge'))
            parents = lv.get('parents')
            if layer > 1 and parents is not None and (layer - 1) in selected:
                p_mat = np.asarray(parents, dtype=np.float64)
                parent_masses = np.asarray(lvs[li - 1]['mass'], dtype=np.float64)
                for c_int in selected[layer]:
                    col = p_mat[:, c_int]
                    added = 0
                    for p_idx in np.argsort(-col):
                        p_int = int(p_idx)
                        if p_int not in selected[layer - 1]:
                            continue
                        share = float(col[p_int])
                        if share < 0.06 and added >= 1:
                            break
                        if share <= 1e-3:
                            break
                        lift = share / max(float(parent_masses[p_int]), 1e-6)
                        edges.append(dict(
                            source=f'L{layer - 1}_C{p_int}', target=f'L{layer}_C{c_int}',
                            weight=float(share * masses[c_int]), parent_share=share, lift=float(lift), kind='porta a',
                        ))
                        added += 1
                        if added >= 4:
                            break
        total = int(sum(int(lv.get('concepts', 0)) for lv in lvs))
        return dict(nodes=nodes, edges=edges, shown=len(nodes), total=total)

    def explain(self, prompt_ids, produced_ids, decode):
        """Trace each generated token through the tabular concept level that produced it."""
        if self.causal_encoder is None or self.model is None:
            return None
        prompt_list = [int(t) for t in prompt_ids]
        produced = [int(t) for t in produced_ids]
        if not prompt_list or not produced:
            return None
        full = np.asarray(prompt_list + produced, np.int64)
        words = [str(decode([int(t)])) for t in full]
        enc = self.causal_encoder
        views = enc.extract_views(full)
        info = self.graph(top=64, decode=decode)
        names = {n['id']: f"{', '.join((n.get('enters') or ())[:2])} → {', '.join((n.get('follows') or ())[:2])}"
                 for n in (info.get('nodes') or ())}
        head = self.model.observed_targets.get('y') or {}
        prior = np.asarray(head.get('prior', np.ones(self.vocabulary))).reshape(-1)
        levels = list(getattr(self.model, 'levels', None) or ())
        layer = int(levels[-1].get('depth', len(levels) or 1)) if levels else 1
        steps = []
        for step_idx in range(len(produced)):
            pos = len(prompt_list) + step_idx
            src = pos - 1
            token = int(full[pos])
            row = enc.compact_features_from_views(views, np.array([src], np.int64))[0]
            frame = self._row_frame(row, full[src])
            t = self.model.assignments(frame)[0]
            prob = np.asarray(self.model.predict_proba(frame, 'y')[0][0], np.float64)
            best_k = int(np.argmax(t))
            cid = f'L{layer}_C{best_k}'
            if cid not in names:
                ent, fol = self._concept_token_labels(max(len(levels) - 1, 0), best_k, decode)
                names[cid] = f"{', '.join(ent[:2])} → {', '.join(fol[:2])}"
            says = [(str(decode([int(ti)])), float(prob[int(ti)])) for ti in np.argsort(-prob)[:3]]
            p_tok = float(prob[token])
            reference = float(prior[token]) if token < len(prior) else 1e-300
            effect = float(math.log(max(p_tok, 1e-300)) - math.log(max(reference, 1e-300)))
            looked, total = [], 0.0
            for lag_off, weight in ((0, 1.0), (1, 0.7), (2, 0.45)):
                if src - lag_off >= 0:
                    looked.append((int(src - lag_off), weight))
                    total += weight
            looked = [[j, round(float(w / max(total, 1e-6)), 4)] for j, w in looked[:6]]
            steps.append(dict(
                position=pos, token=token, logp=float(math.log(max(p_tok, 1e-300))),
                levels=[dict(level=layer, says=says, effect=effect,
                             lit=[dict(id=cid, membership=float(t[best_k]), looked=looked, held=looked[:2])])],
                memory=dict(weight=0.0, sources=[]),
            ))
        return dict(words=words, prompt_length=len(prompt_list), steps=steps, names=names)

    # ---- persistence (v3: the tabular state of the causal table) -------------------
    def _tensors(self):
        enc = self.causal_encoder
        cm = self.model
        head = cm.observed_targets['y']
        standard = list(head['categories']) == [f't{v}' for v in range(self.vocabulary)]
        meta = dict(
            format='acan-unified-tabular-concept-model/v3',
            vocabulary=self.vocabulary, eos=self.eos, embed_dim=self.embed_dim, seed=self.seed,
            max_concepts=self.max_concepts, decode_temperature=self.decode_temperature,
            covariance=self.covariance, concept_options=self.concept_options, auto_dim=self.auto_dim,
            rows=int(getattr(cm, 'rows', 0) or 0),
            feature_names=self._names, ema_horizons=list(enc.ema_horizons),
            max_local_order=int(enc.max_local_order), anchor_dim=int(enc.anchor_dim),
            episodic=bool(enc.episodic), identity_columns=bool(enc.identity), doc_p90=float(self._doc_p90),
            standard_categories=standard, categories=None if standard else list(head['categories']),
            kappa=float(cm.kappa), head_kappa=float(head['kappa']), above=cm.above is not None,
            segments=self.segments, semantic_weight=float(head.get('semantic_weight', 1.)),
            profile=bool(enc.profile),
            key_categories={name: list(cm.encoder.categories[name]) for name in (cm.encoder.categorical or [])},
        )
        levels = list(getattr(cm, 'levels', None) or ())
        meta['levels'] = [dict(depth=int(lv.get('depth', i + 1)), concepts=int(lv.get('concepts', 0)))
                          for i, lv in enumerate(levels)]
        shallow = list(head.get('shallow') or ())
        meta['shallow'] = len(shallow)
        meta['graph_head'] = bool(head.get('graph', True))
        tensors = {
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
        proj = getattr(cm, 'projection', None)
        if proj is not None:
            meta['projection'] = True
            tensors['cm.proj.W'] = np.ascontiguousarray(proj['W'], np.float64)
            tensors['cm.proj.mean'] = np.ascontiguousarray(proj['mean'], np.float64)
            tensors['cm.proj.std'] = np.ascontiguousarray(proj['std'], np.float64)
            if proj.get('W0') is not None:
                tensors['cm.proj.W0'] = np.ascontiguousarray(proj['W0'], np.float32)
        if 'counts' in head:
            tensors['head.counts'] = np.ascontiguousarray(head['counts'], np.float32)
            tensors['head.prior'] = np.ascontiguousarray(np.asarray(head['prior']).reshape(-1), np.float64)
        if head.get('target_sum') is not None:
            tensors['head.target_sum'] = np.ascontiguousarray(head['target_sum'], np.float32)
        for i, part in enumerate(shallow):
            tensors[f'head.shallow.{i}.counts'] = np.ascontiguousarray(part['counts'], np.float32)
        cond = head.get('conditional')
        if cond is not None and float(cond.get('beta', 0.)) > 0.:
            meta['conditional'] = dict(level=int(cond['level']), lam=float(cond.get('lam', 0.)),
                                       beta=float(cond['beta']))
            tensors['head.cond.W'] = np.ascontiguousarray(cond['W'], np.float32)
            tensors['head.cond.mu_x'] = np.ascontiguousarray(cond['mu_x'], np.float32)
            if cond.get('b') is not None:
                tensors['head.cond.b'] = np.ascontiguousarray(cond['b'], np.float32)
            if cond.get('mu_work') is not None:
                tensors['head.cond.mu_work'] = np.ascontiguousarray(cond['mu_work'], np.float32)
        identity = head.get('identity')
        if identity is not None:                             # the nested levels of the categorical columns
            meta['identity'] = dict(columns=list(identity['columns']), kappa=float(identity['kappa']),
                                    levels=int(len(identity['levels'])),
                                    weight=float(identity.get('weight', 1.)))
            for i, level in enumerate(identity['levels']):
                tensors[f'head.id.{i}.cells'] = np.ascontiguousarray(level['cells'], np.int64)
                tensors[f'head.id.{i}.pair'] = np.ascontiguousarray(level['pair'], np.int64)
                tensors[f'head.id.{i}.pc'] = np.ascontiguousarray(level['pc'], np.float64)
                tensors[f'head.id.{i}.mass'] = np.ascontiguousarray(level['mass'], np.float64)
                tensors[f'head.id.{i}.dis'] = np.ascontiguousarray(level['dis'], np.float64)
                tensors[f'head.id.{i}.buckets'] = np.array([int(level['buckets'])], np.int64)
        for key in STAT_KEYS + ('N',):
            if key in cm.statistics:
                tensors[f'st.{key}'] = np.ascontiguousarray(cm.statistics[key], np.float64)
            if cm.above is not None and key in cm.above:
                tensors[f'ab.{key}'] = np.ascontiguousarray(cm.above[key], np.float64)
        d_ctx = int(enc.context_dim)
        for i, lv in enumerate(levels):
            stats = lv.get('statistics', {})
            for key in STAT_KEYS + ('N',):
                if key in stats:
                    tensors[f'lv.{i}.{key}'] = np.ascontiguousarray(stats[key], np.float64)
            if lv.get('mass') is not None:
                tensors[f'lv.{i}.mass'] = np.ascontiguousarray(lv['mass'], np.float64)
            if lv.get('parents') is not None:
                tensors[f'lv.{i}.parents'] = np.ascontiguousarray(lv['parents'], np.float64)
            if proj is not None and lv.get('table') is not None and lv['table']['U'].shape[1] >= d_ctx:
                tensors[f'lv.{i}.table_C'] = np.ascontiguousarray(lv['table']['C'], np.float64)
                tensors[f'lv.{i}.table_U'] = np.ascontiguousarray(lv['table']['U'][:, :d_ctx], np.float32)
        tensors['tabular_concept_model.meta'] = np.frombuffer(
            json.dumps(meta, ensure_ascii=False).encode('utf-8'), np.uint8).copy()
        return tensors

    def nbytes(self):
        return int(sum(np.asarray(value).nbytes for value in self._tensors().values())) if self.model is not None else 0

    def _clear_reports(self):
        if self.model is not None and hasattr(self.model, 'report'):
            self.model.report = None

    def save(self, path):
        self._clear_reports()
        self._save_safetensors_native(self._tensors(), path)
        return path

    @classmethod
    def load(cls, path):
        tensors = cls._load_safetensors_native(str(path))
        meta_bytes = tensors.get('tabular_concept_model.meta', tensors.get('meta'))
        if meta_bytes is None:
            raise ValueError('Checkpoint senza metadati del modello tabellare.')
        meta = json.loads(meta_bytes.tobytes().decode('utf-8'))
        if meta.get('format') != 'acan-unified-tabular-concept-model/v3':
            raise ValueError('Checkpoint di un formato ritirato: riaddestrare con il modello unico (v3).')
        id_cols = bool(meta.get('identity_columns', bool(meta.get('key_categories'))))
        obj = cls(
            meta['vocabulary'], eos=meta.get('eos', 0), embed_dim=meta.get('embed_dim', 32),
            seed=meta.get('seed', 0), max_concepts=meta.get('max_concepts', 512),
            decode_temperature=meta.get('decode_temperature', 1.0), covariance=meta.get('covariance', False),
            auto_dim=meta.get('auto_dim', True), episodic=bool(meta.get('episodic', False)),
            identity=id_cols,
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
            eos=obj.eos, segments=int(meta.get('segments', 32)), episodic=bool(meta.get('episodic', False)),
            profile_embeddings=(np.asarray(tensors['enc.target_embeddings'], np.float32)
                                if meta.get('profile') else None),
            phase=bool(meta.get('segments')), identity=id_cols,
        )
        obj.causal_encoder = enc
        obj.encoder = enc
        obj._names = list(meta['feature_names'])
        obj._doc_p90 = float(meta.get('doc_p90', 0.0))
        cm = ConceptModel(max_concepts=obj.max_concepts, seed=obj.seed,
                          covariance=obj.covariance, **obj.concept_options)
        encoder = Encoder()
        keys = {name: list(values) for name, values in (meta.get('key_categories') or {}).items()}
        if any(name.startswith(('key', 'back')) for name in keys):
            raise ValueError('Checkpoint di una versione precedente (colonne di chiave): va riaddestrato.')
        encoder.numeric = [name for name in obj._names if name not in keys]
        encoder.categorical = list(keys)
        encoder.categories = keys
        encoder.offsets, width = {}, 0
        for name in encoder.categorical:
            encoder.offsets[name] = width
            width += len(encoder.categories[name])
        encoder.width = width
        encoder.mean = tensors['cm.mean'].astype(np.float64)
        encoder.std = tensors['cm.std'].astype(np.float64)
        cm.encoder = encoder
        cm.labels = []
        cm.category_regions = {}
        cm.levels = []
        if meta.get('projection') and 'cm.proj.W' in tensors:
            cm.projection = dict(
                W=tensors['cm.proj.W'].astype(np.float64),
                mean=tensors['cm.proj.mean'].astype(np.float64),
                std=tensors['cm.proj.std'].astype(np.float64),
                W0=tensors['cm.proj.W0'].astype(np.float64) if 'cm.proj.W0' in tensors else None,
            )
        cm.weights = cm.train_weights = cm._weights(0.)
        cm.kappa = float(meta['kappa'])
        cm.distinct = True
        cm.root_p = tensors['cm.root_p'].astype(np.float64)
        cm.root_g = tensors['cm.root_g'].astype(np.float64)
        cm.resolution = tensors['cm.resolution'].astype(np.float64)
        cm.rows = int(meta.get('rows', 0) or 0)
        cm.cross = None
        cm.cov = np.zeros(0, int)
        cm.statistics = {key: tensors[f'st.{key}'].astype(np.float64) for key in STAT_KEYS if f'st.{key}' in tensors}
        if 'st.N' in tensors:
            cm.statistics['N'] = tensors['st.N'].astype(np.float64)
        cm.statistics.setdefault('N', np.zeros((len(cm.statistics['C']), 0), np.float64))
        cm.above = (
            {key: tensors[f'ab.{key}'].astype(np.float64) for key in STAT_KEYS if f'ab.{key}' in tensors}
            if meta.get('above') else None
        )
        if cm.above is not None:
            if 'ab.N' in tensors:
                cm.above['N'] = tensors['ab.N'].astype(np.float64)
            cm.above.setdefault('N', np.zeros((len(cm.above['C']), 0), np.float64))
        categories = meta.get('categories') or [f't{v}' for v in range(obj.vocabulary)]
        head = dict(categories=list(categories), kappa=float(meta['head_kappa']),
                    probability=tensors['head.probability'].astype(np.float64))
        shallow = False
        if 'head.counts' in tensors:
            counts = tensors['head.counts'].astype(np.float64)
            head.update(counts=counts, mass=counts.sum(1, keepdims=True),
                        distinct=(counts > 1e-9).sum(1, keepdims=True),
                        prior=tensors['head.prior'].astype(np.float64))
            if 'head.target_sum' in tensors:                 # the semantic base measure of the reading
                head['target_sum'] = tensors['head.target_sum'].astype(np.float64)
                head['embeddings'] = np.asarray(enc.target_embeddings, np.float64)
                head['semantic_weight'] = float(meta.get('semantic_weight', 1.))
            info = meta.get('identity')
            if info:
                levels = [dict(cells=tensors[f'head.id.{i}.cells'].astype(np.int64),
                               pair=tensors[f'head.id.{i}.pair'].astype(np.int64),
                               pc=tensors[f'head.id.{i}.pc'].astype(np.float64),
                               mass=tensors[f'head.id.{i}.mass'].astype(np.float64),
                               dis=tensors[f'head.id.{i}.dis'].astype(np.float64),
                               buckets=int(tensors[f'head.id.{i}.buckets'][0]))
                          for i in range(int(info.get('levels', 0)))]
                head['identity'] = dict(columns=list(info['columns']), kappa=float(info['kappa']),
                                        prior=head['prior'], categories=len(head['categories']), levels=levels,
                                        weight=float(info.get('weight', 1.)))
            parts = []
            for i in range(int(meta.get('shallow', 0) or 0)):
                key = f'head.shallow.{i}.counts'
                if key not in tensors:
                    parts = []
                    break
                part = tensors[key].astype(np.float64)
                parts.append(dict(counts=part, mass=part.sum(1, keepdims=True),
                                  distinct=(part > 1e-9).sum(1, keepdims=True)))
            if parts:
                head['shallow'] = parts
                head['graph'] = bool(meta.get('graph_head', True))
                shallow = True
        cond_meta = meta.get('conditional')
        if cond_meta and 'head.cond.W' in tensors:
            w_arr = tensors['head.cond.W'].astype(np.float32)
            mu_arr = tensors['head.cond.mu_x'].astype(np.float32)
            b_arr = (tensors['head.cond.b'].astype(np.float32) if 'head.cond.b' in tensors
                     else np.einsum('kd,kdl->kl', mu_arr, w_arr))
            head['conditional'] = dict(
                level=int(cond_meta['level']), label=None,
                W=w_arr, mu_x=mu_arr, b=b_arr,
                mu_work=(tensors['head.cond.mu_work'].astype(np.float32)
                         if 'head.cond.mu_work' in tensors else None),
                basis=np.asarray(enc.target_embeddings, np.float32),
                lam=float(cond_meta.get('lam', 0.)), beta=float(cond_meta['beta']),
            )
        cm.observed_targets = {'y': head}
        cm.levels = []
        for i, info in enumerate(meta.get('levels') or ()):
            stats_lv = {key: tensors[f'lv.{i}.{key}'].astype(np.float64)
                        for key in STAT_KEYS + ('N',) if f'lv.{i}.{key}' in tensors}
            if 'C' not in stats_lv:
                continue
            stats_lv.setdefault('N', np.zeros((len(stats_lv['C']), 0), np.float64))
            concepts = int(info.get('concepts', len(stats_lv['C'])))
            mass = (tensors[f'lv.{i}.mass'] if f'lv.{i}.mass' in tensors
                    else stats_lv['C'] / max(float(stats_lv['C'].sum()), 1e-12))
            table_lv = stats_lv
            if f'lv.{i}.table_C' in tensors and f'lv.{i}.table_U' in tensors:
                table_lv = dict(C=tensors[f'lv.{i}.table_C'].astype(np.float64),
                                U=tensors[f'lv.{i}.table_U'].astype(np.float64))
            cm.levels.append(dict(
                depth=int(info.get('depth', i + 1)), concepts=concepts, pair_criterion=0.0, score=0.0,
                mass=np.asarray(mass, np.float64), parents=tensors.get(f'lv.{i}.parents'),
                statistics=stats_lv, table=table_lv,
            ))
        if shallow and head.get('shallow') and cm._graph_levels():
            head['probability'] = cm._head_read(head)
        else:
            head.pop('shallow', None)
            head.pop('graph', None)
        obj.model = cm
        return obj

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
        header, chunks, offset = {}, [], 0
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


def save_fit_state(path, state):
    """The state of a pass of the chunked fit, so another run goes on from there."""
    import pickle
    with open(path, 'wb') as stream:
        pickle.dump(state, stream, protocol=4)


def load_fit_state(path):
    import pickle
    with open(path, 'rb') as stream:
        return pickle.load(stream)


def train_tabular_next_token(sequences, vocabulary, embed_dim=32, semantic=True, max_rows=None,
                             progress=None, calibration_sequences=None, space_sequences=None,
                             resume=None, checkpoint=None, checkpoint_rows=0, decode=None, answers=None,
                             **options):
    """Train the unified tabular next-token model on a corpus: text is only a causal table."""
    options = dict(options)
    model = TabularNextTokenModel(
        vocabulary, embed_dim=embed_dim, semantic=semantic, eos=int(options.pop('eos', 0)),
        decode=decode, answers=answers, **options,
    )
    return model.fit(sequences, max_rows=max_rows, progress=progress,
                     calibration_sequences=calibration_sequences, space_sequences=space_sequences,
                     resume=resume, checkpoint=checkpoint, checkpoint_rows=checkpoint_rows)
