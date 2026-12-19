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
from .tabular_text import CausalTabularTextEncoder, build_canonical_semantic_space, token_salience_gates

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
                                           last=self.ids[-1] if self.ids else None,
                                           previous=self.ids[-2] if len(self.ids) > 1 else None)


class TabularNextTokenModel:
    """Unified ACAN 12 model: the tabular ``ConceptModel`` applied to the causal table of a text."""

    EMA_HORIZONS = (8, 64, 512)

    def __init__(self, vocabulary, groups=None, token_vocab=None, ngram_vocab=None,
                 segments=32, window=1_048_576, eos=0, factorized=False,
                 max_concepts=512, seed=0, semantic=False, embeddings=None,
                 decode_temperature=1.0, embed_dim=32, multiview=None, auto_dim=True,
                 covariance=False, chunk_rows=8192, growth_every=200_000, symbol_keys=0,
                 episodic=False, **concept_options):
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
        self.episodic = bool(episodic)                 # per-document cue memory of the encoder
        self.segments = max(1, int(segments))           # phase of the position inside a segment
        self.chunk_rows = max(int(chunk_rows), 128)
        self.growth_every = max(0, int(growth_every))
        self.symbol_keys = max(0, int(symbol_keys))    # bucket columns for the identity of the last symbols
        self.symbol_bits = 5
        self.concept_options = dict(concept_options, growth_every=self.growth_every)
        self._calibration_docs = []
        self._calibration_cache = None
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
        seen_norms = norms[counts > 2]
        med_norm = max(float(np.median(seen_norms)) if len(seen_norms) else float(np.median(norms)), 1e-6)
        e_y_table = (e_y.astype(np.float64) / norms * (2.5 * med_norm * np.tanh(norms / (2.5 * med_norm)))).astype(np.float32)
        # The context aggregates stay in the context basis E_x (it tells which token came before, the
        # geometry partitions by it); the follower profile of the last token E_y[w_t] is a group of
        # columns of its own, in the target basis: the direction the head must read.
        self.causal_encoder = CausalTabularTextEncoder(
            self.vocabulary,
            target_embeddings=e_y_table,
            context_embeddings=e_x,
            profile_embeddings=e_y_table,
            salience=sal,
            ema_horizons=self.EMA_HORIZONS,
            max_local_order=3,
            anchor_dim=min(16, d_ctx),
            eos=self.eos,
            episodic=self.episodic,
            segments=self.segments,
        )
        self.encoder = self.causal_encoder
        self._names = list(self.causal_encoder.compact_feature_names)
        return self.causal_encoder

    # ---- text -> causal table ------------------------------------------------------
    def _with_keys(self, frame, last, previous=None):
        """Add the identity of the last symbols to rows, as bucket columns the concepts can read.

        The embeddings say how similar two contexts look; the buckets say which symbol came
        last (``symbol_bits`` bits each, ``symbol_keys`` columns: 32**3 holds 32768 symbols) and
        which came before it (``back0..``, the same digits of the symbol at t-2). A group of columns
        is the exact name of a symbol (the digits are a bijection on 32768 tokens), so a concept can
        hold the memory of a lexical context — one symbol or one pair — and not only of a region.
        """
        if not self.symbol_keys or last is None or not len(frame):
            return frame
        last = np.asarray(last, np.int64).reshape(-1)
        if len(last) != len(frame):
            return frame
        mask = (1 << self.symbol_bits) - 1
        frame = frame.copy()
        for j in range(self.symbol_keys):
            frame[f'key{j}'] = ((last >> (self.symbol_bits*j)) & mask).astype(str)
        if previous is not None and len(previous) == len(last):
            previous = np.asarray(previous, np.int64).reshape(-1)
            for j in range(self.symbol_keys):
                digits = ((previous >> (self.symbol_bits*j)) & mask).astype(str).astype(object)
                digits[previous < 0] = None
                frame[f'back{j}'] = digits
        return frame

    def _key_groups(self):
        """The groups of key columns that name a symbol: the last one, and the pair with the one before.

        ``ConceptModel`` cuts a concept along the name its key columns carry: the group of the last
        symbol comes first, the pair (last, before) second. A concept for a pair is born only when
        the held-out rows of that pair pay for it, and the reading falls back through the levels
        above: the interaction of the two symbols is a concept of the graph, not a table.
        """
        if not self.symbol_keys:
            return []
        last = [f'key{j}' for j in range(self.symbol_keys)]
        return [last, last + [f'back{j}' for j in range(self.symbol_keys)]]

    def _table(self, ids, positions=None):
        ids = np.asarray(ids, np.int64).reshape(-1)
        if len(ids) < 2 or self.causal_encoder is None:
            return pd.DataFrame(columns=self._names)
        views = self.causal_encoder.extract_views(ids)
        pos = np.arange(len(ids) - 1, dtype=np.int64) if positions is None else np.asarray(positions, np.int64)
        pos = pos[(pos >= 0) & (pos < len(ids))]
        if not len(pos):
            return pd.DataFrame(columns=self._names)
        frame = pd.DataFrame(self.causal_encoder.compact_features_from_views(views, pos), columns=self._names)
        before = np.where(pos >= 1, ids[np.maximum(pos - 1, 0)], -1)
        return self._with_keys(frame, ids[pos], before)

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

    def _calibration_frame(self, sequences=None):
        """Held-out rows a structure proposal is judged on, sampled to ``calibration_rows``."""
        if sequences is None and self._calibration_cache is not None:
            return self._calibration_cache
        documents = self._documents(sequences) if sequences is not None else (self._calibration_docs or [])
        cap = int(getattr(self.model, 'calibration_rows', 1024) or 1024)
        # A row per token, so the first tokens of the held-out text already hold more rows than are judged.
        budget, take = cap + len(documents) + 1, []
        for ids in documents:
            if len(ids) < 2 or budget <= 0:
                continue
            piece = ids[:max(2, min(len(ids), budget))]
            take.append(piece)
            budget -= len(piece) - 1
        frames = [self._table(ids) for ids in take]
        frames = [frame for frame in frames if len(frame)]
        if not frames:
            return None
        frame = self._pack(frames, [], False)
        if len(frame) > cap:
            keep = np.unique(np.linspace(0, len(frame) - 1, cap).round().astype(int))
            frame = frame.iloc[keep].reset_index(drop=True)
        if sequences is None:
            self._calibration_cache = frame
        return frame

    def _calibration_pairs(self, sequences, cap=None):
        """Held-out rows and the symbol that follows them, sampled to ``calibration_rows``.

        They serve the recalibration of the lexical head's smoothing while the counts grow: the
        rows never took part in any count, so the candidate readings can be compared fairly.
        Only the text the caller gives is used: the rows kept from the fit may later become
        training rows of the stream, and a reading chosen on counts that contain them would
        overfit.
        """
        documents = self._documents(sequences) if sequences is not None else []
        cap = int(cap or getattr(self.model, 'calibration_rows', 1024) or 1024)
        budget, frames, targets = cap + len(documents) + 1, [], []
        for ids in documents:
            if len(ids) < 2 or budget <= 0:
                continue
            piece = ids[:max(2, min(len(ids), budget))]
            table = self._table(piece)
            if len(table):
                frames.append(table)
                targets.append(np.asarray(piece, np.int64)[1:])
            budget -= len(piece) - 1
        if not frames:
            return None
        frame, values = self._pack(frames, targets, True)
        if len(frame) > cap:
            keep = np.unique(np.linspace(0, len(frame) - 1, cap).round().astype(int))
            frame, values = frame.iloc[keep].reset_index(drop=True), values[keep]
        return frame, values

    def _calibration_pool(self, sequences):
        """The held-out rows a cut along a symbol name is judged on.

        Larger than the sample every other proposal is judged on: a cut on one name changes the
        reading only for the rows that carry that name, and the paired test needs enough of them.
        """
        cap = int(getattr(self.model, 'calibration_pool', 2048) or 2048)
        return self._calibration_pairs(sequences, cap=cap)

    # ---- learning ------------------------------------------------------------------
    def fit(self, sequences, max_rows=None, progress=None, calibration_sequences=None, space_sequences=None,
            resume=None, checkpoint=None, checkpoint_rows=0, learned=None):
        """Learn from a corpus as the tabular model learns from a table: one call, four passes.

        ``resume`` is a state saved by ``checkpoint(phase, state)``: the passes it names are not run
        again; ``learned`` is the model already found in those passes (levels and statistics).
        """
        documents = self._documents(sequences, max_rows)
        if not documents:
            self._clear_reports()
            return self
        self._ensure_causal_encoder(space_sequences if space_sequences is not None else documents)
        validation = self._documents(calibration_sequences)
        if not validation:
            cut = max(1, len(documents) // 10)
            documents, validation = (documents[:-cut], documents[-cut:]) if len(documents) > 2 else (documents, documents)
        model = learned if learned is not None else ConceptModel(max_concepts=self.max_concepts, seed=self.seed,
                                                                 covariance=self.covariance, **self.concept_options)
        model.key_groups = self._key_groups()
        model.report = progress
        if resume and resume.get('encoder') is not None:
            model.encoder = resume['encoder']
        try:
            model.fit_chunks(lambda skip=0: self._frames(documents, skip=skip), labels=(), progress=progress,
                             resume=resume, checkpoint=checkpoint, checkpoint_rows=checkpoint_rows)
            categories = [f't{v}' for v in range(self.vocabulary)]
            held = next(self._frames(validation, with_targets=True))
            if 'y' not in getattr(model, 'observed_targets', {}):
                model.fit_observed_target('y', categories, self._frames(documents, with_targets=True),
                                          [held], hierarchical=True,
                                          embeddings=self.causal_encoder.target_embeddings)
            model.select_target_kappa('y', [held])
        finally:
            model.report = None
        self.model = model
        self._calibration_docs = [np.asarray(ids, np.int64) for ids in validation]
        self._calibration_cache = None
        if progress is not None:
            rows = int(getattr(model, 'rows', 0))
            progress(dict(phase='done', rows=rows, total=rows, concepts=self.concepts()))
        self._clear_reports()
        return self

    def partial_fit(self, sequences, max_rows=None, step=None, progress=None, calibration_sequences=None):
        """One incremental step on a new block: additive geometry, additive lexical counts, growth.

        The default ``step=None`` adds the block's sufficient statistics to the ones already
        accumulated (no forgetting), so the concepts keep sharpening with every token read; a
        fixed rate is kept for callers that ask for it. The geometry may also grow (a concept
        for unrecognized rows, a split of a heterogeneous concept, the union of two collinear
        ones), judged on rows the block never saw; the lexical head follows the new concepts,
        so the reading stays the same law, and whenever the structure is proposed its
        smoothing is chosen again on the same held-out rows as the counts grow. The held-out
        rows bring their targets: the proposals are judged on the log-likelihood of what the
        model is for, the next symbol, and not on the unsupervised reading of the features;
        the block brings its own, so every new or divided concept is judged with the counts
        of the symbols it really claims.
        """
        if self.model is None or 'y' not in getattr(self.model, 'observed_targets', {}):
            return self.fit(sequences, max_rows=max_rows, progress=progress, calibration_sequences=calibration_sequences)
        documents = self._documents(sequences, max_rows)
        if not documents:
            return self
        frame = self._pack([self._table(ids) for ids in documents if len(ids) >= 2], [], False)
        block_targets = np.concatenate([np.asarray(ids, np.int64)[1:] for ids in documents if len(ids) >= 2]) \
            if len(frame) else None
        if block_targets is not None and len(block_targets) != len(frame):
            block_targets = None
        if len(frame):
            pairs = self._calibration_pairs(calibration_sequences) if calibration_sequences is not None else None
            pool = self._calibration_pool(calibration_sequences) if calibration_sequences is not None else None
            calibration = pool[0] if pool is not None else (pairs[0] if pairs is not None else None)
            judged = None if pool is None else ('y', pool[1])
            attempt = getattr(self.model, '_growth_rows', None)
            self.model.partial_fit(frame, labels=(), step=step, calibration=calibration, judged=judged,
                                   targets=block_targets)
            for part, targets in self._frames(documents, with_targets=True):
                self.model.update_observed_target('y', part, targets)
            if pairs is not None and getattr(self.model, '_growth_rows', None) != attempt:
                self.model.select_target_kappa('y', [pairs])
        if progress is not None:
            progress(dict(phase='done', rows=len(frame), total=len(frame), concepts=self.concepts()))
        self._clear_reports()
        return self

    # ---- reading -------------------------------------------------------------------
    def distribution_row(self, row, last=None, previous=None):
        frame = pd.DataFrame(np.asarray(row, np.float32).reshape(1, -1), columns=self._names)
        frame = self._with_keys(frame, None if last is None else np.asarray([last], np.int64),
                                None if previous is None else np.asarray([previous], np.int64))
        probability, _ = self.model.predict_proba(frame, 'y')
        return np.asarray(probability[0], np.float64)

    def distribution(self, ids):
        ids = np.asarray(ids, np.int64).reshape(-1)
        if self.model is None or len(ids) < 1:
            return np.full(self.vocabulary, 1.0 / max(self.vocabulary, 1))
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
        for start in range(0, len(pos), 64):
            block = pos[start:start + 64]
            frame = self._table(ids, positions=block - 1)
            probability, _ = self.model.predict_proba(frame, 'y')
            chosen = probability[np.arange(len(block)), ids[block]]
            out[start:start + 64] = np.log(np.maximum(chosen, 1e-300))
        return out

    def prepare_eval_batch(self, sequences, limit=2048):
        documents = self._documents(sequences)
        if not documents or self.model is None:
            return None
        counts = [len(doc) - 1 for doc in documents]
        total = max(sum(counts), 1)
        frames, targets = [], []
        for doc, count in zip(documents, counts):
            take = max(1, int(round(int(limit) * count / total)))
            positions = np.unique(np.linspace(1, len(doc) - 1, min(take, count)).round().astype(np.int64))
            frames.append(self._table(doc, positions=positions - 1))
            targets.append(doc[positions])
        return dict(frame=pd.concat(frames, ignore_index=True), y=np.concatenate(targets))

    def eval_batch_nll(self, batch, kinds=None, state=None):
        if self.model is None or not batch or not len(batch.get('y', [])):
            return float(math.log(max(self.vocabulary, 2)))
        frame, targets = batch['frame'], batch['y']
        losses = np.empty(len(targets), np.float64)
        for start in range(0, len(targets), 64):
            probability, _ = self.model.predict_proba(frame.iloc[start:start + 64], 'y')
            chosen = probability[np.arange(len(probability)), targets[start:start + 64]]
            losses[start:start + 64] = np.log(np.maximum(chosen, 1e-300))
        if kinds is not None and state is not None:
            from .media import error_by_kind
            state['nll_by_kind'] = error_by_kind(losses, targets, kinds)
        return float(-losses.mean())

    def cursor(self, ids=()):
        return _CausalTableCursor(self, ids)

    prediction_cursor = cursor

    @staticmethod
    def _penalised(distribution, seen, penalty=1.0, ngram=0, stop_set=()):
        """Rewrite a distribution before the draw: repeated symbols weigh ``1/penalty``, repeated n-grams are barred."""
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
        """Generate tokens causally. The decoder guard bars the loops of a deterministic argmax."""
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
                dist = self._penalised(dist, seen, penalty, ngram, stop_set)
            token = _draw_token(dist, temperature=temp, rng=rng)
            if stop_set and token in stop_set:
                break
            produced.append(token)
            seen.append(token)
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
                episodic_active=False,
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
        statistics = (levels[level_idx]['statistics'] if 0 <= level_idx < len(levels)
                      else self.model.statistics)
        c_val = max(float(statistics['C'][concept_idx]), 1e-12)
        d_ctx = enc.context_dim
        mean, std = self.model.encoder.mean, self.model.encoder.std
        mu_x0 = (statistics['U'][concept_idx, :d_ctx] / c_val) * std[:d_ctx] + mean[:d_ctx]
        ctx_scores = enc.context_embeddings @ mu_x0.astype(np.float32)
        if 0 <= self.eos < len(ctx_scores):
            ctx_scores = ctx_scores.copy()
            ctx_scores[self.eos] = -np.inf
        enters = [self._decode_token_label(int(i), decode) for i in np.argsort(-ctx_scores)[:k_words]]
        head = self.model.observed_targets.get('y')
        if head is not None:
            row = np.asarray(head['probability'][concept_idx], np.float64).copy()
            if 0 <= self.eos < len(row):
                row[self.eos] = -1.0
            fol_ids = np.argsort(-row)[:k_words]
        else:
            fol_ids = np.zeros(0, np.int64)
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
            frame = pd.DataFrame(np.asarray(row, np.float32).reshape(1, -1), columns=self._names)
            before = np.asarray([full[src - 1] if src >= 1 else -1], np.int64)
            frame = self._with_keys(frame, np.asarray([full[src]], np.int64), before)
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
            episodic=bool(enc.episodic), doc_p90=float(self._doc_p90),
            standard_categories=standard, categories=None if standard else list(head['categories']),
            kappa=float(cm.kappa), head_kappa=float(head['kappa']), above=cm.above is not None,
            symbol_keys=self.symbol_keys, symbol_bits=self.symbol_bits, key_groups=self._key_groups(),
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
            'tabular_concept_model.meta': np.frombuffer(json.dumps(meta, ensure_ascii=False).encode('utf-8'), np.uint8).copy(),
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
        if 'counts' in head:
            tensors['head.counts'] = np.ascontiguousarray(head['counts'], np.float32)
            tensors['head.prior'] = np.ascontiguousarray(np.asarray(head['prior']).reshape(-1), np.float64)
        if head.get('target_sum') is not None:
            tensors['head.target_sum'] = np.ascontiguousarray(head['target_sum'], np.float32)
        for i, part in enumerate(shallow):
            tensors[f'head.shallow.{i}.counts'] = np.ascontiguousarray(part['counts'], np.float32)
        for key in STAT_KEYS + ('N',):
            if key in cm.statistics:
                tensors[f'st.{key}'] = np.ascontiguousarray(cm.statistics[key], np.float64)
            if cm.above is not None and key in cm.above:
                tensors[f'ab.{key}'] = np.ascontiguousarray(cm.above[key], np.float64)
        for i, lv in enumerate(levels):
            stats = lv.get('statistics', {})
            for key in STAT_KEYS + ('N',):
                if key in stats:
                    tensors[f'lv.{i}.{key}'] = np.ascontiguousarray(stats[key], np.float64)
            if lv.get('mass') is not None:
                tensors[f'lv.{i}.mass'] = np.ascontiguousarray(lv['mass'], np.float64)
            if lv.get('parents') is not None:
                tensors[f'lv.{i}.parents'] = np.ascontiguousarray(lv['parents'], np.float64)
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
        obj = cls(
            meta['vocabulary'], eos=meta.get('eos', 0), embed_dim=meta.get('embed_dim', 32),
            seed=meta.get('seed', 0), max_concepts=meta.get('max_concepts', 512),
            decode_temperature=meta.get('decode_temperature', 1.0), covariance=meta.get('covariance', False),
            auto_dim=meta.get('auto_dim', True), symbol_keys=meta.get('symbol_keys', 0),
            episodic=bool(meta.get('episodic', False)),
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
            eos=obj.eos, episodic=bool(meta.get('episodic', False)), segments=int(meta.get('segments', 32)),
            profile_embeddings=(np.asarray(tensors['enc.target_embeddings'], np.float32)
                                if meta.get('profile') else None),
            phase=bool(meta.get('segments')),
        )
        obj.causal_encoder = enc
        obj.encoder = enc
        obj._names = list(meta['feature_names'])
        obj._doc_p90 = float(meta.get('doc_p90', 0.0))
        obj.symbol_bits = int(meta.get('symbol_bits', 5) or 5)
        cm = ConceptModel(max_concepts=obj.max_concepts, seed=obj.seed,
                          covariance=obj.covariance, **obj.concept_options)
        encoder = Encoder()
        encoder.numeric = list(obj._names)
        keys = {name: list(values) for name, values in (meta.get('key_categories') or {}).items()}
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
        cm.observed_targets = {'y': head}
        cm.key_groups = [list(group) for group in (meta.get('key_groups') or [])]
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
            cm.levels.append(dict(
                depth=int(info.get('depth', i + 1)), concepts=concepts, pair_criterion=0.0, score=0.0,
                mass=np.asarray(mass, np.float64), parents=tensors.get(f'lv.{i}.parents'),
                statistics=stats_lv, table=stats_lv,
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
                             resume=None, checkpoint=None, checkpoint_rows=0, **options):
    """Train the unified tabular next-token model on a corpus: text is only a causal table."""
    options = dict(options)
    model = TabularNextTokenModel(
        vocabulary, embed_dim=embed_dim, semantic=semantic, eos=int(options.pop('eos', 0)), **options,
    )
    return model.fit(sequences, max_rows=max_rows, progress=progress,
                     calibration_sequences=calibration_sequences, space_sequences=space_sequences,
                     resume=resume, checkpoint=checkpoint, checkpoint_rows=checkpoint_rows)
