"""ACAN 15.0 unified tabular next-token model: text is only a causal table for ``ConceptModel``.

There is one algorithm only. A document becomes a pure numeric causal table via
:class:`CausalTabularTextEncoder` (dual-role deviance embeddings, local lags,
concept coordinates, selected pair layers, relational moments and traces). The tabular :class:`ConceptModel`
learns its multi-layer concept hierarchy, online morphogenetic splits, hierarchical categorical head,
closed-form within-concept conditional operator, orthogonal perspectives, and discriminative Hybrid Concept-State + Concept-FiLM operator
with the exact same engine used on relational tabular datasets. No n-gram table, no discrete identity hashes, no episodic copy cache, no second model.
"""
import gc
import json
import math
from itertools import islice

import numpy as np
import pandas as pd

from acan.core import discriminative, innovation, perspectives
from acan.core.composition import (
    ConceptBank, PairLayer, cohesive_concept_partition, fit_concept_bank, fit_pairs, informative_scales,
)
from acan.core.concepts import ConceptModel, Encoder
from .tabular_text import (
    CausalTabularTextEncoder,
    build_pmi_semantic_space,
    token_salience_gates,
    profile_events,
    SequenceSample,
)

STAT_KEYS = ('C', 'Cm', 'U', 'Q', 'PV', 'PP', 'PG')
PREVIOUS_FORMAT = 'acan-unified-tabular-concept-model/v4'
COORDINATE_FORMAT = 'acan-unified-tabular-concept-model/v5'
CALIBRATED_FORMAT = 'acan-unified-tabular-concept-model/v6'
CHECKPOINT_FORMAT = 'acan-unified-tabular-concept-model/v7'
PERSPECTIVE_FORMAT = 'acan-unified-tabular-concept-model/v8'
DISCRIMINATIVE_FORMAT = 'acan-unified-tabular-concept-model/v9'
CONCEPT_MEMORY_FORMAT = 'acan-unified-tabular-concept-model/v10'
STATE_CONCEPT_FORMAT = 'acan-unified-tabular-concept-model/v11'


def _draw_token(probabilities, temperature=0.0, seed=0, rng=None, top_p=1.0):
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
    p_cut = float(top_p if top_p is not None else 1.0)
    if 0.0 < p_cut < 1.0 and len(probs) > 1:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        cum = np.cumsum(sorted_p)
        k = int(np.searchsorted(cum, p_cut, side='left')) + 1
        keep = order[:min(max(k, 1), len(probs))]
        kept_p = probs[keep]
        kept_p = kept_p / max(float(kept_p.sum()), 1e-300)
        gen = np.random.default_rng(int(seed)) if rng is None else rng
        return int(keep[int(gen.choice(len(keep), p=kept_p))])
    gen = np.random.default_rng(int(seed)) if rng is None else rng
    return int(gen.choice(len(probs), p=probs))


class _CausalTableCursor:
    """Causal cursor: the codec advances one row with bounded state, the tabular model reads p(w_{t+1} | X_t)."""

    def __init__(self, model, ids=()):
        self.model = model
        self.encoder = model.causal_encoder
        self.state = self.encoder.initial_state() if self.encoder is not None else None
        self.snap = None
        self.representatives = None
        disc_head = model._active_disc_head()
        self.disc_head = disc_head
        has_state = disc_head is not None and int(disc_head.get('state_layers', 0)) > 0
        need_traces = (
            disc_head is not None and int(disc_head.get('k_lags', 0)) > 0
            and (not has_state
                 or int(disc_head.get('skip_lags', 0)) > 0
                 or int(disc_head.get('skip_traces', 0)) > 0
                 or disc_head.get('role_weights') is not None)
        )
        if disc_head is not None and (int(disc_head.get('k_lags', 0)) > 0 or has_state):
            self.disc_E = disc_head['E']
            self.disc_state = (
                discriminative.initial_trace_state(
                    int(disc_head['d']),
                    horizons=tuple(disc_head.get('horizons') or ()),
                    k_lags=int(disc_head['k_lags']),
                    sal_horizons=tuple(disc_head.get('sal_horizons') or ()),
                    sal_tau=float(disc_head.get('sal_tau', 0.50)),
                )
                if need_traces else None
            )
            self.hybrid_state = discriminative.initial_hybrid_state(disc_head, batch=1) if has_state else None
        else:
            self.disc_E = None
            self.disc_state = None
            self.hybrid_state = None
        self.disc_sym = None
        # Prefill with the same bounded blocks used for scoring. Keep the final
        # row via observe so that the first draw and later draws share one path.
        source = iter(ids)
        while chunk := list(islice(source, 8192)):
            prefix = np.asarray(chunk[:-1], np.int64)
            for start, views in self.encoder.blocks(prefix, state=self.state):
                if self.disc_E is not None:
                    stop = start + len(views['local_x'])
                    _, (self.disc_state, self.hybrid_state, self.representatives) = model._disc_block(
                        prefix[start:stop], disc_head, (self.disc_state, self.hybrid_state, self.representatives))
            self.observe(int(chunk[-1]), remember=True)

    def observe(self, token, remember=True):
        tok = int(token)
        self.snap, self.state = self.encoder.step_views(self.state, tok, record=remember)
        if self.disc_state is not None or self.hybrid_state is not None:
            sym = dict(salience=self.encoder.salience)
            if self.disc_state is not None:
                lags, traces, self.disc_state = discriminative.step_symbolic_state(
                    self.disc_state, tok, self.disc_E, self.encoder.salience, eos=self.encoder.eos,
                )
                lags = lags.reshape(1, -1)
                if self.encoder.has_prefix:
                    lags, self.representatives = self.encoder.prefix_columns(lags, self.representatives)
                sym['lags'] = lags
                sym['traces'] = [tr.reshape(1, -1) for tr in traces]
            else:
                k_lags = int(self.disc_head.get('k_lags', 1))
                lags = np.full((1, max(k_lags, 1)), -1, dtype=np.int32)
                lags[0, 0] = tok
                sym['lags'] = lags
            if self.hybrid_state is not None:
                h_row, self.hybrid_state = discriminative.step_state_stack(
                    self.hybrid_state, tok, self.disc_head,
                )
                sym['state_h'] = h_row.reshape(1, -1)
            self.disc_sym = sym

    def distribution(self):
        return self.model.distribution_row(self.encoder.compact_row_from_snap(self.snap), sym_ctx=self.disc_sym)


class TabularNextTokenModel:
    """Unified ACAN 15.0 model: the tabular ``ConceptModel`` applied directly to the causal table of text."""

    EMA_HORIZONS = (8, 64, 512)
    REVIEW_ROWS = 200_000                 # rows between online morphogenetic split / merge reviews
    HEAD_ROWS = 200_000                   # rows between live readings when fitting an external head
    ANSWERS_ROWS = 1_000_000              # rows between live probe answers during long training (first at first live_nll)

    def __init__(self, vocabulary, eos=0, max_concepts=0, seed=0, embeddings=None,
                 decode_temperature=1.0, embed_dim=32, auto_dim=True, covariance=False,
                 chunk_rows=16384, growth_every=200_000, scale_rows=None, decode=None, answers=None,
                 memory_budget=None, **concept_options):
        # Ignore retired legacy keyword options so saved configs deserialize cleanly.
        for retired in ('groups', 'token_vocab', 'ngram_vocab', 'segments', 'window',
                        'factorized', 'semantic', 'multiview', 'episodic', 'identity'):
            concept_options.pop(retired, None)
        self.vocabulary = int(vocabulary)
        self.eos = int(eos)
        self.embeddings = None if embeddings is None else np.asarray(embeddings, np.float64)
        self.decode_temperature = max(float(decode_temperature), 1e-6)
        self.max_concepts = int(max_concepts)
        self.memory_budget = None if memory_budget is None else max(int(memory_budget), 64 << 20)
        self.seed = int(seed)
        self.embed_dim = int(embed_dim)
        self.auto_dim = bool(auto_dim)
        self.covariance = bool(covariance)
        self.scale_rows = None if scale_rows is None else max(0, int(scale_rows))
        self.decode = decode
        self.answers = answers
        self.chunk_rows = max(int(chunk_rows), 128)
        self.growth_every = max(0, int(growth_every))
        self.concept_options = dict(concept_options, growth_every=self.growth_every)
        self.multiview = True
        self.causal_encoder = None
        self.encoder = None
        self.model = None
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
        """Return a fresh lazy iterator over documents without holding a huge corpus in memory."""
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

    def _sample_tokens(self, source, limit=2_000_000):
        """Bound sampling and document statistics, even for an unbounded source."""
        sample = np.empty(limit, np.int64)
        starts = np.zeros(limit, bool)
        total = 0
        for doc in source():
            arr = np.asarray(doc, np.int64).reshape(-1)[:limit - total]
            arr = arr[(arr >= 0) & (arr < self.vocabulary)]
            if len(arr):
                starts[total] = True
                sample[total:total + len(arr)] = arr
                total += len(arr)
            if total == limit:
                break
        if total:
            lengths = np.diff(np.append(np.flatnonzero(starts), total))
            self._doc_p90 = float(np.percentile(lengths, 90))
        return sample[:total], starts[:total]

    def _ensure_causal_encoder(self, sequences, *, codec='profiles', progress=None):
        if self.causal_encoder is not None:
            return self.causal_encoder
        source = sequences if callable(sequences) else lambda: iter(sequences)
        legacy = codec == 'sppmi'
        compose = codec in ('concepts', 'profiles')
        events = None
        if codec == 'profiles':
            lengths = []
            ordered = SequenceSample(self.seed)

            def documents():
                for doc in source():
                    ordered.add(doc)
                    if len(lengths) < 65536:
                        lengths.append(len(doc))
                    yield doc

            events = profile_events(documents(), self.vocabulary, self.eos, self.seed, progress=progress)
            if lengths:
                self._doc_p90 = float(np.percentile(lengths, 90))
            sample, starts = events[0][:, 0], None
            mass = events[1]
        else:
            sample, starts = self._sample_tokens(source)
            mass = np.bincount(sample, minlength=self.vocabulary)
        L = self._target_width()
        d_ctx = min(L, max(8, min(56, (L * 7) // 16 if L >= 32 else L)))
        if self.embeddings is not None:
            counts = mass.astype(np.float64)
            pi = (counts + 0.5) / max(float(counts.sum()) + 0.5 * self.vocabulary, 1.0)
            raw = np.asarray(self.embeddings[:, :L], dtype=np.float64)
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            unit = np.where(norms > 1e-8, raw / np.maximum(norms, 1e-8), 0.0)
            e_y = (unit - (pi[:, None] * unit).sum(0, keepdims=True)).astype(np.float32)
            sal = token_salience_gates(pi, eos=self.eos)
            e_x = e_far = None
        else:
            space = build_pmi_semantic_space(
                sample, self.vocabulary, embed_dim=L, context_dim=d_ctx, eos=self.eos, seed=self.seed,
                legacy=legacy, starts=starts if compose else None, events=events,
            )
            e_y = space['target_embeddings']
            e_x = space['context_embeddings']
            e_far = space['far_embeddings']
            sal = space['salience']
        coordinates = None
        concept_bank = None
        if compose and len(sample):
            if e_x is None:
                # An externally supplied basis also uses the same profile map.
                e_x = e_far = CausalTabularTextEncoder(self.vocabulary, e_y).context_embeddings
            ex_n = np.linalg.norm(e_x, axis=1, keepdims=True)
            ex_u = np.where(ex_n > 1e-8, e_x / np.maximum(ex_n, 1e-8), 0.0)
            ey_sub = e_y[:, :e_x.shape[1]]
            ey_n = np.linalg.norm(ey_sub, axis=1, keepdims=True)
            ey_u = np.where(ey_n > 1e-8, ey_sub / np.maximum(ey_n, 1e-8), 0.0)
            profiles = np.hstack((ex_u, 0.5 * ey_u)).astype(np.float64)
            observed_types = np.flatnonzero(mass > 0)
            valid_bank = None
            if self.decode is not None:
                valid_bank = np.zeros(self.vocabulary, dtype=bool)
                word_start = np.zeros(self.vocabulary, dtype=bool)
                for vid in observed_types:
                    iv = int(vid)
                    if iv == self.eos:
                        continue
                    try:
                        txt = str(self.decode([iv]))
                    except Exception:
                        txt = ''
                    stripped = txt.strip()
                    if not stripped or '\ufffd' in txt or not stripped.isprintable():
                        continue
                    if any(ord(ch) < 32 for ch in txt if ch not in '\t\n\r'):
                        continue
                    valid_bank[iv] = True
                    # On BPE vocabularies, word-initial tokens carry a leading space; exclude
                    # mid-word suffixes (e.g. "-icidio", "-mità") from polluting CP concept slots.
                    if (txt[0].isspace() or txt[0] in ('\u0120', '\u2581')) and len(stripped) >= 3:
                        if sum(1 for ch in stripped if ch.isalpha()) >= 2:
                            word_start[iv] = True
                if self.vocabulary > 512 and int(word_start.sum()) >= 256:
                    valid_bank = word_start
                clean_types = np.flatnonzero((mass > 0) & valid_bank)
                if len(clean_types) >= 32:
                    observed_types = clean_types
            if len(observed_types) <= 1024:
                ids = observed_types
            else:
                w_sub = np.sqrt(mass[observed_types].astype(np.float64))
                w_sub /= max(float(w_sub.sum()), 1e-12)
                ids = np.random.default_rng(self.seed).choice(observed_types, 1024, replace=False, p=w_sub)
            training = profiles[ids]
            prof_enc = Encoder().fit_chunks([training])
            rms_std = float(np.sqrt(np.mean(prof_enc.std ** 2)))
            if rms_std > 1e-12:
                prof_enc.std[:] = rms_std
            layer = ConceptModel(max_concepts=64, covariance=False, seed=self.seed, restarts=1)
            layer.fit(training, encoder=prof_enc)
            coordinates = np.hstack(layer.concept_coordinates(profiles, e_far, mass))
            part = cohesive_concept_partition(layer, profiles, mass)
            if int(part.max()) >= 0:
                concept_bank = fit_concept_bank(
                    part, e_far, e_y, mass, sal, eos=self.eos, valid_mask=valid_bank,
                )
        layers, selected = (), ()
        seq = starts_seq = None
        if events is not None and coordinates is not None:
            seq, starts_seq = ordered.finish(self.eos)
            if self.vocabulary <= 512:
                layers = fit_pairs(coordinates[seq], starts_seq, self.seed)
                selected = informative_scales(coordinates[seq], layers, seq, starts_seq,
                                              self.SYMBOLIC_LAGS, self.vocabulary)
        self.causal_encoder = CausalTabularTextEncoder(
            self.vocabulary,
            target_embeddings=e_y,
            context_embeddings=e_x,
            far_embeddings=e_far,
            salience=sal, coordinates=coordinates, layers=layers, selected=selected,
            concept_bank=concept_bank,
            ema_horizons=self.EMA_HORIZONS,
            max_local_order=3,
            eos=self.eos,
        )
        if seq is not None and coordinates is not None:
            self.causal_encoder.fit_relevance(seq, starts_seq, self.SYMBOLIC_LAGS, self.seed)
        self.encoder = self.causal_encoder
        self._names = list(self.causal_encoder.feature_names)
        return self.causal_encoder

    # ---- text -> pure numeric causal table -----------------------------------------
    def _numeric_rows(self, ids, positions=None):
        ids = np.asarray(ids, np.int64).reshape(-1)
        if not len(ids) or self.causal_encoder is None:
            return np.zeros((0, len(self._names)), dtype=np.float32)
        return self.causal_encoder.features_document(ids[:-1] if positions is None else ids, positions)

    def _table(self, ids, positions=None):
        numeric = self._numeric_rows(ids, positions=positions)
        return pd.DataFrame(numeric, columns=self._names[:numeric.shape[1]])

    SYMBOLIC_LAGS = 5

    def _active_disc_head(self):
        if self.model is None:
            return None
        head = (getattr(self.model, 'observed_targets', None) or {}).get('y')
        if head is None:
            head = getattr(self.model, '_live_head', None)
        if not isinstance(head, dict):
            return None
        dh = head.get('discriminative')
        return dh if (dh is not None and float(dh.get('s_disc', 0.)) > 0.) else None

    @property
    def _symbolic_width(self):
        return self.SYMBOLIC_LAGS + int(getattr(self.causal_encoder, 'has_prefix', False))

    def _symbolic_columns(self, ids, first, stop, previous, width):
        """Construct only this tile. The delayed column reads no future position."""
        pos = np.arange(first, stop)
        starts = (pos == 0) | (ids[np.maximum(pos - 1, 0)] == self.eos)
        indices = pos[:, None] - np.arange(width)
        lags = ids[np.maximum(indices, 0)].astype(np.int32)
        lags[indices < 0] = -1
        tail = lags[:, 1:]
        tail[np.logical_or.accumulate(tail == self.eos, axis=1)] = -1
        if width > self.SYMBOLIC_LAGS and width == self._symbolic_width:
            lags, previous = self.causal_encoder.prefix_columns(lags, previous)
        return lags, starts, previous

    @staticmethod
    def _prefix_tiles(length, positions):
        """Scan through the last requested row, keeping duplicates and caller order."""
        if positions is None:
            for a in range(0, length, 8192):
                b = min(a + 8192, length)
                yield a, b, slice(a, b), slice(None)
            return
        pos = np.asarray(positions, np.int64)
        if not len(pos):
            return
        if pos.ndim != 1 or pos.min() < 0 or pos.max() >= length:
            raise IndexError('Posizioni non valide per il documento.')
        order = np.argsort(pos, kind='stable')
        ordered = pos[order]
        end = int(ordered[-1]) + 1
        for a in range(0, end, 8192):
            b = min(a + 8192, end)
            lo, hi = np.searchsorted(ordered, [a, b])
            yield a, b, order[lo:hi], ordered[lo:hi] - a

    def _doc_symbolic_lags(self, ids, positions=None, k_lags=None):
        ids = np.asarray(ids, np.int64).reshape(-1)
        width = self._symbolic_width if k_lags is None else int(k_lags)
        size = len(ids) if positions is None else len(positions)
        out = np.empty((size, width), np.int32)
        starts = np.empty(size, bool)
        previous = None
        for a, b, dst, src in self._prefix_tiles(len(ids), positions):
            lags, ds, previous = self._symbolic_columns(ids, a, b, previous, width)
            out[dst], starts[dst] = lags[src], ds[src]
        return out, starts

    def _disc_block(self, ids, head, state):
        if len(state) == 2:
            traces_state, previous = state
            hybrid_state = None
        else:
            traces_state, hybrid_state, previous = state
        k = int(head['k_lags'])
        has_state = int(head.get('state_layers', 0)) > 0
        need_traces = (
            (not has_state)
            or int(head.get('skip_lags', 0)) > 0
            or int(head.get('skip_traces', 0)) > 0
            or (head.get('role_weights') is not None)
        )
        out = {}
        if need_traces:
            lags, traces, traces_state = discriminative.extract_symbolic_block(
                ids, head['E'], self.causal_encoder.salience, horizons=tuple(head.get('horizons') or ()),
                k_lags=k, eos=self.eos, state=traces_state,
                sal_horizons=tuple(head.get('sal_horizons') or ()),
                sal_tau=float(head.get('sal_tau', 0.50)),
            )
            if self.causal_encoder.has_prefix:
                lags, previous = self.causal_encoder.prefix_columns(lags, previous)
            out['lags'] = lags
            out['traces'] = traces
        else:
            lags = np.full((len(ids), max(k, 1)), -1, dtype=np.int32)
            lags[:, 0] = np.asarray(ids, dtype=np.int32)
            out['lags'] = lags
        if has_state:
            state_h, hybrid_state = discriminative.extract_state_block(ids, head, state=hybrid_state)
            out['state_h'] = state_h
        return out, (traces_state, hybrid_state, previous)

    def _doc_sym_ctx(self, ids, positions=None):
        head = self._active_disc_head()
        if head is None or (not head['k_lags'] and not int(head.get('state_layers', 0))) or not len(ids):
            return None
        size = len(ids) if positions is None else len(positions)
        state = (None, None, None)
        has_state = int(head.get('state_layers', 0)) > 0
        need_traces = (
            (not has_state)
            or int(head.get('skip_lags', 0)) > 0
            or int(head.get('skip_traces', 0)) > 0
            or (head.get('role_weights') is not None)
        )
        n_traces = (len(head.get('horizons') or ()) + len(head.get('sal_horizons') or ())) if need_traces else 0
        out = dict(lags=np.empty((size, max(int(head['k_lags']), 1)), np.int32))
        if need_traces:
            out['traces'] = [np.empty((size, head['d']), np.float32) for _ in range(n_traces)]
        if has_state:
            out['state_h'] = np.empty((size, head['d']), np.float32)
        for a, b, dst, src in self._prefix_tiles(len(ids), positions):
            block, state = self._disc_block(ids[a:b], head, state)
            out['lags'][dst] = block['lags'][src]
            if need_traces:
                for tr, val in zip(out['traces'], block['traces']):
                    tr[dst] = val[src]
            if has_state:
                out['state_h'][dst] = block['state_h'][src]
        return out

    def _numeric_batches(self, documents, with_targets=False, skip=0, with_symbolic=False):
        """Zero-overhead numeric array streaming for pure-numeric causal tables."""
        mats, targets, lags_parts, starts_parts, pending, seen = [], [], [], [], 0, 0
        for ids in documents:
            rows = max(len(ids) - 1, 0)
            if seen + rows <= skip:
                seen += rows
                continue
            offset = max(int(skip) - seen, 0)
            seen += rows
            ids = np.asarray(ids, np.int64)
            previous = None
            for start, views in self.causal_encoder.blocks(ids[:-1], min(8192, self.chunk_rows)):
                stop = start + len(views['local_x'])
                if with_symbolic:
                    doc_lags, doc_starts, previous = self._symbolic_columns(
                        ids, start, stop, previous, self._symbolic_width)
                if stop <= offset:
                    continue
                first = max(offset, start)
                positions = None if first == start else np.arange(first - start, stop - start)
                mat = self.causal_encoder.compact_features_from_views(views, positions)
                mats.append(mat)
                targets.append(ids[first + 1:stop + 1])
                if with_symbolic:
                    lags_parts.append(doc_lags[first - start:])
                    starts_parts.append(doc_starts[first - start:])
                pending += len(mat)
                if pending >= self.chunk_rows:
                    block = np.vstack(mats)
                    if with_targets and with_symbolic:
                        sym = dict(lags=np.vstack(lags_parts), doc_starts=np.concatenate(starts_parts),
                                   salience=self.causal_encoder.salience, eos=self.eos)
                        yield (block, np.concatenate(targets), sym)
                    elif with_targets:
                        yield (block, np.concatenate(targets))
                    else:
                        yield block
                    mats, targets, lags_parts, starts_parts, pending = [], [], [], [], 0
        if mats:
            block = np.vstack(mats)
            if with_targets and with_symbolic:
                sym = dict(lags=np.vstack(lags_parts), doc_starts=np.concatenate(starts_parts),
                           salience=self.causal_encoder.salience, eos=self.eos)
                yield (block, np.concatenate(targets), sym)
            elif with_targets:
                yield (block, np.concatenate(targets))
            else:
                yield block

    def _collect_calibration(self, validation, limit=4096, distributed=True, with_symbolic=False):
        """Collect up to ``limit`` held-out causal rows for structure review and head calibration."""
        if distributed:
            n = sum(max(0, len(doc) - 1) for doc in validation)
            if n > limit:
                pos = np.linspace(0, n - 1, limit, dtype=np.int64)
                rows, targets, lags_l, src_docs, offset = [], [], [], [], 0
                for doc in validation:
                    end = offset + len(doc) - 1
                    lo, hi = np.searchsorted(pos, [offset, end])
                    if hi > lo:
                        indices = pos[lo:hi] - offset
                        rows.append(self._numeric_rows(doc, indices))
                        targets.append(np.asarray(doc)[indices + 1])
                        if with_symbolic:
                            arr_d = np.asarray(doc, dtype=np.int64)[:-1]
                            dl, _ = self._doc_symbolic_lags(arr_d, indices)
                            lags_l.append(dl)
                            src_docs.append((arr_d, indices))
                    offset = end
                bx, by = np.vstack(rows), np.concatenate(targets)
                if with_symbolic:
                    sym = dict(lags=np.vstack(lags_l), source_docs=src_docs,
                               salience=self.causal_encoder.salience, eos=self.eos)
                    return bx, by, sym
                return bx, by
        parts_x, parts_y, lags_l, starts_l, total = [], [], [], [], 0
        for item in self._numeric_batches(validation, with_targets=True, with_symbolic=with_symbolic):
            if with_symbolic:
                bx, by, bs = item
            else:
                bx, by = item
                bs = None
            room = int(limit) - total
            if room <= 0:
                break
            if len(by) > room:
                bx, by = bx[:room], by[:room]
                if bs is not None:
                    bs = dict(lags=bs['lags'][:room], doc_starts=bs['doc_starts'][:room], salience=bs['salience'])
            parts_x.append(bx)
            parts_y.append(by)
            if bs is not None:
                lags_l.append(bs['lags'])
                starts_l.append(bs['doc_starts'])
            total += len(by)
        if not parts_x:
            first = next(self._numeric_batches(validation, with_targets=True, with_symbolic=with_symbolic))
            return first
        bx, by = np.vstack(parts_x), np.concatenate(parts_y)
        if with_symbolic:
            sym = dict(lags=np.vstack(lags_l), doc_starts=np.concatenate(starts_l),
                       salience=self.causal_encoder.salience, eos=self.eos)
            return bx, by, sym
        return bx, by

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
        """Learn from a corpus through ``ConceptModel`` after a bounded-memory pass for the text profiles."""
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
        # A partial fit stores sums in a particular basis. Never change that
        # basis under a running job, including after a second pause.
        codec = resume.get('codec', 'sppmi') if resume else 'profiles'
        if codec not in ('profiles', 'concepts', 'deviance', 'sppmi'):
            raise ValueError('Codifica dello stato di addestramento non supportata.')
        # A completed profile pass is part of the coordinate system of
        # every accumulated moment. Reuse it across any number of resumes.
        frozen = resume.get('text_encoder') if resume and codec == 'profiles' else None
        if frozen is not None:
            if frozen.vocabulary != self.vocabulary or frozen.eos != self.eos:
                raise ValueError('Dizionario incompatibile con lo stato di ripresa.')
            self.causal_encoder = self.encoder = frozen
            self._names = list(frozen.feature_names)
            self._doc_p90 = float(resume.get('doc_p90', 0.))

        def profile_progress(count):
            if progress is not None:
                progress(dict(phase='profiles', rows=count, total=0, label='profili dei simboli'))

        enc = self._ensure_causal_encoder(space_sequences if space_sequences is not None else source,
                                          codec=codec, progress=profile_progress)
        if progress is not None:
            enc_horizons = self._horizon_names(enc)
            b_slots = int(enc.concept_bank.n_slots) if enc.concept_bank is not None else 0
            progress(dict(
                phase='scale', rows=0, total=0, columns=len(self._names), dim=int(enc.target_dim),
                horizons=enc_horizons,
                bank_slots=b_slots,
                bank_width=int(enc.bank_width),
                relation_width=int(enc.relation_width),
                bank_examples=self._bank_examples(self.decode) if b_slots else [],
            ))
        model = learned if learned is not None else ConceptModel(
            max_concepts=self.max_concepts, seed=self.seed, covariance=self.covariance,
            memory_budget=self.memory_budget, **self.concept_options,
        )
        model.report = progress
        if resume and resume.get('encoder') is not None:
            model.encoder = resume['encoder']
        held_x, held_y, held_sym = self._collect_calibration(
            validation, limit=4096, distributed=codec == 'profiles', with_symbolic=True,
        )
        held = (held_x, held_y)
        answered = {'rows': -10**12}

        def head_progress(event):
            reading = event.get('reading')
            if reading is not None:
                model.observed_targets['y'] = reading
            if self.decode is not None:
                try:
                    event['graph'] = self.graph(top=64, decode=self.decode)
                except Exception:
                    pass
            if self.answers is not None and event.get('rows', 0) - answered['rows'] >= self.ANSWERS_ROWS:
                answered['rows'] = event.get('rows', 0)
                try:
                    self.answers(self, int(event.get('rows', 0)), event.get('live_nll'))
                except Exception:
                    pass
            if progress is not None:
                progress(event)

        self.model = model
        graph_shown = {'levels': None, 'rows': -10**12}

        def _live_footprint():
            enc_b = (int(enc.target_embeddings.nbytes) + int(enc.context_embeddings.nbytes)
                     + int(enc.far_embeddings.nbytes) + int(enc.salience.nbytes) + enc.coordinates.nbytes)
            enc_p = (int(enc.target_embeddings.size) + int(enc.context_embeddings.size)
                     + int(enc.far_embeddings.size) + enc.coordinates.size)
            for arr in enc.composition_arrays().values():
                enc_b += arr.nbytes
                enc_p += arr.size
            lv_b, lv_p = 0, 0
            for lv in (getattr(model, 'levels', None) or ()):
                st = lv.get('statistics') or {}
                if 'U' in st:
                    lv_p += int(st['U'].size) * 2
                    lv_b += int(st['U'].nbytes) * 2
            out_m = getattr(model, 'outcome', None) or {}
            for c_lv in (out_m.get('counts') or ()):
                if ConceptModel._is_sparse_counts(c_lv):
                    nnz = int(c_lv.nnz)
                    lv_p += nnz
                    lv_b += nnz * 8 + int(c_lv.indptr.nbytes)
                else:
                    lv_p += int(np.asarray(c_lv).size)
                    lv_b += int(np.asarray(c_lv).nbytes)
            for array in (out_m.get('innovation') or {}).values():
                lv_b += array.nbytes
                lv_p += array.size
            for p_st in (out_m.get('perspectives') or ()):
                for c_lv in (p_st.get('counts') or ()):
                    if ConceptModel._is_sparse_counts(c_lv):
                        nnz = int(c_lv.nnz)
                        lv_p += nnz
                        lv_b += nnz * 8 + int(c_lv.indptr.nbytes)
                    else:
                        lv_p += int(np.asarray(c_lv).size)
                        lv_b += int(np.asarray(c_lv).nbytes)
            for p_sp in (getattr(model, 'perspectives', None) or ()):
                for key in ('W', 'centroids'):
                    arr = p_sp.get(key)
                    if arr is not None:
                        lv_b += int(arr.nbytes)
                        lv_p += int(arr.size)
            cond_m = out_m.get('cond')
            if cond_m is not None:
                c_p = int(cond_m['k']) * int(cond_m['d']) * int(cond_m['L'])
                lv_p += c_p
                lv_b += c_p * 4
            disc_m = out_m.get('disc')
            if disc_m is not None:
                for attr in ('E', 'b', 'ln_f', 'W_lin', 'W1', 'b1', 'Wv', 'bv', 'W2', 'gamma', 'G', 'B_concept'):
                    arr = getattr(disc_m, attr, None)
                    if arr is not None:
                        lv_b += int(arr.nbytes)
                        lv_p += int(arr.size)
                for blk in (getattr(disc_m, 'state_blocks', None) or ()):
                    for pname in blk.params:
                        arr = getattr(blk, pname, None)
                        if arr is not None:
                            lv_b += int(arr.nbytes)
                            lv_p += int(arr.size)
            return enc_b + lv_b, enc_p + lv_p

        def learn_progress(event):
            if progress is None:
                return
            lv_key = tuple(event.get('levels') or ())
            ev_rows = int(event.get('rows', 0) or 0)
            if lv_key:
                try:
                    m_bytes, m_params = _live_footprint()
                    event['model_bytes'] = m_bytes
                    event['parameters'] = m_params
                except Exception:
                    pass
                out_m = getattr(model, 'outcome', None) or {}
                disc_m = out_m.get('disc')
                if disc_m is not None:
                    event['use_swiglu'] = bool(getattr(disc_m, 'Wv', None) is not None)
                    event['sal_horizons'] = [int(h) for h in (getattr(disc_m, 'sal_horizons', ()) or ())]
                    event['state_layers'] = int(getattr(disc_m, 'state_layers', 0) or 0)
                    event['state_heads'] = int(getattr(disc_m, 'state_heads', 0) or 0)
                    event['win_size'] = int(getattr(disc_m, 'win_size', 0) or 0)
            if (lv_key and self.decode is not None
                    and (lv_key != graph_shown['levels'] or ev_rows - graph_shown['rows'] >= 500_000)):
                graph_shown['levels'] = lv_key
                graph_shown['rows'] = ev_rows
                try:
                    event['graph'] = self.graph(top=64, decode=self.decode)
                except Exception:
                    pass
            need_answers = (event.get('live_nll') is not None and self.answers is not None
                            and ev_rows - answered['rows'] >= self.ANSWERS_ROWS)
            progress(event)
            if need_answers:
                answered['rows'] = ev_rows
                status_ev = {k: v for k, v in event.items() if k not in ('live_nll', 'graph')}
                status_ev['label'] = 'risposte di prova'
                progress(status_ev)
                try:
                    self.answers(self, ev_rows, event.get('live_nll'))
                except Exception:
                    pass

        def save_phase(phase, snapshot):
            state = dict(snapshot, codec=codec)
            if codec == 'profiles':
                state.update(text_encoder=enc, doc_p90=self._doc_p90)
            checkpoint(phase, state)

        model.report = learn_progress
        try:
            model.fit_chunks(
                lambda skip=0: self._numeric_batches(source(), with_targets=True, skip=skip, with_symbolic=True),
                labels=(),
                progress=learn_progress,
                resume=resume, checkpoint=save_phase if checkpoint else None, checkpoint_rows=checkpoint_rows,
                calibration=held[0], review_rows=self.REVIEW_ROWS, outcome=self.vocabulary,
                calibration_outcome=held[1], embeddings=enc.target_embeddings,
                scale_rows=self.scale_rows,
                live_head_rows=(self.ANSWERS_ROWS if self.answers is not None else 0),
                calibration_symbolic=held_sym, salience=enc.salience, numeric_tail=enc.memory_tail_width,
            )
            if len(model.encoder.numeric) == len(self._names):
                model.encoder.numeric = list(self._names)
            categories = [f't{v}' for v in range(self.vocabulary)]
            self.model = model
            if 'y' not in getattr(model, 'observed_targets', {}):
                counted = getattr(model, 'outcome', None)
                ready = (counted and counted.get('counts') and counted.get('categories') == self.vocabulary
                         and float(sum(float(c.sum()) for c in counted['counts'])) > 0)
                if ready:
                    model.finish_outcome('y', categories, [(held[0], held[1], held_sym)],
                                         embeddings=self.causal_encoder.target_embeddings)
                else:
                    model.fit_observed_target('y', categories, self._numeric_batches(source(), with_targets=True),
                                              [held], hierarchical=True,
                                              embeddings=self.causal_encoder.target_embeddings,
                                              progress=head_progress, every_rows=self.HEAD_ROWS,
                                              total=int(getattr(model, 'rows', 0) or 0))
            else:
                model.select_target_kappa('y', [held])
            if self.vocabulary > 256:
                model.outcome = None
                gc.collect()
        finally:
            model.report = None
        self.model = model
        if progress is not None:
            rows = int(getattr(model, 'rows', 0))
            progress(dict(phase='done', rows=rows, total=rows, concepts=self.concepts()))
        self._clear_reports()
        return self

    def to_continuation_state(self):
        """Convert a completed checkpoint into an exact additive ``resume`` state for a new corpus in a queue.

        Preserves the frozen text coordinate system, all discovered graph levels and sufficient
        statistics, exact sparse CSR category counts, orthogonal perspective counts, conditional
        operator shrinkage prior, and all trained Concept-FiLM discriminative parameters, while
        starting the next corpus stream from row 0 so progress and pause/resume stay exact.
        """
        enc = self.causal_encoder
        cm = self.model
        if enc is None or cm is None or 'y' not in getattr(cm, 'observed_targets', {}):
            raise ValueError('Checkpoint incompleto: impossibile proseguire l’addestramento su un nuovo testo.')
        head = cm.observed_targets['y']
        levels = list(getattr(cm, 'levels', None) or ())
        if not levels:
            raise ValueError('Il checkpoint non contiene livelli del grafo su cui proseguire.')
        d_full = int(len(cm.encoder.numeric))
        d_ctx = int(enc.context_dim)
        prev_rows = int(getattr(cm, 'rows', 0) or 0) + int(getattr(cm, '_prior_rows', 0) or 0)

        # Ensure working leaf table has full-width additive arrays matching _hard_statistics().
        k_leaf = int(len(cm.statistics['C']))
        last_lv = levels[-1]
        last_lv['statistics'] = cm.statistics
        old_tbl = last_lv.get('table') or {}
        c_vec = np.asarray(old_tbl.get('C', cm.statistics['C']), dtype=np.float64).copy()
        u_mat = np.zeros((k_leaf, d_full), dtype=np.float64)
        if 'U' in old_tbl and old_tbl['U'].shape[0] == k_leaf:
            w_u = min(int(old_tbl['U'].shape[1]), d_full)
            u_mat[:, :w_u] = np.asarray(old_tbl['U'][:, :w_u], dtype=np.float64)
        cm_mat = np.broadcast_to(c_vec[:, None], (k_leaf, d_full)).copy()
        last_lv['table'] = dict(
            C=c_vec,
            Cm=cm_mat,
            U=u_mat,
            Q=np.zeros((k_leaf, d_full), dtype=np.float64),
            N=np.zeros((k_leaf, 0), dtype=np.float64),
            PV=cm_mat.copy(),
            PP=np.outer(c_vec, cm.root_p),
            PG=np.outer(c_vec, cm.root_g),
        )

        # Restore exact per-level CSR/dense counts from shallow + leaf counts.
        shallow = list(head.get('shallow') or ())
        leaf_counts = head.get('counts')
        if leaf_counts is None:
            raise ValueError('Il checkpoint non contiene i conteggi additivi necessari per proseguire.')
        if len(shallow) == len(levels) - 1:
            counts_list = [part['counts'].copy() for part in shallow] + [leaf_counts.copy()]
        elif len(levels) == 1:
            counts_list = [leaf_counts.copy()]
        else:
            counts_list = [cm._empty_counts(len(lv['mass']), self.vocabulary) for lv in levels[:-1]] + [leaf_counts.copy()]

        # Re-initialize additive conditional moments (inheriting prior_W when shapes align).
        cond_state = None
        cond_head = head.get('conditional')
        cond_lv = int(cond_head['level']) if (cond_head is not None and 0 <= int(cond_head['level']) < len(levels)) else (len(levels) - 1)
        cond_k = int(len(levels[cond_lv]['mass']))
        if cm._cond_max_concepts(int(cm.projection['B_cond'].shape[1]) if (getattr(cm, 'projection', None) and cm.projection.get('B_cond') is not None) else d_full,
                                 int(enc.target_embeddings.shape[1])) >= cond_k:
            cond_state = cm._init_cond_stats(enc.target_embeddings, label=None, level=cond_lv, k=cond_k)
            if (cond_state is not None and cond_head is not None and cond_head.get('W') is not None
                    and tuple(cond_head['W'].shape) == (cond_k, int(cond_state['d']), int(cond_state['L']))):
                cond_state['prior_W'] = np.asarray(cond_head['W'], dtype=np.float32).copy()
                cond_state['prior_map'] = np.arange(cond_k, dtype=np.int64)

        # Re-initialize innovation moments for the new corpus stream.
        innov_state = (innovation.allocate(cm.projection.get('B_cond'), self.vocabulary, cm._memory_budget_bytes())
                       if (getattr(cm, 'projection', None) is not None and cm.projection.get('B_cond') is not None)
                       else None)

        # Restore exact additive CSR perspective counts.
        persp_states = None
        p_specs = getattr(cm, 'perspectives', None) or []
        p_head = head.get('perspectives')
        if p_specs and p_head and p_head.get('items') and len(p_head['items']) == len(p_specs):
            persp_states = [dict(counts=[c.copy() for c in it['counts']]) for it in p_head['items']]

        # Restore trained Concept-FiLM discriminative operator with exact weights & smooth LR continuation.
        disc_obj = None
        disc_lv = -1
        dh = head.get('discriminative')
        prior_counts = cm._count_col_sums(counts_list[0]).astype(np.float64)
        prior_prob = (prior_counts + 0.5) / (prior_counts.sum() + 0.5 * self.vocabulary)
        if dh is not None:
            disc_lv = int(dh.get('concept_level', -1))
            k_c = int(dh.get('k_concepts', 0)) if (0 <= disc_lv < len(levels) and len(levels[disc_lv]['mass']) == int(dh.get('k_concepts', 0))) else 0
            if k_c == 0:
                disc_lv = -1
            has_swiglu = (dh.get('Wv') is not None and dh.get('bv') is not None)
            n_state = int(dh.get('state_layers', 0) or 0)
            disc_obj = discriminative.ConceptExponentialFamily(
                int(dh['vocab']),
                int(dh['d']),
                k_lags=int(dh['k_lags']),
                horizons=tuple(int(h) for h in (dh.get('horizons') or ())),
                sal_horizons=tuple(int(h) for h in (dh.get('sal_horizons') or ())),
                sal_tau=float(dh.get('sal_tau', 0.50)),
                use_swiglu=has_swiglu,
                state_layers=n_state,
                win_size=int(dh.get('win_size', discriminative.DEFAULT_STATE_WIN_SIZE)),
                state_heads=int(dh.get('state_heads', 4) or 4),
                conv_k=int(dh.get('conv_k', discriminative.DEFAULT_STATE_CONV_K)),
                skip_lags=int(dh.get('skip_lags', 0)) if n_state > 0 else None,
                skip_traces=int(dh.get('skip_traces', 0)) if n_state > 0 else None,
                d_num=int(dh.get('d_num', 0)),
                k_concepts=k_c,
                concept_level=disc_lv,
                h_dim=int(dh['H']),
                init_E=dh['E'],
                init_b=dh['b'],
                prior=prior_prob,
                salience=enc.salience,
                lr=4e-3,
                k_neg=512 if (n_state > 0 and self.vocabulary > 512) else 384,
                seed=self.seed,
                eos=int(dh.get('eos', self.eos)),
            )
            disc_obj.E[...] = np.asarray(dh['E'], dtype=np.float32)
            disc_obj.b[...] = np.asarray(dh['b'], dtype=np.float32)
            if 'num_scale' in dh:
                disc_obj.num_scale = np.float32(dh['num_scale'])
            if 'emb_scale' in dh:
                disc_obj.emb_scale = np.float32(dh['emb_scale'])
            if n_state > 0:
                if dh.get('ln_f') is not None:
                    disc_obj.ln_f[...] = np.asarray(dh['ln_f'], dtype=np.float32)
                if dh.get('state_blocks'):
                    disc_obj.state_blocks = [
                        discriminative.HybridConceptStateBlock.from_weights(w, lr=4e-3, seed=self.seed + 101 * (li + 1))
                        for li, w in enumerate(dh['state_blocks'])
                    ]
            disc_obj.W_lin[...] = np.asarray(dh['W_lin'], dtype=np.float32)
            disc_obj.W1[...] = np.asarray(dh['W1'], dtype=np.float32)
            disc_obj.b1[...] = np.asarray(dh['b1'], dtype=np.float32)
            if has_swiglu:
                disc_obj.Wv[...] = np.asarray(dh['Wv'], dtype=np.float32)
                disc_obj.bv[...] = np.asarray(dh['bv'], dtype=np.float32)
            disc_obj.W2[...] = np.asarray(dh['W2'], dtype=np.float32)
            disc_obj.gamma[...] = np.asarray(dh['gamma'], dtype=np.float32)
            if k_c > 0 and dh.get('G') is not None and dh.get('B_concept') is not None:
                disc_obj.G[...] = np.asarray(dh['G'], dtype=np.float32)
                disc_obj.B_concept[...] = np.asarray(dh['B_concept'], dtype=np.float32)
            disc_obj.rows_seen = int(prev_rows)
            disc_obj.freq = prior_counts.copy()
            disc_obj.refresh_proposal()
        else:
            pool = range(len(levels) - 1) if len(levels) > 1 else range(len(levels))
            cands = [(li, int(len(levels[li]['mass']))) for li in pool if 2 <= len(levels[li]['mass']) <= 64]
            if not cands and len(levels) > 1 and 2 <= len(levels[-1]['mass']) <= 64:
                cands = [(len(levels) - 1, int(len(levels[-1]['mass'])))]
            k_c = 0
            if cands:
                disc_lv, k_c = max(cands, key=lambda pair: (pair[1], pair[0]))
            init_b = np.log(np.maximum(prior_prob, 1e-12)).astype(np.float32)
            sal_tau = discriminative.salience_threshold(enc.salience, prior=prior_prob)
            d_emb_c = int(enc.target_embeddings.shape[1])
            disc_obj = discriminative.ConceptExponentialFamily(
                int(self.vocabulary),
                d_emb_c,
                k_lags=self._symbolic_width,
                horizons=discriminative.DEFAULT_TRACE_HORIZONS,
                sal_horizons=discriminative.DEFAULT_SALIENT_HORIZONS,
                sal_tau=sal_tau,
                use_swiglu=True,
                state_layers=discriminative.DEFAULT_STATE_LAYERS if d_emb_c >= 8 else 0,
                win_size=discriminative.DEFAULT_STATE_WIN_SIZE,
                d_num=enc.memory_tail_width,
                k_concepts=k_c,
                concept_level=disc_lv,
                init_E=enc.target_embeddings,
                init_b=init_b,
                prior=prior_prob,
                salience=enc.salience,
                lr=4e-3,
                k_neg=512 if self.vocabulary > 512 else 384,
                seed=self.seed,
                eos=self.eos,
            )
            disc_obj.freq = prior_counts.copy()
            disc_obj.refresh_proposal()

        cm.outcome = dict(
            categories=int(self.vocabulary),
            counts=counts_list,
            total=[],
            identity=None,
            cond=cond_state,
            innovation=innov_state,
            perspectives=persp_states,
            disc=disc_obj,
            disc_level=int(disc_lv),
        )
        cm.observed_targets = {}
        cm.candidates = []
        cm._split_buf = None
        cm._growth_stalled = 0
        cm._growth_next_row = 0
        cm._prior_rows = int(prev_rows)
        cm.rows = 0
        cm.rows_learned = max(int(getattr(cm, 'refine_rows', 20_000) or 20_000), int(prev_rows), 2)
        state = cm._state()
        state.update(
            rows=0,
            codec='profiles',
            text_encoder=enc,
            doc_p90=float(self._doc_p90),
        )
        return state

    # ---- reading & generation ------------------------------------------------------
    def distribution_row(self, row, token=None, sym_ctx=None):
        arr = np.asarray(row, np.float32).reshape(1, -1)
        probability, _ = self.model.predict_proba(arr, 'y', sym_ctx=sym_ctx)
        return np.asarray(probability[0], np.float64)

    def distribution(self, ids):
        ids = np.asarray(ids, np.int64).reshape(-1)
        if self.model is None or len(ids) < 1:
            return np.full(self.vocabulary, 1.0 / max(self.vocabulary, 1))
        pos_arr = np.array([len(ids) - 1], np.int64)
        arr = self._numeric_rows(ids, positions=pos_arr)
        sym = self._doc_sym_ctx(ids, positions=pos_arr)
        probability, _ = self.model.predict_proba(arr, 'y', sym_ctx=sym)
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
        if not len(pos):
            return out
        order = np.argsort(pos, kind='stable')
        ordered = pos[order]
        max_p = int(pos.max())
        disc = self._active_disc_head()
        state = (None, None, None)
        sym = None
        for start, views in self.causal_encoder.blocks(ids[:max_p]):
            if disc is not None and (disc['k_lags'] or int(disc.get('state_layers', 0))):
                sym, state = self._disc_block(ids[start:start + len(views['local_x'])], disc, state)
            lo, hi = np.searchsorted(ordered, [start + 1, start + len(views['local_x']) + 1])
            for i in range(lo, hi, 2048):
                idx = order[i:min(i + 2048, hi)]
                block = pos[idx]
                rows = self.causal_encoder.compact_features_from_views(views, block - start - 1)
                sym_b = ConceptModel._slice_sym_ctx(sym, block - start - 1)
                out[idx] = self.model.observed_logp(rows, 'y', ids[block], sym_ctx=sym_b)
        return out

    def score_documents(self, sequences):
        """Share probability tiles between documents while keeping prefixes separate."""
        disc_head = self._active_disc_head()
        has_state = disc_head is not None and int(disc_head.get('state_layers', 0)) > 0
        use_sym = disc_head is not None and (int(disc_head.get('k_lags', 0)) > 0 or has_state)
        if use_sym:
            # A tile can start mid-document. Never treat a BLAS batch as EOS.
            state = None
            hybrid_state = None
            horizons = tuple(disc_head.get('horizons') or ())
            sal_horizons = tuple(disc_head.get('sal_horizons') or ())
            sal_tau = float(disc_head.get('sal_tau', 0.50))
            need_traces = (
                (not has_state)
                or int(disc_head.get('skip_traces', 0)) > 0
                or (disc_head.get('role_weights') is not None)
            )
            n_tr = (len(horizons) + len(sal_horizons)) if need_traces else 0
            for rows, y, sym in self._numeric_batches(sequences, with_targets=True, with_symbolic=True):
                ids = sym['lags'][:, 0]
                cuts = np.flatnonzero(sym['doc_starts'])
                parts = [[] for _ in range(n_tr)]
                h_parts = []
                for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(ids)]):
                    if a == b:
                        continue
                    reset_a = bool(sym['doc_starts'][a])
                    if need_traces:
                        _, traces, state = discriminative.extract_symbolic_block(
                            ids[a:b], disc_head['E'], sym['salience'], horizons, 1, self.eos,
                            None if reset_a else state,
                            sal_horizons=sal_horizons, sal_tau=sal_tau)
                        for bucket, trace in zip(parts, traces):
                            bucket.append(trace)
                    if has_state:
                        h_seg, hybrid_state = discriminative.extract_state_block(
                            ids[a:b], disc_head, state=(None if reset_a else hybrid_state),
                        )
                        h_parts.append(h_seg)
                if need_traces:
                    sym['traces'] = [np.vstack(bucket) for bucket in parts]
                if has_state:
                    sym['state_h'] = np.vstack(h_parts)
                yield self.model.observed_logp(rows, 'y', y, sym_ctx=sym), y
        else:
            for rows, y in self._numeric_batches(sequences, with_targets=True):
                yield self.model.observed_logp(rows, 'y', y), y

    def prepare_eval_batch(self, sequences, limit=2048):
        documents = self._documents(sequences)
        if not documents or self.model is None:
            return None
        counts = [len(doc) - 1 for doc in documents]
        total = max(sum(counts), 1)
        frames, targets, lags_l, src_docs = [], [], [], []
        for doc, count in zip(documents, counts):
            take = max(1, int(round(int(limit) * count / total)))
            positions = np.unique(np.linspace(1, len(doc) - 1, min(take, count)).round().astype(np.int64))
            frames.append(self._numeric_rows(doc, positions=positions - 1))
            targets.append(doc[positions])
            arr_d = np.asarray(doc, dtype=np.int64)[:-1]
            dl, _ = self._doc_symbolic_lags(arr_d, positions - 1)
            lags_l.append(dl)
            src_docs.append((arr_d, positions - 1))
        sym = dict(lags=np.vstack(lags_l), source_docs=src_docs,
                   salience=self.causal_encoder.salience, eos=self.eos)
        return dict(frame=np.vstack(frames), y=np.concatenate(targets), sym_ctx=sym)

    def eval_batch_nll(self, batch, kinds=None, state=None):
        if self.model is None or not batch or not len(batch.get('y', [])):
            return float(math.log(max(self.vocabulary, 2)))
        frame, targets = batch['frame'], batch['y']
        losses = self.model.observed_logp(frame, 'y', targets, sym_ctx=batch.get('sym_ctx'))
        if kinds is not None and state is not None:
            from .media import error_by_kind
            state['nll_by_kind'] = error_by_kind(losses, targets, kinds)
        return float(-losses.mean())

    def cursor(self, ids=()):
        return _CausalTableCursor(self, ids)

    prediction_cursor = cursor

    def generate(self, prompt, count=None, *, steps=None, stop=(), temperature=0.0, top_p=1.0,
                 seed=0, cursor=None, evidence=None):
        """Decode tokens directly from the model's predictive distribution (no external guards)."""
        return_with_prompt = count is None
        n_new = int(8 if steps is None else steps) if count is None else int(count)
        stop_set = {int(t) for t in (stop or ()) if t is not None}
        temp = float(temperature) if temperature is not None else 0.0
        p_cut = float(top_p) if top_p is not None else 1.0
        rng = np.random.default_rng(int(seed))
        prompt_list = [int(t) for t in prompt]
        cur = self.cursor(prompt_list) if cursor is None else cursor
        produced = []
        for _ in range(max(0, n_new)):
            dist = cur.distribution()
            token = _draw_token(dist, temperature=temp, rng=rng, top_p=p_cut)
            if stop_set and token in stop_set:
                break
            if evidence is not None:
                evidence.append(self._token_evidence(dist, token))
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

    @staticmethod
    def _horizon_names(enc):
        if enc is None:
            return []
        horizons = [f'lag_0..{enc.max_local_order - 1}'] + [f'ema_{h}' for h in enc.ema_horizons] + ['prefisso_intero']
        if getattr(enc, 'relation_width', 0) > 0:
            horizons.append(f'relazioni_{enc.relation_width}')
        if getattr(enc, 'concept_bank', None) is not None:
            horizons.append(f'banca_concetti_{enc.concept_bank.n_slots}x{enc.bank_width}')
        return horizons

    def _bank_examples(self, decode=None, max_slots=16, max_words=6):
        """Summarize discovered orthogonal ConceptBank slots with representative decoded tokens."""
        enc = self.causal_encoder
        bank = getattr(enc, 'concept_bank', None) if enc is not None else None
        if bank is None or bank.n_slots <= 0:
            return []
        sal = np.asarray(enc.salience, dtype=np.float64)
        out = []
        for s_i in range(min(int(bank.n_slots), int(max_slots))):
            members = np.flatnonzero(bank.slot_of == s_i)
            members = members[members != int(self.eos)]
            if not len(members):
                continue
            order = np.argsort(-sal[members], kind='stable')
            top_ids = members[order[:int(max_words)]]
            words = [self._decode_token_label(int(tok), decode) for tok in top_ids]
            dim_s = int(bank.offsets[s_i + 1] - bank.offsets[s_i])
            out.append(dict(slot=int(s_i + 1), members=int(len(members)), dim=dim_s, words=words))
        return out

    def describe(self, decode=None):
        """Telemetry of the tabular ``ConceptModel`` on the causal table, for the UI and checkpoints."""
        levels = list(getattr(self.model, 'levels', None) or ()) if self.model is not None else []
        c_list = [int(lv.get('concepts', 0)) for lv in levels]
        if not c_list and self.model is not None:
            c_list = [int(len(self.model.statistics.get('C', ())))]
        used = [float(lv.get('in_use', lv.get('concepts', 0))) for lv in levels]
        gates = [round(self._entropic_gate(lv.get('mass', ())), 4) for lv in levels]
        enc = self.causal_encoder
        horizons = self._horizon_names(enc)
        pred_cols = int(enc.width) if enc else 0
        target_dim = int(enc.target_dim) if enc else 0
        bank_slots = int(enc.concept_bank.n_slots) if (enc and enc.concept_bank is not None) else 0
        bank_width = int(enc.bank_width) if enc else 0
        relation_width = int(enc.relation_width) if enc else 0
        bank_examples = self._bank_examples(decode) if bank_slots else []
        space = int(self.vocabulary * ((target_dim + 2 * enc.context_dim + enc.coordinates.shape[1]) if enc else 0))
        if enc:
            space += sum(a.size for a in enc.composition_arrays().values())
        head = ((self.model.observed_targets.get('y') or getattr(self.model, '_live_head', None))
                if self.model is not None else None) or {}
        head_params = (head['probability'].size if isinstance(head.get('probability'), np.ndarray)
                       else int(getattr(head.get('counts'), 'nnz', 0)))
        cond = head.get('conditional') if head else None
        cond_concepts = 0
        if cond is not None and cond.get('W') is not None:
            head_params += int(np.asarray(cond['W']).size)
            cond_concepts = int(np.asarray(cond['W']).shape[0])
            if cond.get('innovation') is not None:
                head_params += sum(cond['innovation'][k].size for k in ('mean', 'transform', 'basis')) + 1
        elif self.model is not None and isinstance(getattr(self.model, 'outcome', None), dict):
            live_cond = self.model.outcome.get('cond')
            if live_cond is not None:
                cond_concepts = int(live_cond.get('k', 0))
        disc = head.get('discriminative') if head else None
        disc_concepts = 0
        disc_level = -1
        use_swiglu = False
        sal_horizons = []
        state_layers = 0
        state_heads = 0
        win_size = 0
        if disc is not None and float(disc.get('s_disc', 0.)) > 0.:
            disc_concepts = int(disc.get('k_concepts', 0) or 0)
            disc_level = int(disc.get('concept_level', -1))
            use_swiglu = bool(disc.get('Wv') is not None and disc.get('bv') is not None)
            sal_horizons = [int(h) for h in (disc.get('sal_horizons') or ())]
            state_layers = int(disc.get('state_layers', 0) or 0)
            state_heads = int(disc.get('state_heads', 0) or 0)
            win_size = int(disc.get('win_size', 0) or 0)
            for key in ('E', 'b', 'ln_f', 'W_lin', 'W1', 'b1', 'Wv', 'bv', 'W2', 'gamma', 'G', 'B_concept'):
                if disc.get(key) is not None:
                    head_params += int(np.asarray(disc[key]).size)
            for blk_w in (disc.get('state_blocks') or ()):
                for pname in ('ln1', 'conv_w', 'conv_b', 'Wqkvg', 'Wo', 'Wab', 'bab', 'ln2', 'W1', 'Wv', 'W2'):
                    arr = blk_w.get(pname) if isinstance(blk_w, dict) else getattr(blk_w, pname, None)
                    if arr is not None:
                        head_params += int(np.asarray(arr).size)
        elif self.model is not None and isinstance(getattr(self.model, 'outcome', None), dict):
            live_disc = self.model.outcome.get('disc')
            if live_disc is not None:
                disc_concepts = int(getattr(live_disc, 'k_concepts', 0) or 0)
                disc_level = int(self.model.outcome.get('disc_level', getattr(live_disc, 'concept_level', -1)))
                use_swiglu = bool(getattr(live_disc, 'Wv', None) is not None)
                sal_horizons = [int(h) for h in (getattr(live_disc, 'sal_horizons', ()) or ())]
                state_layers = int(getattr(live_disc, 'state_layers', 0) or 0)
                state_heads = int(getattr(live_disc, 'state_heads', 0) or 0)
                win_size = int(getattr(live_disc, 'win_size', 0) or 0)
        ckpt_fmt = (STATE_CONCEPT_FORMAT if state_layers > 0 else (
            CONCEPT_MEMORY_FORMAT if (use_swiglu or sal_horizons or bank_slots > 0)
            else DISCRIMINATIVE_FORMAT
        ))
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
                cond_concepts=cond_concepts,
                disc_concepts=disc_concepts,
                disc_level=disc_level,
                use_swiglu=use_swiglu,
                sal_horizons=sal_horizons,
                state_layers=state_layers,
                state_heads=state_heads,
                win_size=win_size,
                bank_slots=bank_slots,
                bank_width=bank_width,
                relation_width=relation_width,
                bank_examples=bank_examples,
                checkpoint_format=ckpt_fmt,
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

        def _pick_clean(scores, limit, positive_only=False):
            picked = []
            order = np.argsort(-scores)
            for idx in order[:max(limit * 8, 24)]:
                ii = int(idx)
                val = float(scores[ii])
                if not np.isfinite(val) or (positive_only and val <= 0.0):
                    break
                if ii == self.eos:
                    continue
                lbl = self._decode_token_label(ii, decode)
                if not lbl or '\ufffd' in lbl or lbl.startswith('#'):
                    continue
                if lbl not in picked:
                    picked.append(lbl)
                    if len(picked) >= limit:
                        break
            if not picked and len(order):
                for idx in order[:limit]:
                    ii = int(idx)
                    if ii != self.eos and np.isfinite(scores[ii]) and (not positive_only or scores[ii] > 0.0):
                        picked.append(self._decode_token_label(ii, decode))
            return picked

        if statistics['U'].shape[1] >= d_ctx:
            mean, std = self.model.encoder.mean, self.model.encoder.std
            # Use the concept's deviation from the corpus mean so distinctive context tokens surface instead of stopwords.
            mu_dev = (statistics['U'][concept_idx, :d_ctx] / c_val) * std[:d_ctx]
            if float(np.linalg.norm(mu_dev)) < 1e-6:
                mu_dev = mu_dev + mean[:d_ctx]
            ctx_scores = enc.context_embeddings @ mu_dev.astype(np.float32)
            if 0 <= self.eos < len(ctx_scores):
                ctx_scores = ctx_scores.copy()
                ctx_scores[self.eos] = -np.inf
            enters = _pick_clean(ctx_scores, k_words, positive_only=False)
        else:
            enters = []
        head = self.model.observed_targets.get('y')
        row = None
        prior = None
        if head is not None:
            prior = head.get('prior')
            shallow = head.get('shallow') or []
            if 0 <= level_idx < len(shallow) and concept_idx < shallow[level_idx]['counts'].shape[0]:
                c_sh = shallow[level_idx]['counts']
                if ConceptModel._is_sparse_counts(c_sh):
                    row = np.asarray(c_sh[concept_idx].toarray(), np.float64).ravel()
                else:
                    row = np.asarray(c_sh[concept_idx], np.float64).copy()
            elif head.get('probability') is not None and concept_idx < head['probability'].shape[0]:
                probability = head['probability']
                if isinstance(probability, np.ndarray):
                    row = np.asarray(probability[concept_idx], np.float64).copy()
                else:
                    weights = np.zeros((1, probability.shape[0]))
                    weights[0, concept_idx] = 1.
                    row = self.model._mix_reading(weights, probability)[0]
        else:
            live_out = getattr(self.model, 'outcome', None) or {}
            live_counts = live_out.get('counts') or []
            if 0 <= level_idx < len(live_counts) and concept_idx < live_counts[level_idx].shape[0]:
                c_lv = live_counts[level_idx]
                if ConceptModel._is_sparse_counts(c_lv):
                    row = np.asarray(c_lv[concept_idx].toarray(), np.float64).ravel()
                else:
                    row = np.asarray(c_lv[concept_idx], np.float64).copy()
        follows = []
        if row is not None and float(row.max()) > 0.0:
            if 0 <= self.eos < len(row):
                row[self.eos] = 0.0
            r_sum = float(row.sum())
            if r_sum > 0.0 and prior is not None and len(prior) == len(row):
                p_c = row / r_sum
                pr = np.asarray(prior, dtype=np.float64).reshape(-1)
                # Distinctive information contribution: high conditional probability AND positive lift over corpus prior.
                lift_score = p_c * np.maximum(0.0, np.log((p_c + 1e-4) / (pr + 1e-4)))
                if float(lift_score.max()) > 1e-6:
                    follows = _pick_clean(lift_score, k_words, positive_only=True)
            if not follows:
                follows = _pick_clean(row, k_words, positive_only=True)
        return enters, follows

    @staticmethod
    def _graph_sample(levels, limit):
        """Trace the displayed children back through their actual parents.

        A one-to-one continuation is a valid path, but must not crowd every
        split out of the picture. The dominant parent always has a place.
        """
        selected, carried, required, secondary = {}, {}, set(), {}
        for li in reversed(range(len(levels))):
            level = levels[li]
            mass = np.asarray(level['mass'])
            links = level.get('parents')
            unchanged = np.zeros(len(mass), dtype=bool)
            if li and links is not None:
                dominant = links.argmax(axis=0)
                siblings = np.bincount(dominant, minlength=links.shape[0])
                unchanged = (siblings[dominant] == 1) & (links[dominant, np.arange(len(mass))] == 1.)
            carried[li] = unchanged
            # Fill gaps with the strongest secondary paths, then actual
            # refinements by mass. Never synthesize an edge for the display.
            ranked = sorted(range(len(mass)), key=lambda k: (
                k not in required, -secondary.get(k, 0.), bool(unchanged[k]), -mass[k], k))
            chosen = selected[li] = ranked[:limit]
            required, secondary = set(), {}
            if li and links is not None:
                for k in chosen:
                    required.add(int(dominant[k]))
                    column = links[:, k]
                    for parent in np.flatnonzero(column > 0):
                        if parent != dominant[k]:
                            secondary[parent] = secondary.get(parent, 0.) + mass[k] * column[parent]
        return selected, carried

    def graph(self, top=64, decode=None):
        """Self-explanatory multi-concept graph: primary CP hierarchy + orthogonal ConceptBank slots."""
        lvs = list(getattr(self.model, 'levels', None) or ())
        if not lvs or self.causal_encoder is None:
            return {}
        self.model._flush_outcome_counts()
        per_layer = max(6, min(8, int(top) // len(lvs)))
        chosen, carried = self._graph_sample(lvs, per_layer)
        nodes, edges = [], []
        group_labels = {1: 'Gerarchia primaria CP'}
        for li, lv in enumerate(lvs):
            layer = li + 1
            masses = np.asarray(lv['mass'], dtype=np.float64)
            parents = lv.get('parents')
            for k in chosen[li]:
                enters, follows = self._concept_token_labels(li, k, decode)
                role = 'concetto generale' if layer == 1 else f'concetto del livello {layer}'
                count, displayed = 0, 0.
                if li and parents is not None:
                    col = parents[:, k]
                    count = int(np.count_nonzero(col > 0.))
                    if carried[li][k]:
                        role = 'continuità del ramo'
                    visible = sorted(chosen[li-1], key=lambda j: -col[j])
                    for j in visible[:4]:
                        share = float(col[j])
                        if share <= 0.:
                            break
                        displayed += share
                        lift = share / max(float(lvs[li-1]['mass'][j]), 1e-12)
                        edges.append(dict(source=f'L{li}_C{j}', target=f'L{layer}_C{k}',
                                          weight=float(share * masses[k]), parent_share=share,
                                          lift=lift, kind='porta a', continuation=bool(carried[li][k])))
                nodes.append(dict(
                    id=f'L{layer}_C{k}', group=1, layer=layer, concept=k,
                    mass=float(masses[k]), role=role, enters=enters, follows=follows,
                    parent_count=count, displayed_share=displayed,
                    examples=enters[:2] + follows[:2], heads=1,
                ))
            if layer == len(lvs):
                for a, b, w in (getattr(self.model, 'edges', None) or ()):
                    a, b = int(a), int(b)
                    if a in chosen[li] and b in chosen[li] and a != b and float(w) > 1e-3:
                        edges.append(dict(source=f'L{layer}_C{a}', target=f'L{layer}_C{b}',
                                          weight=float(w), kind='legge'))
        total = sum(len(lv['mass']) for lv in lvs)

        # Export CP-discovered orthogonal multi-concept slots directly as View 2 so they are visible in the graph!
        bank_examples = self._bank_examples(decode)
        if bank_examples:
            b_grp = 2
            group_labels[b_grp] = f'Concetti multipli ortogonali ({len(bank_examples)} slot CP)'
            total_members = max(sum(int(s['members']) for s in bank_examples), 1)
            root_id, comp_id = 'BANK_ROOT', 'BANK_COMPOSE'
            nodes.append(dict(
                id=root_id, group=b_grp, layer=1, concept=0, kind='bank_root',
                mass=1.0, role='Contesto in ingresso (tutti i simboli)',
                enters=[f'{len(bank_examples)} dimensioni ortogonali scoperte dalla CP'],
                follows=[], parent_count=0, displayed_share=0.0, examples=[], heads=1,
            ))
            for slot in bank_examples:
                s_idx = int(slot['slot'])
                sid = f'SLOT_{s_idx}'
                s_share = float(slot['members']) / float(total_members)
                words = list(slot.get('words') or ())
                nodes.append(dict(
                    id=sid, group=b_grp, layer=2, concept=s_idx, kind='bank_slot',
                    mass=max(0.06, s_share), members=int(slot['members']), dim=int(slot['dim']),
                    role=f'Slot concettuale ortogonale {s_idx}',
                    enters=words, follows=[], parent_count=1, displayed_share=1.0,
                    examples=words[:4], heads=1,
                ))
                edges.append(dict(source=root_id, target=sid, weight=max(0.15, s_share),
                                  parent_share=1.0, kind='slot'))
                edges.append(dict(source=sid, target=comp_id, weight=max(0.15, s_share),
                                  parent_share=max(0.15, s_share), kind='slot'))
            nodes.append(dict(
                id=comp_id, group=b_grp, layer=3, concept=0, kind='bank_compose',
                mass=1.0, role='Composizione Multi-Concetto (SwiGLU Concept-FiLM + Stato Ibrido)',
                enters=[f'Fonde i {len(bank_examples)} slot ortogonali con la gerarchia CP per predire il prossimo simbolo'],
                follows=[], parent_count=len(bank_examples), displayed_share=1.0, examples=[], heads=1,
            ))
            total += len(bank_examples)

        # Also export any active complementary orthogonal perspectives discovered by R^2 peeling!
        head = (getattr(self.model, 'observed_targets', None) or {}).get('y') or {}
        p_head = head.get('perspectives') if isinstance(head, dict) else None
        p_specs = getattr(self.model, 'perspectives', None) or ()
        prior = head.get('prior') if isinstance(head, dict) else None
        if isinstance(p_head, dict) and p_head.get('items') and p_specs:
            next_grp = max(group_labels) + 1
            pr_arr = None if prior is None else np.asarray(prior, dtype=np.float64).reshape(-1)
            for p_pos, item in enumerate(p_head['items']):
                p_idx = int(item.get('index', p_pos))
                if not (0 <= p_idx < len(p_specs)):
                    continue
                counts_l = item.get('counts') or ()
                if not counts_l:
                    continue
                alpha_v = float(item.get('alpha', 0.0))
                if alpha_v < 0.01:
                    continue
                g_id = next_grp
                next_grp += 1
                group_labels[g_id] = f'Prospettiva ortogonale {p_pos + 1} (α={alpha_v:.2f})'
                c_coarse = counts_l[0]
                c_leaf = counts_l[-1]
                mass_c = np.asarray(c_coarse.sum(axis=1), dtype=np.float64).ravel() if ConceptModel._is_sparse_counts(c_coarse) else np.asarray(c_coarse, dtype=np.float64).sum(axis=1)
                tot_c = max(float(mass_c.sum()), 1.0)
                top_c = [int(i) for i in np.argsort(-mass_c)[:6] if mass_c[i] > 0.0]

                def _lift_labels(mat, r_i):
                    r = np.asarray(mat[r_i].toarray(), dtype=np.float64).ravel() if ConceptModel._is_sparse_counts(mat) else np.asarray(mat[r_i], dtype=np.float64).copy()
                    if 0 <= self.eos < len(r):
                        r[self.eos] = 0.0
                    rs = float(r.sum())
                    if rs <= 0.0:
                        return []
                    sc = r
                    if pr_arr is not None and len(pr_arr) == len(r):
                        pc = r / rs
                        ls = pc * np.maximum(0.0, np.log((pc + 1e-4) / (pr_arr + 1e-4)))
                        if float(ls.max()) > 1e-6:
                            sc = ls
                    out_w = []
                    for tok_i in np.argsort(-sc)[:24]:
                        ii = int(tok_i)
                        if ii == self.eos or sc[ii] <= 0.0:
                            break
                        lbl = self._decode_token_label(ii, decode)
                        if lbl and '\ufffd' not in lbl and not lbl.startswith('#') and lbl not in out_w:
                            out_w.append(lbl)
                            if len(out_w) >= 3:
                                break
                    return out_w

                for ci in top_c:
                    fol = _lift_labels(c_coarse, ci)
                    nodes.append(dict(
                        id=f'P{p_pos + 1}_L1_C{ci}', group=g_id, layer=1, concept=ci,
                        mass=float(mass_c[ci] / tot_c), role=f'prospettiva {p_pos + 1} · generale',
                        enters=[f'vista ortogonale {p_pos + 1}'], follows=fol,
                        parent_count=0, displayed_share=0.0, examples=fol[:3], heads=1,
                    ))
                if len(counts_l) > 1:
                    mass_l = np.asarray(c_leaf.sum(axis=1), dtype=np.float64).ravel() if ConceptModel._is_sparse_counts(c_leaf) else np.asarray(c_leaf, dtype=np.float64).sum(axis=1)
                    tot_l = max(float(mass_l.sum()), 1.0)
                    pars = p_specs[p_idx].get('parents') or ()
                    # Map each leaf up to its coarse ancestor
                    leaf_to_coarse = np.arange(len(mass_l), dtype=np.int64)
                    for par_arr in reversed(pars):
                        leaf_to_coarse = np.asarray(par_arr, dtype=np.int64)[leaf_to_coarse]
                    top_c_set = set(top_c)
                    top_l = [int(i) for i in np.argsort(-mass_l) if mass_l[i] > 0.0 and int(leaf_to_coarse[i]) in top_c_set][:8]
                    for li_k in top_l:
                        anc = int(leaf_to_coarse[li_k])
                        fol = _lift_labels(c_leaf, li_k)
                        nodes.append(dict(
                            id=f'P{p_pos + 1}_L2_C{li_k}', group=g_id, layer=2, concept=li_k,
                            mass=float(mass_l[li_k] / tot_l), role=f'prospettiva {p_pos + 1} · foglia',
                            enters=[f'vista ortogonale {p_pos + 1}'], follows=fol,
                            parent_count=1, displayed_share=1.0, examples=fol[:3], heads=1,
                        ))
                        edges.append(dict(
                            source=f'P{p_pos + 1}_L1_C{anc}', target=f'P{p_pos + 1}_L2_C{li_k}',
                            weight=float(mass_l[li_k] / tot_l), parent_share=1.0, lift=1.0,
                            kind='porta a', continuation=False,
                        ))
                total += int(len(mass_c))

        return dict(nodes=nodes, edges=edges, shown=len(nodes), total=total, group_labels=group_labels)

    @staticmethod
    def _token_evidence(prob, token):
        """Keep only the actual prediction and its three leading alternatives."""
        return float(prob[token]), [(int(i), float(prob[i])) for i in np.argsort(-prob)[:3]]

    def explain(self, prompt_ids, produced_ids, decode, *, evidence=None):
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
        head = self.model.observed_targets.get('y') or getattr(self.model, '_live_head', None) or {}
        prior = np.asarray(head.get('prior', np.ones(self.vocabulary))).reshape(-1)
        levels = list(getattr(self.model, 'levels', None) or ())
        layer = int(levels[-1].get('depth', len(levels) or 1)) if levels else 1
        full_sym = self._doc_sym_ctx(full[:-1]) if evidence is None else None
        steps = []
        bank = getattr(enc, 'concept_bank', None)
        slot_of = bank.slot_of if bank is not None else None
        for step_idx in range(len(produced)):
            pos = len(prompt_list) + step_idx
            src = pos - 1
            token = int(full[pos])
            row = enc.compact_features_from_views(views, np.array([src], np.int64))
            t = self.model.assignments(row)[0]
            if evidence is None:
                step_sym = ConceptModel._slice_sym_ctx(full_sym, np.array([src], np.int64)) if full_sym is not None else None
                prob = np.asarray(self.model.predict_proba(row, 'y', sym_ctx=step_sym)[0][0], np.float64)
                p_tok, leaders = self._token_evidence(prob, token)
            else:
                p_tok, leaders = evidence[step_idx]
            best_k = int(np.argmax(t))
            cid = f'L{layer}_C{best_k}'
            if cid not in names:
                ent, fol = self._concept_token_labels(max(len(levels) - 1, 0), best_k, decode)
                names[cid] = f"{', '.join(ent[:2])} → {', '.join(fol[:2])}"
            says = [(str(decode([ti])), value) for ti, value in leaders]
            reference = float(prior[token]) if token < len(prior) else 1e-300
            effect = float(math.log(max(p_tok, 1e-300)) - math.log(max(reference, 1e-300)))
            looked, total = [], 0.0
            for lag_off, weight in ((0, 1.0), (1, 0.7), (2, 0.45)):
                if src - lag_off >= 0:
                    looked.append((int(src - lag_off), weight))
                    total += weight
            looked = [[j, round(float(w / max(total, 1e-6)), 4)] for j, w in looked[:6]]
            lit_views = [dict(id=cid, membership=float(t[best_k]), looked=looked, held=looked[:2])]
            if slot_of is not None:
                seen_slots = {}
                for j in range(src, -1, -1):
                    tj = int(full[j])
                    if tj == self.eos:
                        break
                    if 0 <= tj < len(slot_of):
                        s_id = int(slot_of[tj])
                        if s_id >= 0 and s_id not in seen_slots:
                            seen_slots[s_id] = j
                            if len(seen_slots) >= 4:
                                break
                for s_id, j_hit in seen_slots.items():
                    slot_key = f'SLOT_{s_id + 1}'
                    if slot_key not in names:
                        names[slot_key] = f'Slot concettuale ortogonale {s_id + 1}'
                    lit_views.append(dict(
                        id=slot_key,
                        membership=1.0,
                        looked=[[int(j_hit), 1.0]],
                        held=[[int(j_hit), 1.0]],
                    ))
            steps.append(dict(
                position=pos, token=token, logp=float(math.log(max(p_tok, 1e-300))),
                levels=[dict(level=layer, says=says, effect=effect, lit=lit_views)],
                memory=dict(weight=0.0, sources=[]),
            ))
        return dict(words=words, prompt_length=len(prompt_list), steps=steps, names=names)

    # ---- persistence (v7 with complementary coordinates, v4-v6 compatible) ---------------------------
    @staticmethod
    def _pack_counts(tensors, prefix, mat):
        if ConceptModel._is_sparse_counts(mat):
            csr = mat.tocsr()
            tensors[f'{prefix}.data'] = np.ascontiguousarray(csr.data, np.float32)
            tensors[f'{prefix}.indices'] = np.ascontiguousarray(csr.indices, np.int32)
            tensors[f'{prefix}.indptr'] = np.ascontiguousarray(csr.indptr, np.int32)
            tensors[f'{prefix}.shape'] = np.asarray(csr.shape, np.int64)
            return True
        tensors[prefix] = np.ascontiguousarray(mat, np.float32)
        return False

    @staticmethod
    def _unpack_counts(tensors, prefix, c_dtype):
        if f'{prefix}.data' in tensors and f'{prefix}.indices' in tensors and f'{prefix}.indptr' in tensors:
            from scipy import sparse
            shape = tuple(int(v) for v in tensors[f'{prefix}.shape'])
            return sparse.csr_matrix(
                (tensors[f'{prefix}.data'].astype(np.float32, copy=False),
                 tensors[f'{prefix}.indices'].astype(np.int32, copy=False),
                 tensors[f'{prefix}.indptr'].astype(np.int32, copy=False)),
                shape=shape,
            )
        if prefix in tensors:
            return tensors[prefix].astype(c_dtype, copy=False)
        return None

    def _tensors(self):
        enc = self.causal_encoder
        cm = self.model
        head = cm.observed_targets['y']
        standard = list(head['categories']) == [f't{v}' for v in range(self.vocabulary)]
        meta = dict(
            format=COORDINATE_FORMAT if enc.concept_dim else PREVIOUS_FORMAT,
            vocabulary=self.vocabulary, eos=self.eos, embed_dim=self.embed_dim, seed=self.seed,
            max_concepts=self.max_concepts, decode_temperature=self.decode_temperature,
            covariance=self.covariance, concept_options=self.concept_options, auto_dim=self.auto_dim,
            rows=int(getattr(cm, 'rows', 0) or 0) + int(getattr(cm, '_prior_rows', 0) or 0),
            feature_names=self._names, ema_horizons=list(enc.ema_horizons),
            max_local_order=int(enc.max_local_order), doc_p90=float(self._doc_p90),
            standard_categories=standard, categories=None if standard else list(head['categories']),
            kappa=float(cm.kappa), head_kappa=float(head['kappa']), above=cm.above is not None,
            semantic_weight=float(head.get('semantic_weight', 1.)),
            routing_power=float(head.get('routing_power', 1.)),
        )
        levels = list(getattr(cm, 'levels', None) or ())
        meta['levels'] = [dict(depth=int(lv.get('depth', i + 1)), concepts=int(lv.get('concepts', 0)))
                          for i, lv in enumerate(levels)]
        shallow = list(head.get('shallow') or ())
        meta['shallow'] = len(shallow)
        if head.get('evidence') is not None:
            meta['evidence'] = head['evidence']
        meta['graph_head'] = bool(head.get('graph', True))
        tensors = {
            'enc.target_embeddings': np.ascontiguousarray(enc.target_embeddings, np.float32),
            'enc.context_embeddings': np.ascontiguousarray(enc.context_embeddings, np.float32),
            'enc.far_embeddings': np.ascontiguousarray(enc.far_embeddings, np.float32),
            'enc.salience': np.ascontiguousarray(enc.salience, np.float32),
            'cm.mean': np.ascontiguousarray(cm.encoder.mean, np.float64),
            'cm.std': np.ascontiguousarray(cm.encoder.std, np.float64),
            'cm.root_p': np.ascontiguousarray(cm.root_p, np.float64),
            'cm.root_g': np.ascontiguousarray(cm.root_g, np.float64),
            'cm.resolution': np.ascontiguousarray(cm.resolution, np.float64),
        }
        if enc.concept_dim:
            tensors['enc.coordinates'] = np.ascontiguousarray(enc.coordinates, np.float32)
        meta['pair_depth'] = len(enc.layers)
        meta['selected_scales'] = list(enc.selected)
        tensors.update(enc.composition_arrays())
        proj = getattr(cm, 'projection', None)
        if proj is not None:
            meta['projection'] = True
            tensors['cm.proj.W'] = np.ascontiguousarray(proj['W'], np.float64)
            tensors['cm.proj.mean'] = np.ascontiguousarray(proj['mean'], np.float64)
            tensors['cm.proj.std'] = np.ascontiguousarray(proj['std'], np.float64)
            if proj.get('W0') is not None:
                tensors['cm.proj.W0'] = np.ascontiguousarray(proj['W0'], np.float32)
            if proj.get('B_cond') is not None:
                tensors['cm.proj.B_cond'] = np.ascontiguousarray(proj['B_cond'], np.float32)
            if proj.get('W0_cond') is not None:
                tensors['cm.proj.W0_cond'] = np.ascontiguousarray(proj['W0_cond'], np.float32)
        sparse_head = False
        if 'counts' in head:
            sparse_head = self._pack_counts(tensors, 'head.counts', head['counts'])
            tensors['head.prior'] = np.ascontiguousarray(np.asarray(head['prior']).reshape(-1), np.float64)
        if not sparse_head:
            tensors['head.probability'] = np.ascontiguousarray(head['probability'], np.float32)
        if head.get('target_sum') is not None:
            tensors['head.target_sum'] = np.ascontiguousarray(head['target_sum'], np.float32)
        for i, part in enumerate(shallow):
            self._pack_counts(tensors, f'head.shallow.{i}.counts', part['counts'])
        cond = head.get('conditional')
        if cond is not None and float(cond.get('beta', 0.)) > 0.:
            # Old readers must not silently drop part of the prediction law.
            if cond.get('powers') is not None:
                meta['format'] = CALIBRATED_FORMAT
            residual = cond.get('innovation')
            if residual is not None:
                meta['format'] = CHECKPOINT_FORMAT
                meta['innovation_strength'] = float(residual['strength'])
                for key in ('mean', 'transform', 'basis'):
                    tensors['head.innovation.' + key] = np.ascontiguousarray(residual[key], np.float32)
            meta['conditional'] = dict(level=int(cond['level']), lam=float(cond.get('lam', 0.)),
                                       beta=float(cond['beta']), transport=bool(cond.get('transport', False)),
                                       powers=cond.get('powers'))
            tensors['head.cond.W'] = np.ascontiguousarray(cond['W'], np.float32)
            tensors['head.cond.mu_x'] = np.ascontiguousarray(cond['mu_x'], np.float32)
            if cond.get('b') is not None:
                tensors['head.cond.b'] = np.ascontiguousarray(cond['b'], np.float32)
            if cond.get('mu_work') is not None:
                tensors['head.cond.mu_work'] = np.ascontiguousarray(cond['mu_work'], np.float32)
            if cond.get('B') is not None and 'cm.proj.B_cond' not in tensors:
                tensors['head.cond.B'] = np.ascontiguousarray(cond['B'], np.float32)
        persp_head = head.get('perspectives')
        p_specs_all = getattr(cm, 'perspectives', None) or []
        if persp_head and persp_head.get('items') and p_specs_all:
            meta['format'] = PERSPECTIVE_FORMAT
            p_meta_items = []
            for save_idx, item in enumerate(persp_head['items']):
                spec = p_specs_all[int(item['index'])]
                prefix = f'persp.{save_idx}'
                tensors[f'{prefix}.cols'] = np.ascontiguousarray(spec['cols'], np.int32)
                tensors[f'{prefix}.W'] = np.ascontiguousarray(spec['W'], np.float32)
                tensors[f'{prefix}.mean'] = np.ascontiguousarray(spec['mean'], np.float32)
                tensors[f'{prefix}.std'] = np.ascontiguousarray(spec['std'], np.float32)
                tensors[f'{prefix}.centroids'] = np.ascontiguousarray(spec['centroids'], np.float32)
                for pl_i, par_arr in enumerate(spec.get('parents') or ()):
                    tensors[f'{prefix}.parent.{pl_i}'] = np.ascontiguousarray(par_arr, np.int32)
                counts_list = item['counts']
                for cl_i, c_mat in enumerate(counts_list):
                    self._pack_counts(tensors, f'{prefix}.counts.{cl_i}', c_mat)
                p_meta_items.append(dict(
                    alpha=float(item['alpha']),
                    kappa=float(item['kappa']),
                    temp=float(item['temp']),
                    widths=[int(w) for w in spec['widths']],
                    n_parents=len(spec.get('parents') or ()),
                    n_counts=len(counts_list),
                ))
            meta['perspectives'] = dict(
                s_base=float(persp_head['s_base']),
                s_prior=float(persp_head['s_prior']),
                items=p_meta_items,
            )
        disc_head = head.get('discriminative')
        if disc_head is not None and float(disc_head.get('s_disc', 0.)) > 0.:
            has_swiglu = (disc_head.get('Wv') is not None and disc_head.get('bv') is not None)
            sal_horizons = [int(h) for h in (disc_head.get('sal_horizons') or ())]
            n_state = int(disc_head.get('state_layers', 0) or 0)
            if n_state > 0:
                meta['format'] = STATE_CONCEPT_FORMAT
            else:
                meta['format'] = CONCEPT_MEMORY_FORMAT if (has_swiglu or sal_horizons) else DISCRIMINATIVE_FORMAT
            has_concept = (disc_head.get('G') is not None and disc_head.get('B_concept') is not None)
            sb_meta = []
            if n_state > 0:
                tensors['disc.ln_f'] = np.ascontiguousarray(disc_head['ln_f'], np.float32)
                for li, blk_w in enumerate(disc_head.get('state_blocks') or ()):
                    h_win_i = int(blk_w['h_win'])
                    h_rec_i = int(blk_w['n_heads']) - h_win_i
                    sb_meta.append(dict(
                        d=int(blk_w['d']),
                        n_heads=int(blk_w['n_heads']),
                        h_win=h_win_i,
                        win_size=int(blk_w['win_size']),
                        conv_k=int(blk_w['conv_k']),
                        H_ffn=int(blk_w['H_ffn']),
                    ))
                    if h_win_i > 0 and blk_w.get('alibi_slopes') is not None:
                        tensors[f'disc.sb.{li}.alibi_slopes'] = np.ascontiguousarray(blk_w['alibi_slopes'], np.float32)
                    p_keys = ['ln1', 'conv_w', 'conv_b', 'Wqkvg', 'Wo', 'ln2', 'W1', 'Wv', 'W2']
                    if h_rec_i > 0:
                        p_keys += ['Wab', 'bab']
                    for pk in p_keys:
                        tensors[f'disc.sb.{li}.{pk}'] = np.ascontiguousarray(blk_w[pk], np.float32)
            meta['discriminative'] = dict(
                vocab=int(disc_head['vocab']),
                d=int(disc_head['d']),
                eos=int(disc_head.get('eos', self.eos)),
                k_lags=int(disc_head['k_lags']),
                horizons=[int(h) for h in (disc_head.get('horizons') or ())],
                sal_horizons=sal_horizons,
                sal_tau=float(disc_head.get('sal_tau', 0.50)),
                use_swiglu=bool(has_swiglu),
                state_layers=n_state,
                state_heads=int(disc_head.get('state_heads', 0) or 0),
                win_size=int(disc_head.get('win_size', 0) or 0),
                conv_k=int(disc_head.get('conv_k', 0) or 0),
                emb_scale=float(disc_head.get('emb_scale', 1.0)),
                skip_lags=int(disc_head.get('skip_lags', 0) or 0),
                skip_traces=int(disc_head.get('skip_traces', 0) or 0),
                state_block_meta=sb_meta,
                d_num=int(disc_head.get('d_num', 0)),
                k_concepts=int(disc_head.get('k_concepts', 0)),
                concept_level=int(disc_head.get('concept_level', -1)),
                H=int(disc_head['H']),
                num_scale=float(disc_head.get('num_scale', 1.0)),
                s_prior=float(disc_head['s_prior']),
                s_graph=float(disc_head['s_graph']),
                s_disc=float(disc_head['s_disc']),
                role_weights=disc_head.get('role_weights'),
                has_concept=bool(has_concept),
            )
            for key in ('E', 'b', 'W_lin', 'W1', 'b1', 'W2', 'gamma'):
                tensors[f'disc.{key}'] = np.ascontiguousarray(disc_head[key], np.float32)
            if has_swiglu:
                tensors['disc.Wv'] = np.ascontiguousarray(disc_head['Wv'], np.float32)
                tensors['disc.bv'] = np.ascontiguousarray(disc_head['bv'], np.float32)
            if has_concept:
                tensors['disc.G'] = np.ascontiguousarray(disc_head['G'], np.float32)
                tensors['disc.B_concept'] = np.ascontiguousarray(disc_head['B_concept'], np.float32)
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
        if self.model is None or 'y' not in getattr(self.model, 'observed_targets', {}):
            return 0
        tensors = self._tensors()
        total = int(sum(np.asarray(value).nbytes for value in tensors.values()))
        tensors.clear()
        return total

    def _clear_reports(self):
        if self.model is not None and hasattr(self.model, 'report'):
            self.model.report = None

    def save(self, path):
        self._clear_reports()
        tensors = self._tensors()
        try:
            self._save_safetensors_native(tensors, path)
        finally:
            tensors.clear()
            gc.collect()
        return path

    @classmethod
    def load(cls, path):
        tensors = cls._load_safetensors_native(str(path))
        meta_bytes = tensors.get('tabular_concept_model.meta', tensors.get('meta'))
        if meta_bytes is None:
            raise ValueError('Checkpoint senza metadati del modello tabellare.')
        meta = json.loads(meta_bytes.tobytes().decode('utf-8'))
        fmt = meta.get('format')
        disc_formats = (DISCRIMINATIVE_FORMAT, CONCEPT_MEMORY_FORMAT, STATE_CONCEPT_FORMAT)
        if fmt not in (PREVIOUS_FORMAT, COORDINATE_FORMAT, CALIBRATED_FORMAT,
                       CHECKPOINT_FORMAT, PERSPECTIVE_FORMAT, *disc_formats):
            raise ValueError('Formato del checkpoint non supportato. Sono leggibili i formati da v4 a v11.')
        powers = (meta.get('conditional') or {}).get('powers')
        if fmt not in (PERSPECTIVE_FORMAT, *disc_formats):
            if (fmt == CHECKPOINT_FORMAT) != ('innovation_strength' in meta):
                raise ValueError('Componente residua incoerente con la versione del checkpoint.')
            if fmt in (CALIBRATED_FORMAT, CHECKPOINT_FORMAT):
                if ('head.cond.W' not in tensors or not isinstance(powers, list) or len(powers) != 2
                        or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0. for v in powers)):
                    raise ValueError('Pesi di calibrazione del checkpoint non validi.')
            elif powers is not None or (fmt == COORDINATE_FORMAT) != ('enc.coordinates' in tensors):
                raise ValueError('Coordinate concettuali incoerenti con la versione del checkpoint.')
        else:
            if powers is not None:
                if ('head.cond.W' not in tensors or not isinstance(powers, list) or len(powers) != 2
                        or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0. for v in powers)):
                    raise ValueError('Pesi di calibrazione del checkpoint non validi.')
            if fmt == PERSPECTIVE_FORMAT or meta.get('perspectives') is not None:
                p_meta = meta.get('perspectives')
                if (not isinstance(p_meta, dict) or not p_meta.get('items')
                        or not math.isfinite(float(p_meta.get('s_base', 0.))) or float(p_meta.get('s_base', 0.)) <= 0.
                        or not math.isfinite(float(p_meta.get('s_prior', 0.))) or float(p_meta.get('s_prior', 0.)) <= 0.):
                    raise ValueError('Prospettive concettuali del checkpoint non valide.')
            if fmt in disc_formats:
                d_meta = meta.get('discriminative')
                if (not isinstance(d_meta, dict)
                        or not math.isfinite(float(d_meta.get('s_prior', 0.))) or float(d_meta.get('s_prior', 0.)) <= 0.
                        or not math.isfinite(float(d_meta.get('s_graph', -1.))) or float(d_meta.get('s_graph', -1.)) < 0.
                        or not math.isfinite(float(d_meta.get('s_disc', 0.))) or float(d_meta.get('s_disc', 0.)) <= 0.
                        or int(d_meta.get('d', 0)) <= 0 or int(d_meta.get('H', 0)) <= 0):
                    raise ValueError('Testa discriminativa del checkpoint non valida.')
        obj = cls(
            meta['vocabulary'], eos=meta.get('eos', 0), embed_dim=meta.get('embed_dim', 32),
            seed=meta.get('seed', 0), max_concepts=meta.get('max_concepts', 0),
            decode_temperature=meta.get('decode_temperature', 1.0), covariance=meta.get('covariance', False),
            auto_dim=meta.get('auto_dim', True),
            **(meta.get('concept_options') or {}),
        )
        depth = meta.get('pair_depth', 0)
        if type(depth) is not int or not 0 <= depth <= 63:
            raise ValueError('Profondità della composizione non valida.')
        try:
            layers = [PairLayer(**{k: tensors[f'enc.pair.{i}.{k}'] for k in PairLayer.__annotations__})
                      for i in range(depth)]
        except KeyError as exc:
            raise ValueError('Parametri della composizione mancanti.') from exc
        concept_bank = ConceptBank.from_arrays(tensors)
        enc = CausalTabularTextEncoder(
            obj.vocabulary, layers=layers, selected=meta.get('selected_scales'),
            contrasts=tensors.get('enc.contrasts'), concept_bank=concept_bank,
            target_embeddings=tensors['enc.target_embeddings'],
            context_embeddings=tensors['enc.context_embeddings'],
            far_embeddings=tensors.get('enc.far_embeddings', tensors['enc.context_embeddings']),
            salience=tensors['enc.salience'], coordinates=tensors.get('enc.coordinates'),
            ema_horizons=tuple(meta.get('ema_horizons') or cls.EMA_HORIZONS),
            max_local_order=int(meta.get('max_local_order', 3)),
            eos=obj.eos,
        )
        if 'enc.relevance' in tensors:
            rel = tensors['enc.relevance']
            if (rel.shape != (obj.vocabulary,) or not np.isfinite(rel).all()
                    or np.any(rel < 0) or rel[obj.eos] != 0):
                raise ValueError('Rilevanza categoriale non valida.')
            enc.relevance = rel
        if enc.feature_names != list(meta['feature_names']):
            raise ValueError('Schema delle colonne incompatibile con il checkpoint.')
        obj.causal_encoder = enc
        obj.encoder = enc
        obj._names = list(meta['feature_names'])
        obj._doc_p90 = float(meta.get('doc_p90', 0.0))
        cm = ConceptModel(max_concepts=obj.max_concepts, seed=obj.seed,
                          covariance=obj.covariance, **obj.concept_options)
        encoder = Encoder()
        encoder.numeric = list(obj._names)
        encoder.categorical = []
        encoder.categories = {}
        encoder.offsets = {}
        encoder.width = 0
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
                B_cond=tensors['cm.proj.B_cond'].astype(np.float32) if 'cm.proj.B_cond' in tensors else None,
                W0_cond=tensors['cm.proj.W0_cond'].astype(np.float64) if 'cm.proj.W0_cond' in tensors else None,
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
        cm.statistics['N'] = (tensors['st.N'].astype(np.float64) if 'st.N' in tensors
                              else np.zeros((len(cm.statistics['C']), 0), np.float64))
        cm.above = (
            {key: tensors[f'ab.{key}'].astype(np.float64) for key in STAT_KEYS if f'ab.{key}' in tensors}
            if meta.get('above') else None
        )
        if cm.above is not None:
            cm.above['N'] = (tensors['ab.N'].astype(np.float64) if 'ab.N' in tensors
                             else np.zeros((len(cm.above['C']), 0), np.float64))
        categories = meta.get('categories') or [f't{v}' for v in range(obj.vocabulary)]
        c_dtype = np.float32 if len(categories) > 256 else np.float64
        head = dict(categories=list(categories), kappa=float(meta['head_kappa']),
                    routing_power=float(meta.get('routing_power', 1.)))
        if 'head.probability' in tensors:
            head['probability'] = tensors['head.probability'].astype(c_dtype)
        shallow = False
        counts = cls._unpack_counts(tensors, 'head.counts', c_dtype)
        if counts is not None:
            m_last, d_last = ConceptModel._count_mass_distinct(counts)
            head.update(counts=counts, mass=m_last[:, None], distinct=d_last[:, None],
                        prior=tensors['head.prior'].astype(np.float64))
            if 'head.target_sum' in tensors:
                head['target_sum'] = tensors['head.target_sum'].astype(np.float64)
                head['embeddings'] = np.asarray(enc.target_embeddings, np.float64)
                head['semantic_weight'] = float(meta.get('semantic_weight', 1.))
            parts = []
            for i in range(int(meta.get('shallow', 0) or 0)):
                part = cls._unpack_counts(tensors, f'head.shallow.{i}.counts', c_dtype)
                if part is None:
                    parts = []
                    break
                mp, dp = ConceptModel._count_mass_distinct(part)
                parts.append(dict(counts=part, mass=mp[:, None], distinct=dp[:, None]))
            if parts:
                head['shallow'] = parts
                head['graph'] = bool(meta.get('graph_head', True))
                shallow = True
        if 'evidence' in meta:
            alpha = np.asarray(meta['evidence'], np.float64)
            if ('counts' not in head or alpha.shape != (1 + len(head.get('shallow', ())),)
                    or not np.isfinite(alpha).all() or np.any(np.abs(alpha) > 1.)):
                raise ValueError('Contributi dei livelli non validi.')
            head['evidence'] = alpha.tolist()
        cond_meta = meta.get('conditional')
        if cond_meta and 'head.cond.W' in tensors:
            w_arr = tensors['head.cond.W'].astype(np.float32)
            mu_arr = tensors['head.cond.mu_x'].astype(np.float32)
            b_arr = (tensors['head.cond.b'].astype(np.float32) if 'head.cond.b' in tensors
                     else np.einsum('kd,kdl->kl', mu_arr, w_arr))
            b_proj = (tensors['head.cond.B'].astype(np.float32) if 'head.cond.B' in tensors
                      else (cm.projection.get('B_cond') if (getattr(cm, 'projection', None)
                            and cm.projection.get('B_cond') is not None
                            and cm.projection['B_cond'].shape[1] == w_arr.shape[1]) else None))
            head['conditional'] = dict(
                level=int(cond_meta['level']), label=None, B=b_proj,
                W=w_arr, mu_x=mu_arr, b=b_arr,
                mu_work=(tensors['head.cond.mu_work'].astype(np.float32)
                         if 'head.cond.mu_work' in tensors else None),
                basis=np.asarray(enc.target_embeddings, np.float32),
                lam=float(cond_meta.get('lam', 0.)), beta=float(cond_meta['beta']),
                transport=bool(cond_meta.get('transport', False)), powers=cond_meta.get('powers'),
            )
            if (fmt == CHECKPOINT_FORMAT
                    or (fmt in (PERSPECTIVE_FORMAT, *disc_formats) and 'innovation_strength' in meta)):
                strength = meta['innovation_strength']
                if (b_proj is None or not isinstance(strength, (int, float))
                        or not math.isfinite(strength) or strength <= 0):
                    raise ValueError('Peso della componente residua non valido.')
                d, r = b_proj.shape
                residual = dict(strength=strength)
                for key, shape in [('mean', (d,)), ('transform', (d, d-r)), ('basis', (obj.vocabulary, d-r))]:
                    arr = tensors.get('head.innovation.' + key)
                    if arr is None or arr.shape != shape or not np.isfinite(arr).all():
                        raise ValueError('Coordinate residue del checkpoint non valide.')
                    residual[key] = arr.astype(np.float32, copy=False)
                head['conditional']['innovation'] = residual
        if fmt == PERSPECTIVE_FORMAT or (fmt in disc_formats and meta.get('perspectives')):
            p_meta = meta['perspectives']
            loaded_specs = []
            loaded_items = []
            for p_idx, item_m in enumerate(p_meta['items']):
                prefix = f'persp.{p_idx}'
                if f'{prefix}.cols' not in tensors or f'{prefix}.W' not in tensors or f'{prefix}.centroids' not in tensors:
                    raise ValueError('Tensori delle prospettive concettuali mancanti nel checkpoint.')
                c_arr = tensors[f'{prefix}.centroids'].astype(np.float32)
                c_norm = (0.5 * np.einsum('ij,ij->i', c_arr, c_arr)).astype(np.float32)
                par_list = [tensors[f'{prefix}.parent.{pl_i}'].astype(np.int32)
                            for pl_i in range(int(item_m['n_parents']))]
                cnt_list = [cls._unpack_counts(tensors, f'{prefix}.counts.{cl_i}', c_dtype)
                            for cl_i in range(int(item_m['n_counts']))]
                if any(c is None for c in cnt_list):
                    raise ValueError('Conteggi delle prospettive concettuali incompleti nel checkpoint.')
                loaded_specs.append(dict(
                    cols=tensors[f'{prefix}.cols'].astype(np.int32),
                    W=tensors[f'{prefix}.W'].astype(np.float32),
                    mean=tensors[f'{prefix}.mean'].astype(np.float32),
                    std=tensors[f'{prefix}.std'].astype(np.float32),
                    centroids=c_arr,
                    c_norm=c_norm,
                    parents=par_list,
                    widths=[int(w) for w in item_m['widths']],
                    d_full=len(obj._names),
                ))
                loaded_items.append(dict(
                    index=p_idx,
                    alpha=float(item_m['alpha']),
                    kappa=float(item_m['kappa']),
                    temp=float(item_m['temp']),
                    counts=cnt_list,
                    stats=perspectives.layer_stats(cnt_list),
                ))
            cm.perspectives = loaded_specs
            head['perspectives'] = dict(
                s_base=float(p_meta['s_base']),
                s_prior=float(p_meta['s_prior']),
                items=loaded_items,
            )
        if fmt in disc_formats:
            d_meta = meta['discriminative']
            d_v = int(d_meta['vocab'])
            d_dim = int(d_meta['d'])
            d_k = int(d_meta['k_lags'])
            d_horiz = tuple(int(h) for h in (d_meta.get('horizons') or ()))
            d_sal_horiz = tuple(int(h) for h in (d_meta.get('sal_horizons') or ()))
            d_sal_tau = float(d_meta.get('sal_tau', 0.50))
            d_swiglu = bool(d_meta.get('use_swiglu', False))
            d_state_layers = int(d_meta.get('state_layers', 0) or 0)
            d_num = int(d_meta.get('d_num', 0))
            d_H = int(d_meta['H'])
            d_kc = int(d_meta.get('k_concepts', 0))
            if d_k != obj._symbolic_width or d_num not in (enc.memory_tail_width, enc.pair_width):
                raise ValueError('Colonne del lettore incompatibili con la codifica.')
            n_tr = len(d_horiz) + len(d_sal_horiz)
            d_skip_lags = int(d_meta.get('skip_lags', 0) or 0)
            d_skip_traces = int(d_meta.get('skip_traces', 0) or 0)
            if d_state_layers > 0:
                if d_skip_lags < 0 or d_skip_lags > d_k or d_skip_traces < 0 or d_skip_traces > n_tr:
                    raise ValueError('Parametri skip della testa discriminativa non validi.')
                D_u = (1 + d_skip_lags + d_skip_traces) * d_dim + d_num
            else:
                D_u = (d_k + n_tr) * d_dim + d_num
            if d_v != obj.vocabulary or D_u <= 0:
                raise ValueError('Dimensioni della testa discriminativa incompatibili con il checkpoint.')
            expected = {
                'E': (d_v, d_dim),
                'b': (d_v,),
                'W_lin': (D_u, d_dim),
                'W1': (D_u, d_H),
                'b1': (d_H,),
                'W2': (d_H, d_dim),
                'gamma': (d_dim,),
            }
            if d_state_layers > 0:
                expected['ln_f'] = (d_dim,)
            if d_swiglu:
                expected['Wv'] = (D_u, d_H)
                expected['bv'] = (d_H,)
            if d_meta.get('has_concept'):
                expected['G'] = (d_kc, d_H)
                expected['B_concept'] = (d_kc, d_dim)
            loaded_disc = dict(
                vocab=d_v, d=d_dim, eos=int(d_meta.get('eos', obj.eos)),
                k_lags=d_k, horizons=d_horiz, sal_horizons=d_sal_horiz,
                sal_tau=d_sal_tau, use_swiglu=d_swiglu,
                state_layers=d_state_layers,
                state_heads=int(d_meta.get('state_heads', 0) or 0),
                win_size=int(d_meta.get('win_size', 0) or 0),
                conv_k=int(d_meta.get('conv_k', 0) or 0),
                emb_scale=float(d_meta.get('emb_scale', 1.0)),
                skip_lags=d_skip_lags,
                skip_traces=d_skip_traces,
                d_num=d_num,
                k_concepts=d_kc, concept_level=int(d_meta.get('concept_level', -1)),
                H=d_H, num_scale=float(d_meta.get('num_scale', 1.0)),
                s_prior=float(d_meta['s_prior']), s_graph=float(d_meta['s_graph']),
                s_disc=float(d_meta['s_disc']), Wv=None, bv=None, G=None, B_concept=None,
            )
            for key, shp in expected.items():
                arr = tensors.get(f'disc.{key}')
                if arr is None or tuple(arr.shape) != shp or not np.isfinite(arr).all():
                    raise ValueError(f'Tensore discriminativo disc.{key} mancante o non valido.')
                loaded_disc[key] = arr.astype(np.float32, copy=False)
            if d_state_layers > 0:
                sb_meta = d_meta.get('state_block_meta')
                if not isinstance(sb_meta, list) or len(sb_meta) != d_state_layers:
                    raise ValueError('Metadati dei blocchi di stato ibridi mancanti o non validi.')
                loaded_blocks = []
                for li, bm in enumerate(sb_meta):
                    bd = int(bm['d'])
                    bnh = int(bm['n_heads'])
                    bhw = int(bm['h_win'])
                    bhr = bnh - bhw
                    bws = int(bm['win_size'])
                    bck = int(bm['conv_k'])
                    bhf = int(bm['H_ffn'])
                    if bd != d_dim or bnh <= 0 or bd % bnh != 0 or bhw < 0 or bhr < 0 or bws <= 0 or bck <= 0 or bhf <= 0:
                        raise ValueError('Dimensioni del blocco di stato ibrido non valide.')
                    blk_exp = {
                        'ln1': (bd,),
                        'conv_w': (bck, bd),
                        'conv_b': (bd,),
                        'Wqkvg': (bd, 4 * bd),
                        'Wo': (bd, bd),
                        'ln2': (bd,),
                        'W1': (bd, bhf),
                        'Wv': (bd, bhf),
                        'W2': (bhf, bd),
                    }
                    if bhr > 0:
                        blk_exp['Wab'] = (bd, 2 * bhr)
                        blk_exp['bab'] = (2 * bhr,)
                    if bhw > 0:
                        blk_exp['alibi_slopes'] = (bhw,)
                    blk_w = dict(d=bd, n_heads=bnh, h_win=bhw, win_size=bws, conv_k=bck, H_ffn=bhf)
                    for pk, pshp in blk_exp.items():
                        arr = tensors.get(f'disc.sb.{li}.{pk}')
                        if arr is None or tuple(arr.shape) != pshp or not np.isfinite(arr).all():
                            raise ValueError(f'Tensore blocco ibrido disc.sb.{li}.{pk} mancante o non valido.')
                        blk_w[pk] = arr.astype(np.float32, copy=False)
                    loaded_blocks.append(blk_w)
                loaded_disc['state_blocks'] = loaded_blocks
            if d_meta.get('role_weights') is not None:
                alpha = np.asarray(d_meta['role_weights'], np.float64)
                if (not d_k or not n_tr or alpha.shape != (n_tr,)
                        or not np.isfinite(alpha).all() or np.any(np.abs(alpha) > 1.)):
                    raise ValueError('Contributi delle coordinate non validi.')
                loaded_disc['role_weights'] = alpha.tolist()
            head['discriminative'] = loaded_disc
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
        if (shallow and head.get('shallow') and cm._graph_levels()) or ('probability' not in head and 'counts' in head):
            head['probability'] = cm._prepare_reading(head)
        elif not (shallow and head.get('shallow') and cm._graph_levels()):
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
        names = sorted(tensors.keys())
        header, ordered, offset = {}, [], 0
        little = struct.pack('<H', 1) == struct.pack('=H', 1)
        for name in names:
            arr = np.ascontiguousarray(tensors[name])
            st_dt = np_to_st.get(arr.dtype.newbyteorder('='))
            if st_dt is None:
                arr = np.ascontiguousarray(arr, dtype=np.float64)
                st_dt = 'F64'
            if arr.dtype.byteorder == '>' or (arr.dtype.byteorder == '=' and not little):
                arr = arr.astype(arr.dtype.newbyteorder('<'))
            nbytes = int(arr.nbytes)
            end = offset + nbytes
            header[name] = {'dtype': st_dt, 'shape': list(arr.shape), 'data_offsets': [offset, end]}
            ordered.append(arr)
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
            for arr in ordered:
                if arr.nbytes:
                    stream.write(memoryview(arr).cast('B'))

    @staticmethod
    def _load_safetensors_native(path):
        import struct
        st_to_np = {
            'U8': '<u1', 'I8': '<i1', 'U16': '<u2', 'I16': '<i2', 'I32': '<i4', 'I64': '<i8',
            'U32': '<u4', 'U64': '<u8', 'F32': '<f4', 'F64': '<f8', 'BOOL': '|b1',
        }
        out = {}
        with open(path, 'rb') as stream:
            n_hdr = struct.unpack('<Q', stream.read(8))[0]
            header = json.loads(stream.read(n_hdr).decode('utf-8'))
            base_off = 8 + int(n_hdr)
            items = [(info['data_offsets'][0], name, info) for name, info in header.items() if name != '__metadata__']
            items.sort(key=lambda item: item[0])
            for beg, name, info in items:
                end = info['data_offsets'][1]
                dt = np.dtype(st_to_np[info['dtype']])
                count = (end - beg) // dt.itemsize
                stream.seek(base_off + beg)
                out[name] = np.fromfile(stream, dtype=dt, count=count).reshape(info['shape'])
        return out


def save_fit_state(path, state):
    """Persist chunked fit state atomically so an interrupted training run resumes cleanly."""
    import pickle
    from pathlib import Path
    target = Path(path)
    tmp = target.with_name(f'{target.name}.tmp')
    with open(tmp, 'wb') as stream:
        pickle.dump(state, stream, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(target)
    gc.collect()


def load_fit_state(path):
    import pickle
    with open(path, 'rb') as stream:
        return pickle.load(stream)


def train_tabular_next_token(sequences, vocabulary, embed_dim=32, max_rows=None,
                             progress=None, calibration_sequences=None, space_sequences=None,
                             resume=None, checkpoint=None, checkpoint_rows=0, decode=None, answers=None,
                             **options):
    """Train the unified ACAN 15.0 tabular next-token model on a corpus: text is only a causal table."""
    options = dict(options)
    model = TabularNextTokenModel(
        vocabulary, embed_dim=embed_dim, eos=int(options.pop('eos', 0)),
        decode=decode, answers=answers, **options,
    )
    return model.fit(sequences, max_rows=max_rows, progress=progress,
                     calibration_sequences=calibration_sequences, space_sequences=space_sequences,
                     resume=resume, checkpoint=checkpoint, checkpoint_rows=checkpoint_rows)
