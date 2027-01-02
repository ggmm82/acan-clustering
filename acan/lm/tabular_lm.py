"""Causal text rows for the shared tabular ConceptModel.

New fits use only graph readings. Earlier checkpoints retain their original
columns and reading operators for generation and continuation.
"""
import gc
import json
import math

import numpy as np
import pandas as pd

from acan.core import composition, discriminative, innovation, perspectives
from acan.core.concepts import ConceptModel, Encoder
from .tabular_text import (
    CausalTabularTextEncoder,
    build_pmi_semantic_space,
    token_salience_gates,
    profile_events,
)

STAT_KEYS = ('C', 'Cm', 'U', 'Q', 'PV', 'PP', 'PG')
PREVIOUS_FORMAT = 'acan-unified-tabular-concept-model/v4'
COORDINATE_FORMAT = 'acan-unified-tabular-concept-model/v5'
CALIBRATED_FORMAT = 'acan-unified-tabular-concept-model/v6'
CHECKPOINT_FORMAT = 'acan-unified-tabular-concept-model/v7'
PERSPECTIVE_FORMAT = 'acan-unified-tabular-concept-model/v8'
DISCRIMINATIVE_FORMAT = 'acan-unified-tabular-concept-model/v9'
BANK_FORMAT = 'acan-unified-tabular-concept-model/v10'
PURE_CONCEPT_FORMAT = 'acan-unified-tabular-concept-model/v11'


class TrainingPaused(Exception):
    """Stop at a reported boundary after saving the current numeric table state."""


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
        csum = np.cumsum(probs[order])
        keep_n = int(np.searchsorted(csum, p_cut, side='left')) + 1
        keep_n = max(1, min(keep_n, len(probs)))
        keep_idx = order[:keep_n]
        sub_p = probs[keep_idx]
        sub_p = sub_p / max(float(sub_p.sum()), 1e-300)
        gen = np.random.default_rng(int(seed)) if rng is None else rng
        return int(keep_idx[int(gen.choice(len(keep_idx), p=sub_p))])
    gen = np.random.default_rng(int(seed)) if rng is None else rng
    return int(gen.choice(len(probs), p=probs))


class _CausalTableCursor:
    """Causal cursor: the codec advances a row with bounded state, the tabular model reads p(w_{t+1} | X_t)."""

    def __init__(self, model, ids=()):
        self.model = model
        self.encoder = model.causal_encoder
        self.state = self.encoder.initial_state() if self.encoder is not None else None
        self.snap = None
        disc_head = model._active_disc_head()
        if disc_head is not None and int(disc_head.get('k_lags', 0)) > 0:
            self.disc_E = disc_head['E']
            self.disc_state = discriminative.initial_trace_state(
                int(disc_head['d']),
                horizons=tuple(disc_head.get('horizons') or ()),
                k_lags=int(disc_head['k_lags']),
            )
        else:
            self.disc_E = None
            self.disc_state = None
        self.disc_sym = None
        if self.disc_state is None and self.encoder is not None:
            ids = np.asarray(ids, np.int64).reshape(-1)
            for _ in self.encoder.blocks(ids[:-1], state=self.state):
                pass
            ids = ids[-1:]
        for token in ids:
            self.observe(int(token), remember=True)

    def observe(self, token, remember=True):
        tok = int(token)
        self.snap, self.state = self.encoder.step_views(self.state, tok, record=remember)
        if self.disc_state is not None:
            lags, traces, self.disc_state = discriminative.step_symbolic_state(
                self.disc_state, tok, self.disc_E, self.encoder.salience, eos=self.encoder.eos,
            )
            self.disc_sym = dict(
                lags=lags.reshape(1, -1),
                traces=[tr.reshape(1, -1) for tr in traces],
                salience=self.encoder.salience,
            )

    def distribution(self):
        return self.model.distribution_row(self.encoder.compact_row_from_snap(self.snap), sym_ctx=self.disc_sym)


class TabularNextTokenModel:
    """Unified ACAN 15.0 pure-concept model: ``ConceptModel`` applied directly to the causal table of text."""

    EMA_HORIZONS = (8, 64, 512)
    SALIENT_HORIZONS = (4, 16)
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
                    if room < 1:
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

            def documents():
                for doc in source():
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
        bank = None
        relation_keys = content_weights = None
        if codec == 'profiles' and len(sample):
            # A decoder is for display. It must not change the learned columns
            # or silently remove digits, subwords or non-Latin symbols.
            active = composition.informative_symbols(events[0], mass, self.eos, None)
            relation_keys = composition.symbol_keys(active, width=32, seed=self.seed)
            if relation_keys is not None:
                # Give each active type the same aggregate weight on training data.
                content_weights = np.zeros(self.vocabulary, np.float32)
                content_weights[active] = 1. / mass[active]
                content_weights /= content_weights.max()
        elif codec == 'concepts' and len(sample):
            # Reconstruct the frozen columns only for historical partial fits.
            if e_x is None:
                # An externally supplied basis also uses the same profile map.
                e_x = e_far = CausalTabularTextEncoder(self.vocabulary, e_y).context_embeddings
            profiles = np.hstack((e_x, e_y[:, :e_x.shape[1]]))
            size = min(2048, len(sample))
            obs_ids = np.flatnonzero(mass > 0)
            if len(obs_ids) >= 2:
                # Stratified sampling ensures rare high-salience semantic clusters are well represented.
                w_m = np.sqrt(mass.astype(np.float64))
                w_m /= max(float(w_m.sum()), 1e-12)
                ids = np.random.default_rng(self.seed).choice(self.vocabulary, size, p=w_m)
                training = profiles[ids]
                layer = ConceptModel(max_concepts=min(48, max(16, len(obs_ids) // 2)),
                                     covariance=False, seed=self.seed, restarts=1)
                layer.fit(training, encoder=Encoder().fit_chunks([training]))
                t_coords, r_coords = layer.concept_coordinates(profiles, e_far, mass)
                coordinates = np.hstack((t_coords, r_coords))
                part = composition.cohesive_concept_partition(layer, profiles, mass)
                valid_mask = composition.whole_word_mask(self.vocabulary, self.decode, eos=self.eos)
                bank = composition.fit_concept_bank(
                    part, r_coords, e_y, mass, sal, eos=self.eos,
                    max_slots=16, max_width=64, valid_mask=valid_mask,
                )
                if bank is not None:
                    relation_keys = composition.bank_binding_keys(bank, 32, seed=self.seed)
        sal_thr = composition.salience_threshold(sal, mass, eos=self.eos) if compose else 0.0
        sal_horizons = self.SALIENT_HORIZONS if compose else ()
        local_order = (5 if self.vocabulary <= 512 else 4) if compose else 3
        inc_prods = bool(compose and self.vocabulary <= 512 and bank is not None and bank.n_slots >= 3)
        self.causal_encoder = CausalTabularTextEncoder(
            self.vocabulary,
            target_embeddings=e_y,
            context_embeddings=e_x,
            far_embeddings=e_far,
            salience=sal, coordinates=coordinates,
            ema_horizons=self.EMA_HORIZONS,
            max_local_order=local_order,
            eos=self.eos,
            bank=bank, contextual=codec == 'profiles',
            relation_keys=relation_keys, content_weights=content_weights,
            salient_horizons=sal_horizons,
            salience_thr=sal_thr,
            include_slot_products=inc_prods,
        )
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

    def _doc_symbolic_lags(self, ids, positions=None, k_lags=None):
        """Strictly causal lag matrix S in {-1, 0..V-1}^{P x k_lags} resetting strictly after eos."""
        k_l = int(self.SYMBOLIC_LAGS if k_lags is None else k_lags)
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        t_len = len(ids)
        if not t_len:
            return np.zeros((0, k_l), dtype=np.int32), np.zeros(0, dtype=bool)
        lags = np.full((t_len, k_l), -1, dtype=np.int32)
        starts = np.zeros(t_len, dtype=bool)
        starts[0] = True
        cuts = np.flatnonzero(ids == self.eos) + 1
        cuts = cuts[cuts < t_len]
        if len(cuts):
            starts[cuts] = True
        bounds = np.r_[0, cuts, t_len]
        for a, b in zip(bounds[:-1], bounds[1:]):
            a, b = int(a), int(b)
            seg = ids[a:b]
            n_seg = b - a
            for lag in range(k_l):
                if n_seg > lag:
                    lags[a + lag:b, lag] = seg[:n_seg - lag].astype(np.int32)
        if positions is not None:
            pos = np.asarray(positions, dtype=np.int64)
            return lags[pos], starts[pos]
        return lags, starts

    def _doc_sym_ctx(self, ids, positions=None):
        """Build exact inference sym_ctx (lags + traces over current learned E) for a document."""
        disc_head = self._active_disc_head()
        if disc_head is None or int(disc_head.get('k_lags', 0)) <= 0 or self.causal_encoder is None:
            return None
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        if not len(ids):
            return None
        k_l = int(disc_head['k_lags'])
        horizons = tuple(disc_head.get('horizons') or ())
        lags, traces, _ = discriminative.extract_symbolic_block(
            ids, disc_head['E'], self.causal_encoder.salience,
            horizons=horizons, k_lags=k_l, eos=self.eos,
        )
        if positions is not None:
            pos = np.asarray(positions, dtype=np.int64)
            lags = lags[pos]
            traces = [arr[pos] for arr in traces]
        return dict(lags=lags, traces=traces, salience=self.causal_encoder.salience)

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
            doc_lags = doc_starts = None
            if with_symbolic:
                doc_lags, doc_starts = self._doc_symbolic_lags(ids[:-1])
            for start, views in self.causal_encoder.blocks(ids[:-1], min(8192, self.chunk_rows)):
                stop = start + len(views['local_x'])
                if stop <= offset:
                    continue
                first = max(offset, start)
                positions = None if first == start else np.arange(first - start, stop - start)
                mat = self.causal_encoder.compact_features_from_views(views, positions)
                mats.append(mat)
                targets.append(ids[first + 1:stop + 1])
                if with_symbolic:
                    lags_parts.append(doc_lags[first:stop])
                    starts_parts.append(doc_starts[first:stop])
                pending += len(mat)
                if pending >= self.chunk_rows:
                    block = np.vstack(mats)
                    if with_targets and with_symbolic:
                        sym = dict(lags=np.vstack(lags_parts), doc_starts=np.concatenate(starts_parts),
                                   salience=self.causal_encoder.salience)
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
                           salience=self.causal_encoder.salience)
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
        for seq in self._trim_causal_sequences(list(() if sequences is None else sequences), max_rows):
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
        model = learned if learned is not None else ConceptModel(
            max_concepts=self.max_concepts, seed=self.seed, covariance=self.covariance,
            memory_budget=self.memory_budget, **self.concept_options,
        )
        model.report = progress
        if resume and resume.get('encoder') is not None:
            model.encoder = resume['encoder']
        use_disc = bool(
            getattr(model, 'discriminative', False)
            or (resume and isinstance(resume.get('model'), dict)
                and isinstance(resume['model'].get('outcome'), dict)
                and resume['model']['outcome'].get('disc') is not None)
        )
        if progress is not None:
            progress(dict(phase='scale', rows=0, total=0, predictor_columns=enc.width,
                          columns=enc.width + enc.target_dim, dim=int(enc.target_dim),
                          horizons=self._horizons(enc), pure_concepts=not use_disc,
                          bank_slots=enc.bank.n_slots if enc.bank is not None else 0))
        calibration = self._collect_calibration(
            validation, limit=4096, distributed=codec == 'profiles', with_symbolic=use_disc,
        )
        held = calibration[:2]
        held_sym = calibration[2] if use_disc else None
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
                     + int(enc.far_embeddings.nbytes) + int(enc.salience.nbytes) + enc.coordinates.nbytes
                     + (int(enc.content_weights.nbytes) if enc.content_weights is not None else 0)
                     + (int(enc.relation_keys.nbytes) if enc.relation_keys is not None else 0)
                     + (sum(int(a.nbytes) for a in enc.bank.arrays().values()) if enc.bank is not None else 0))
            enc_p = (int(enc.target_embeddings.size) + int(enc.context_embeddings.size)
                     + int(enc.far_embeddings.size) + enc.coordinates.size
                     + (int(enc.content_weights.size) if enc.content_weights is not None else 0)
                     + (int(enc.relation_keys.size) if enc.relation_keys is not None else 0)
                     + (sum(int(a.size) for a in enc.bank.arrays().values()) if enc.bank is not None else 0))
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
                for attr in ('E', 'b', 'W_lin', 'W1', 'b1', 'W2', 'gamma', 'G', 'B_concept'):
                    arr = getattr(disc_m, attr, None)
                    if arr is not None:
                        lv_b += int(arr.nbytes)
                        lv_p += int(arr.size)
            return enc_b + lv_b, enc_p + lv_p

        def learn_progress(event):
            if progress is None:
                return
            if getattr(model, 'perspectives', None):
                event['perspectives'] = self._view_summary(model.perspectives, getattr(model, '_live_head', None))
            lv_key = tuple(event.get('levels') or ())
            ev_rows = int(event.get('rows', 0) or 0)
            if lv_key:
                try:
                    m_bytes, m_params = _live_footprint()
                    event['model_bytes'] = m_bytes
                    event['parameters'] = m_params
                except Exception:
                    pass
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

            def publish(update):
                try:
                    progress(update)
                except TrainingPaused:
                    # The core reports a completed chunk *before* its periodic
                    # checkpoint. Persist it now, including all view counts.
                    if checkpoint is not None and event.get('phase') == 'learn' and lv_key:
                        save_phase('learn', model._state())
                    raise

            publish(event)
            if need_answers:
                answered['rows'] = ev_rows
                status_ev = {k: v for k, v in event.items() if k not in ('live_nll', 'graph')}
                status_ev['label'] = 'risposte di prova'
                publish(status_ev)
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
        v_groups = enc.perspective_view_groups() if enc.salient_horizons else None
        c_budgets = enc.conditional_view_budgets() if v_groups else None
        try:
            model.fit_chunks(
                lambda skip=0: self._numeric_batches(source(), with_targets=True, skip=skip, with_symbolic=use_disc),
                labels=(),
                progress=learn_progress,
                resume=resume, checkpoint=save_phase if checkpoint else None, checkpoint_rows=checkpoint_rows,
                calibration=held[0], review_rows=self.REVIEW_ROWS, outcome=self.vocabulary,
                calibration_outcome=held[1], embeddings=enc.target_embeddings,
                scale_rows=self.scale_rows,
                live_head_rows=(self.ANSWERS_ROWS if self.answers is not None else 0),
                calibration_symbolic=held_sym, salience=enc.salience,
                view_groups=v_groups, cond_budgets=c_budgets,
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
                    val_item = (held[0], held[1], held_sym) if held_sym is not None else (held[0], held[1])
                    model.finish_outcome('y', categories, [val_item],
                                         embeddings=self.causal_encoder.target_embeddings)
                else:
                    model.fit_observed_target('y', categories, self._numeric_batches(source(), with_targets=True),
                                              [held], hierarchical=True,
                                              embeddings=self.causal_encoder.target_embeddings,
                                              progress=head_progress, every_rows=self.HEAD_ROWS,
                                              total=int(getattr(model, 'rows', 0) or 0))
            else:
                model.select_target_kappa('y', [held])
            # A calibrated weight of zero does not erase the observations needed
            # to recalibrate this view when another corpus is appended.
            model._perspective_counts = [st['counts'] for st in
                                         ((getattr(model, 'outcome', None) or {}).get('perspectives') or ())]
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

        Preserves the frozen text coordinate system (including symbol weights, relation keys,
        and salient traces), all discovered graph levels and sufficient statistics, exact sparse
        CSR category counts, orthogonal perspective counts, and closed-form conditional shrinkage
        prior, while starting the next corpus stream from row 0 so progress and pause/resume stay exact.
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

        # Restore exact additive CSR perspective counts + fresh online leaf moment buffers.
        persp_states = None
        p_specs = getattr(cm, 'perspectives', None) or []
        p_head = head.get('perspectives')
        if p_specs:
            item_by_idx = {int(it['index']): it for it in ((p_head or {}).get('items') or ())}
            persp_states = perspectives.init_counts(p_specs, self.vocabulary)
            saved = vars(cm).pop('_perspective_counts', ())
            for pi, st in enumerate(persp_states):
                it = item_by_idx.get(pi)
                matrices = saved[pi] if pi < len(saved) else (it or {}).get('counts')
                if matrices and len(matrices) == len(st['counts']):
                    st['counts'] = list(matrices)

        # Re-initialize additive conditional moments (inheriting prior_W when shapes align).
        cond_state = None
        cond_head = head.get('conditional')
        cond_basis_use = (np.asarray(cond_head['basis'], dtype=np.float32)
                          if (cond_head is not None and cond_head.get('basis') is not None)
                          else enc.target_embeddings)
        if cond_head is not None and cond_head.get('persp_index') is not None:
            cond_state = cm._init_cond_stats(cond_basis_use, label=None)
            if (cond_state is not None and cond_head.get('W') is not None
                    and tuple(cond_head['W'].shape) == (int(cond_state['k']), int(cond_state['d']), int(cond_state['L']))):
                cond_state['prior_W'] = np.asarray(cond_head['W'], dtype=np.float32).copy()
                cond_state['prior_map'] = np.arange(int(cond_state['k']), dtype=np.int64)
        else:
            cond_lv = int(cond_head['level']) if (cond_head is not None and 0 <= int(cond_head['level']) < len(levels)) else (len(levels) - 1)
            cond_k = int(len(levels[cond_lv]['mass']))
            b_d = (int(cm.projection['B_cond'].shape[1])
                   if (getattr(cm, 'projection', None) and cm.projection.get('B_cond') is not None) else d_full)
            if cm._cond_max_concepts(b_d, int(cond_basis_use.shape[1])) >= cond_k:
                cond_state = cm._init_cond_stats(cond_basis_use, label=None, level=cond_lv, k=cond_k)
                if (cond_state is not None and cond_head is not None and cond_head.get('W') is not None
                        and tuple(cond_head['W'].shape) == (cond_k, int(cond_state['d']), int(cond_state['L']))):
                    cond_state['prior_W'] = np.asarray(cond_head['W'], dtype=np.float32).copy()
                    cond_state['prior_map'] = np.arange(cond_k, dtype=np.int64)

        # Re-initialize innovation moments for the new corpus stream.
        innov_state = (innovation.allocate(cm.projection.get('B_cond'), self.vocabulary, cm._memory_budget_bytes())
                       if (getattr(cm, 'projection', None) is not None and cm.projection.get('B_cond') is not None)
                       else None)

        # Preserve legacy discriminative operator ONLY if the loaded checkpoint actually had one.
        disc_obj = None
        disc_lv = -1
        dh = head.get('discriminative')
        if dh is not None:
            prior_counts = cm._count_col_sums(counts_list[0]).astype(np.float64)
            prior_prob = (prior_counts + 0.5) / (prior_counts.sum() + 0.5 * self.vocabulary)
            disc_lv = int(dh.get('concept_level', -1))
            k_c = int(dh.get('k_concepts', 0)) if (0 <= disc_lv < len(levels) and len(levels[disc_lv]['mass']) == int(dh.get('k_concepts', 0))) else 0
            if k_c == 0:
                disc_lv = -1
            disc_obj = discriminative.ConceptExponentialFamily(
                int(dh['vocab']),
                int(dh['d']),
                k_lags=int(dh['k_lags']),
                horizons=tuple(int(h) for h in (dh.get('horizons') or ())),
                d_num=int(dh.get('d_num', 0)),
                k_concepts=k_c,
                concept_level=disc_lv,
                h_dim=int(dh['H']),
                init_E=dh['E'],
                init_b=dh['b'],
                prior=prior_prob,
                salience=enc.salience,
                lr=4e-3,
                k_neg=384,
                seed=self.seed,
            )
            disc_obj.W_lin[...] = np.asarray(dh['W_lin'], dtype=np.float32)
            disc_obj.W1[...] = np.asarray(dh['W1'], dtype=np.float32)
            disc_obj.b1[...] = np.asarray(dh['b1'], dtype=np.float32)
            disc_obj.W2[...] = np.asarray(dh['W2'], dtype=np.float32)
            disc_obj.gamma[...] = np.asarray(dh['gamma'], dtype=np.float32)
            if k_c > 0 and dh.get('G') is not None and dh.get('B_concept') is not None:
                disc_obj.G[...] = np.asarray(dh['G'], dtype=np.float32)
                disc_obj.B_concept[...] = np.asarray(dh['B_concept'], dtype=np.float32)
            disc_obj.rows_seen = int(prev_rows)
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
        full_sym = self._doc_sym_ctx(ids[:max_p])
        for start, views in self.causal_encoder.blocks(ids[:max_p]):
            lo, hi = np.searchsorted(ordered, [start + 1, start + len(views['local_x']) + 1])
            for i in range(lo, hi, 2048):
                idx = order[i:min(i + 2048, hi)]
                block = pos[idx]
                rows = self.causal_encoder.compact_features_from_views(views, block - start - 1)
                sym_b = ConceptModel._slice_sym_ctx(full_sym, block - 1) if full_sym is not None else None
                out[idx] = self.model.observed_logp(rows, 'y', ids[block], sym_ctx=sym_b)
        return out

    def score_documents(self, sequences):
        """Share probability tiles between documents while keeping prefixes separate."""
        disc_head = self._active_disc_head()
        use_sym = disc_head is not None and int(disc_head.get('k_lags', 0)) > 0
        if use_sym:
            for rows, y, sym in self._numeric_batches(sequences, with_targets=True, with_symbolic=True):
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
        symbolic = self._active_disc_head() is not None
        for doc, count in zip(documents, counts):
            take = max(1, int(round(int(limit) * count / total)))
            positions = np.unique(np.linspace(1, len(doc) - 1, min(take, count)).round().astype(np.int64))
            frames.append(self._numeric_rows(doc, positions=positions - 1))
            targets.append(doc[positions])
            if symbolic:
                arr_d = np.asarray(doc, dtype=np.int64)[:-1]
                dl, _ = self._doc_symbolic_lags(arr_d, positions - 1)
                lags_l.append(dl)
                src_docs.append((arr_d, positions - 1))
        sym = dict(lags=np.vstack(lags_l), source_docs=src_docs,
                   salience=self.causal_encoder.salience, eos=self.eos) if symbolic else None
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

    def generate(self, prompt, count=None, *, steps=None, stop=(), temperature=0.0, seed=0,
                 cursor=None, evidence=None, top_p=1.0):
        """Decode tokens directly from the model's pure-concept predictive distribution."""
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
            token = _draw_token(dist, temperature=temp, rng=rng, top_p=top_p)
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
    def _horizons(enc):
        horizons = ([f'lag_0..{enc.max_local_order - 1}'] if enc else []) \
            + ([f'ema_{h}' for h in enc.ema_horizons] if enc else []) + ['prefisso_intero']
        if enc is not None and getattr(enc, 'salient_horizons', ()):
            horizons.append('tracce_salienti')
        if enc is not None and getattr(enc, 'relation_keys', None) is not None:
            horizons.append('relazioni')
            if enc.contextual:
                horizons.append('simboli_informativi')
        if enc is not None and getattr(enc, 'bank', None) is not None:
            horizons.append(f'banca_concetti({enc.bank.n_slots})')
        if enc is not None and enc.include_slot_products:
            horizons.append('interazioni')
        return horizons

    @staticmethod
    def _view_summary(specs, head):
        weights = {int(it['index']): float(it['alpha'])
                   for it in ((head or {}).get('perspectives') or {}).get('items', ())}
        route = ((head or {}).get('conditional') or {}).get('persp_index')
        return [dict(name=sp.get('name') or f'vista_{i}', leaves=int(sp['widths'][-1]),
                     alpha=weights.get(i, 0.) if head else None, conditional=i == route)
                for i, sp in enumerate(specs)]

    def describe(self, decode=None):
        """Telemetry of the pure-concept tabular ``ConceptModel`` on the causal table, for the UI and checkpoints."""
        levels = list(getattr(self.model, 'levels', None) or ()) if self.model is not None else []
        c_list = [int(lv.get('concepts', 0)) for lv in levels]
        if not c_list and self.model is not None:
            c_list = [int(len(self.model.statistics.get('C', ())))]
        used = [float(lv.get('in_use', lv.get('concepts', 0))) for lv in levels]
        gates = [round(self._entropic_gate(lv.get('mass', ())), 4) for lv in levels]
        enc = self.causal_encoder
        horizons = self._horizons(enc)
        pred_cols = int(enc.width) if enc else 0
        target_dim = int(enc.target_dim) if enc else 0
        space = int(self.vocabulary * ((target_dim + 2 * enc.context_dim + enc.coordinates.shape[1]) if enc else 0))
        if enc is not None and enc.relation_keys is not None:
            space += enc.relation_keys.size
        if enc is not None and enc.content_weights is not None:
            space += enc.content_weights.size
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
        p_specs = list(getattr(self.model, 'perspectives', None) or ()) if self.model is not None else []
        persp_summary = self._view_summary(p_specs, head)
        disc = head.get('discriminative') if head else None
        disc_concepts = 0
        disc_level = -1
        if disc is not None and float(disc.get('s_disc', 0.)) > 0.:
            disc_concepts = int(disc.get('k_concepts', 0) or 0)
            disc_level = int(disc.get('concept_level', -1))
            for key in ('E', 'b', 'W_lin', 'W1', 'b1', 'W2', 'gamma', 'G', 'B_concept'):
                if disc.get(key) is not None:
                    head_params += int(np.asarray(disc[key]).size)
        elif self.model is not None and isinstance(getattr(self.model, 'outcome', None), dict):
            live_disc = self.model.outcome.get('disc')
            if live_disc is not None:
                disc_concepts = int(getattr(live_disc, 'k_concepts', 0) or 0)
                disc_level = int(self.model.outcome.get('disc_level', getattr(live_disc, 'concept_level', -1)))
        bank_slots = int(enc.bank.n_slots) if (enc is not None and getattr(enc, 'bank', None) is not None) else 0
        concept_params = int(sum(c_list) * 2 * pred_cols)
        return dict(
            concepts_per_level=c_list,
            concepts_used=used,
            layer_gates=gates,
            horizon_names=horizons,
            view_names=horizons,
            network_races=[],
            engine='ConceptModel',
            pure_concepts=(self._active_disc_head() is None),
            bank_slots=bank_slots,
            perspectives=persp_summary,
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
                pure_concepts=(self._active_disc_head() is None),
                bank_slots=bank_slots,
                perspectives=persp_summary,
                head_parameters=head_params,
                cond_concepts=cond_concepts,
                disc_concepts=disc_concepts,
                disc_level=disc_level,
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
            ctx_scores = (enc.context_embeddings @ mu_x0.astype(np.float32)) * np.maximum(enc.salience, np.float32(0.15))
            if 0 <= self.eos < len(ctx_scores):
                ctx_scores = ctx_scores.copy()
                ctx_scores[self.eos] = -np.inf
            enters = [self._decode_token_label(int(i), decode) for i in np.argsort(-ctx_scores)[:k_words]]
        else:
            enters = []
        head = self.model.observed_targets.get('y')
        fol_ids = np.zeros(0, np.int64)
        row = None
        prior_vec = None
        if head is not None:
            prior_vec = np.asarray(head.get('prior'), dtype=np.float64).ravel() if head.get('prior') is not None else None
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
        if row is not None and float(row.max()) > 0.0:
            if 0 <= self.eos < len(row):
                row[self.eos] = -1.0
            # Distinctive lift-weighted score highlights topical words instead of generic stop-words.
            score_row = row / np.sqrt(prior_vec + 1e-3) if (prior_vec is not None and len(prior_vec) == len(row)) else row
            fol_ids = np.argsort(-score_row)[:k_words]
            fol_ids = fol_ids[row[fol_ids] > 0.0]
        follows = [self._decode_token_label(int(i), decode) for i in fol_ids]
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
        """A connected sample of the pure-concept graph, including autonomous ConceptBank slots."""
        lvs = list(getattr(self.model, 'levels', None) or ())
        if not lvs or self.causal_encoder is None:
            return {}
        self.model._flush_outcome_counts()
        per_layer = max(6, min(8, int(top) // len(lvs)))
        chosen, carried = self._graph_sample(lvs, per_layer)
        nodes, edges = [], []
        # These are input columns, not graph vertices. No parent edge was fitted.
        bank = self.causal_encoder.bank
        groups = []
        if bank is not None:
            for si in range(bank.n_slots):
                members = bank.slot_members(si)
                order = members[np.argsort(-self.causal_encoder.salience[members])[:5]]
                groups.append(dict(slot=si, member_count=len(members),
                                   examples=[self._decode_token_label(t, decode) for t in order]))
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
                    id=f'L{layer}_C{k}', group=1, layer=layer, concept=k, kind='concept',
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
        return dict(nodes=nodes, edges=edges, shown=len(nodes), total=total,
                    bank_slots=len(groups), bank=groups)

    @staticmethod
    def _token_evidence(prob, token):
        """Keep only the actual prediction and its three leading alternatives."""
        return float(prob[token]), [(int(i), float(prob[i])) for i in np.argsort(-prob)[:3]]

    def explain(self, prompt_ids, produced_ids, decode, *, evidence=None):
        """Trace each generated token through the pure-concept graph, bank slots, and perspectives."""
        if self.causal_encoder is None or self.model is None:
            return None
        prompt_list = [int(t) for t in prompt_ids]
        produced = [int(t) for t in produced_ids]
        if not prompt_list or not produced:
            return None
        full = np.asarray(prompt_list + produced, np.int64)
        words = [str(decode([int(t)])) for t in full]
        enc = self.causal_encoder
        positions = np.arange(len(prompt_list)-1, len(full)-1)
        rows = enc.features_document(full, positions)
        transformed = self.model.encoder.transform(rows)
        memberships = self.model.assignments(rows)
        info = self.graph(top=64, decode=decode)
        names = {n['id']: f"{', '.join((n.get('enters') or ())[:2])} → {', '.join((n.get('follows') or ())[:2])}"
                 for n in (info.get('nodes') or ())}
        head = self.model.observed_targets.get('y') or getattr(self.model, '_live_head', None) or {}
        prior = np.asarray(head.get('prior', np.ones(self.vocabulary))).reshape(-1)
        levels = list(getattr(self.model, 'levels', None) or ())
        layer = int(levels[-1].get('depth', len(levels) or 1)) if levels else 1
        bank = getattr(enc, 'bank', None)
        p_head = head.get('perspectives') or {}
        p_specs = getattr(self.model, 'perspectives', None) or []
        p_items = []
        routes = []
        for it in p_head.get('items', ()):
            sp = p_specs[int(it['index'])]
            p_items.append(dict(name=sp.get('name') or f"vista_{it['index']}", alpha=float(it['alpha'])))
            routes.append(perspectives.route_topk(sp, transformed[0], temp=it['temp']))
        last = {}
        start = 0
        steps = []
        for step_idx in range(len(produced)):
            pos = len(prompt_list) + step_idx
            src = pos - 1
            token = int(full[pos])
            t = memberships[step_idx]
            if evidence is None:
                prob = self.distribution_row(rows[step_idx], sym_ctx=self._doc_sym_ctx(full[:pos], [src]))
                p_tok, leaders = self._token_evidence(prob, token)
            else:
                p_tok, leaders = evidence[step_idx]
            lit = []
            for k in np.argsort(-t)[:4]:
                if t[k] <= 0.:
                    break
                cid = f'L{layer}_C{k}'
                if cid not in names:
                    ent, fol = self._concept_token_labels(max(len(levels)-1, 0), int(k), decode)
                    names[cid] = f"{', '.join(ent[:2])} → {', '.join(fol[:2])}"
                lit.append(dict(id=cid, membership=float(t[k])))
            says = [(str(decode([ti])), value) for ti, value in leaders]
            reference = float(prior[token]) if token < len(prior) else 1e-300
            effect = float(math.log(max(p_tok, 1e-300)) - math.log(max(reference, 1e-300)))
            if bank is not None:
                for j in range(start, src+1):
                    if j and full[j-1] == self.eos:
                        last.clear()
                    slot = int(bank.slot_of[full[j]])
                    if slot >= 0:
                        last[slot] = j
                start = src+1
            views = []
            for item, (ids, weights) in zip(p_items, routes):
                best = int(np.argmax(weights[step_idx]))
                views.append(dict(item, concept=int(ids[step_idx, best]),
                                  membership=float(weights[step_idx, best])))
            steps.append(dict(
                position=pos, token=token, word=words[pos], logp=float(math.log(max(p_tok, 1e-300))),
                levels=[dict(level=layer, says=says, effect=effect, lit=lit)],
                active_slots=[dict(slot=k, word=words[j].strip(), position=j) for k, j in last.items()],
                perspectives=views,
            ))
        return dict(words=words, prompt_length=len(prompt_list), steps=steps, names=names,
                    pure_concepts=self._active_disc_head() is None, perspectives=p_items,
                    concept_reading=True)

    # ---- persistence --------------------------------------------------------------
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
        if enc.bank is not None:
            tensors.update(enc.bank.arrays())
        if enc.relation_keys is not None:
            tensors['enc.relation_keys'] = np.ascontiguousarray(enc.relation_keys, np.float32)
        if enc.content_weights is not None:
            tensors['enc.content_weights'] = np.ascontiguousarray(enc.content_weights, np.float32)
        meta.update(salient_horizons=list(enc.salient_horizons), salience_thr=float(enc.salience_thr),
                    include_slot_products=bool(enc.include_slot_products),
                    bank_slots=enc.bank.n_slots if enc.bank is not None else 0)
        if enc.concept_dim:
            tensors['enc.coordinates'] = np.ascontiguousarray(enc.coordinates, np.float32)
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
                                       powers=cond.get('powers'), persp_index=cond.get('persp_index'),
                                       persp_level=cond.get('persp_level'))
            if not np.array_equal(cond['basis'], enc.target_embeddings):
                tensors['head.cond.basis'] = np.ascontiguousarray(cond['basis'], np.float32)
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
        if p_specs_all:
            persp_head = persp_head or {}
            active = {int(item['index']): item for item in persp_head.get('items', ())}
            saved = getattr(cm, '_perspective_counts', ())
            p_meta_items = []
            for save_idx, spec in enumerate(p_specs_all):
                item = active.get(save_idx, {})
                prefix = f'persp.{save_idx}'
                tensors[f'{prefix}.cols'] = np.ascontiguousarray(spec['cols'], np.int32)
                tensors[f'{prefix}.W'] = np.ascontiguousarray(spec['W'], np.float32)
                tensors[f'{prefix}.mean'] = np.ascontiguousarray(spec['mean'], np.float32)
                tensors[f'{prefix}.std'] = np.ascontiguousarray(spec['std'], np.float32)
                tensors[f'{prefix}.centroids'] = np.ascontiguousarray(spec['centroids'], np.float32)
                for pl_i, par_arr in enumerate(spec.get('parents') or ()):
                    tensors[f'{prefix}.parent.{pl_i}'] = np.ascontiguousarray(par_arr, np.int32)
                counts_list = item.get('counts') or (saved[save_idx] if save_idx < len(saved) else [])
                for cl_i, c_mat in enumerate(counts_list):
                    self._pack_counts(tensors, f'{prefix}.counts.{cl_i}', c_mat)
                p_meta_items.append(dict(
                    name=spec.get('name'), active=bool(item),
                    alpha=float(item.get('alpha', 0.)),
                    kappa=float(item.get('kappa', 1.)),
                    temp=float(item.get('temp', 1.)),
                    widths=[int(w) for w in spec['widths']],
                    n_parents=len(spec.get('parents') or ()),
                    n_counts=len(counts_list),
                ))
            meta['perspectives'] = dict(
                s_base=float(persp_head.get('s_base', 1.)),
                s_prior=float(persp_head.get('s_prior', 1.)),
                joint_cond=bool(persp_head.get('joint_cond')),
                s_cond=float(persp_head.get('s_cond', 0.)),
                items=p_meta_items,
            )
        disc_head = head.get('discriminative')
        if disc_head is not None and float(disc_head.get('s_disc', 0.)) > 0.:
            meta['format'] = DISCRIMINATIVE_FORMAT
            has_concept = (disc_head.get('G') is not None and disc_head.get('B_concept') is not None)
            meta['discriminative'] = dict(
                vocab=int(disc_head['vocab']),
                d=int(disc_head['d']),
                k_lags=int(disc_head['k_lags']),
                horizons=[int(h) for h in (disc_head.get('horizons') or ())],
                d_num=int(disc_head.get('d_num', 0)),
                k_concepts=int(disc_head.get('k_concepts', 0)),
                concept_level=int(disc_head.get('concept_level', -1)),
                H=int(disc_head['H']),
                num_scale=float(disc_head.get('num_scale', 1.0)),
                s_prior=float(disc_head['s_prior']),
                s_graph=float(disc_head['s_graph']),
                s_disc=float(disc_head['s_disc']),
                has_concept=bool(has_concept),
            )
            for key in ('E', 'b', 'W_lin', 'W1', 'b1', 'W2', 'gamma'):
                tensors[f'disc.{key}'] = np.ascontiguousarray(disc_head[key], np.float32)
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
                # Earlier levels only need the columns used by graph labels.
                width = None if i == len(levels)-1 else d_ctx
                tensors[f'lv.{i}.table_U'] = np.ascontiguousarray(lv['table']['U'][:, :width], np.float32)
        if 'discriminative' not in meta:
            meta['format'] = PURE_CONCEPT_FORMAT if enc.contextual else BANK_FORMAT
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
        if fmt not in (PREVIOUS_FORMAT, COORDINATE_FORMAT, CALIBRATED_FORMAT,
                       CHECKPOINT_FORMAT, PERSPECTIVE_FORMAT, DISCRIMINATIVE_FORMAT, BANK_FORMAT, PURE_CONCEPT_FORMAT):
            raise ValueError('Formato del checkpoint non supportato. Sono leggibili i formati da v4 a v11.')
        powers = (meta.get('conditional') or {}).get('powers')
        if fmt not in (PERSPECTIVE_FORMAT, DISCRIMINATIVE_FORMAT, BANK_FORMAT, PURE_CONCEPT_FORMAT):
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
            if fmt == DISCRIMINATIVE_FORMAT:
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
        contextual = fmt == PURE_CONCEPT_FORMAT
        if contextual and ('enc.coordinates' in tensors or any(k.startswith('enc.bank.') for k in tensors)):
            raise ValueError('Il checkpoint contestuale contiene gruppi lessicali incompatibili.')
        bank = composition.ConceptBank.from_arrays(tensors)
        keys = tensors.get('enc.relation_keys')
        horizons = tuple(meta.get('salient_horizons', ()))
        threshold = float(meta.get('salience_thr', 0.))
        if fmt in (BANK_FORMAT, PURE_CONCEPT_FORMAT) and (
                meta.get('discriminative') is not None or any(k.startswith('disc.') for k in tensors)):
            raise ValueError('Lettura discriminativa incompatibile con il checkpoint.')
        if (int(meta.get('bank_slots', 0)) != (bank.n_slots if bank is not None else 0)
                or (bank is not None and (len(bank.slot_of) != obj.vocabulary or keys is None
                                          or 'enc.bank.alpha' not in tensors))
                or (keys is not None and ((bank is None and not contextual) or not np.isfinite(keys).all()))
                or not math.isfinite(threshold) or any(type(h) is not int or h <= 0 for h in horizons)):
            raise ValueError('Codifica multi-concetto del checkpoint non valida.')
        enc = CausalTabularTextEncoder(
            obj.vocabulary, contextual=contextual, bank=bank, relation_keys=keys, salient_horizons=horizons,
            content_weights=tensors.get('enc.content_weights'),
            salience_thr=threshold, include_slot_products=meta.get('include_slot_products', False),
            target_embeddings=tensors['enc.target_embeddings'],
            context_embeddings=tensors['enc.context_embeddings'],
            far_embeddings=tensors.get('enc.far_embeddings', tensors['enc.context_embeddings']),
            salience=tensors['enc.salience'], coordinates=tensors.get('enc.coordinates'),
            ema_horizons=tuple(meta.get('ema_horizons') or cls.EMA_HORIZONS),
            max_local_order=int(meta.get('max_local_order', 3)),
            eos=obj.eos,
        )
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
                basis=np.asarray(tensors.get('head.cond.basis', enc.target_embeddings), np.float32),
                persp_index=cond_meta.get('persp_index'), persp_level=cond_meta.get('persp_level'),
                lam=float(cond_meta.get('lam', 0.)), beta=float(cond_meta['beta']),
                transport=bool(cond_meta.get('transport', False)), powers=cond_meta.get('powers'),
            )
            if (fmt == CHECKPOINT_FORMAT
                    or (fmt in (PERSPECTIVE_FORMAT, DISCRIMINATIVE_FORMAT, BANK_FORMAT, PURE_CONCEPT_FORMAT) and 'innovation_strength' in meta)):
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
        if meta.get('perspectives'):
            p_meta = meta['perspectives']
            loaded_specs = []
            loaded_items = []
            cm._perspective_counts = []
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
                widths = item_m['widths']
                if (not widths or widths[-1] != len(c_arr) or len(par_list) != len(widths)-1
                        or (item_m.get('active', True) and len(cnt_list) != len(widths))
                        or any(c.shape != (w, obj.vocabulary) for c, w in zip(cnt_list, widths))
                        or any(par.shape != (widths[j+1],) or np.any((par < 0) | (par >= widths[j]))
                               for j, par in enumerate(par_list))):
                    raise ValueError('Dimensioni delle prospettive non valide.')
                loaded_specs.append(dict(
                    name=item_m.get('name'),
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
                cm._perspective_counts.append(cnt_list)
                if not item_m.get('active', True):
                    continue
                loaded_items.append(dict(
                    index=p_idx,
                    alpha=float(item_m['alpha']),
                    kappa=float(item_m['kappa']),
                    temp=float(item_m['temp']),
                    counts=cnt_list,
                    stats=perspectives.layer_stats(cnt_list),
                ))
            cm.perspectives = loaded_specs
            if loaded_items:
                head['perspectives'] = dict(
                    s_base=float(p_meta['s_base']), s_prior=float(p_meta['s_prior']),
                    joint_cond=bool(p_meta.get('joint_cond')), s_cond=float(p_meta.get('s_cond', 0.)),
                    items=loaded_items,
                )
        if 'conditional' in head:
            cond = head['conditional']
            idx, depth = cond['persp_index'], cond['persp_level']
            basis = cond['basis']
            if (basis.shape != (obj.vocabulary, cond['W'].shape[-1]) or not np.isfinite(basis).all()
                    or (idx is not None and (not 0 <= idx < len(getattr(cm, 'perspectives', ()) or ())
                        or depth not in (-1, -2) or -depth > len(cm.perspectives[idx]['widths'])
                        or cm.perspectives[idx]['widths'][depth] != len(cond['W'])))):
                raise ValueError('Base o prospettiva del condizionamento non valida.')
        if fmt == DISCRIMINATIVE_FORMAT:
            d_meta = meta['discriminative']
            d_v = int(d_meta['vocab'])
            d_dim = int(d_meta['d'])
            d_k = int(d_meta['k_lags'])
            d_horiz = tuple(int(h) for h in (d_meta.get('horizons') or ()))
            d_num = int(d_meta.get('d_num', 0))
            d_H = int(d_meta['H'])
            d_kc = int(d_meta.get('k_concepts', 0))
            D_u = (d_k + len(d_horiz)) * d_dim + d_num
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
            if d_meta.get('has_concept'):
                expected['G'] = (d_kc, d_H)
                expected['B_concept'] = (d_kc, d_dim)
            loaded_disc = dict(
                vocab=d_v, d=d_dim, k_lags=d_k, horizons=d_horiz, d_num=d_num,
                k_concepts=d_kc, concept_level=int(d_meta.get('concept_level', -1)),
                H=d_H, num_scale=float(d_meta.get('num_scale', 1.0)),
                s_prior=float(d_meta['s_prior']), s_graph=float(d_meta['s_graph']),
                s_disc=float(d_meta['s_disc']), G=None, B_concept=None,
            )
            for key, shp in expected.items():
                arr = tensors.get(f'disc.{key}')
                if arr is None or tuple(arr.shape) != shp or not np.isfinite(arr).all():
                    raise ValueError(f'Tensore discriminativo disc.{key} mancante o non valido.')
                loaded_disc[key] = arr.astype(np.float32, copy=False)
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
    """Train the unified ACAN 15 tabular next-token model on a corpus: text is only a causal table."""
    options = dict(options)
    model = TabularNextTokenModel(
        vocabulary, embed_dim=embed_dim, eos=int(options.pop('eos', 0)),
        decode=decode, answers=answers, **options,
    )
    return model.fit(sequences, max_rows=max_rows, progress=progress,
                     calibration_sequences=calibration_sequences, space_sequences=space_sequences,
                     resume=resume, checkpoint=checkpoint, checkpoint_rows=checkpoint_rows)
