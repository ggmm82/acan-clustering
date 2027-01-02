"""Causal numeric columns for the shared graph. ConceptBank is for legacy checkpoints.

Lexical contrasts, ordered second moments and traces use fixed-size state.
The size of the relation matrix is quadratic in the key dimension, independent
of the number of symbols read.
"""
from dataclasses import dataclass
import math
import re

import numpy as np
from scipy.signal import lfilter


_WORD_RE = re.compile(r'^[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ\'\-]{1,}$')


def whole_word_mask(vocabulary, decode=None, eos=0):
    """Boolean mask selecting clean whole-word tokens (excluding BPE fragments and control markers).

    When ``decode`` is not provided (e.g. synthetic integer vocabularies), all non-EOS tokens
    are valid. When a tokenizer ``decode`` callback is supplied, only standalone word tokens
    (starting a word or clean alphabetic tokens of length >= 2 without replacement chars) qualify
    for the informative-symbol columns.
    """
    V = int(vocabulary)
    mask = np.ones(V, dtype=bool)
    if 0 <= int(eos) < V:
        mask[int(eos)] = False
    if decode is None:
        return mask
    for v in range(V):
        if v == int(eos):
            continue
        try:
            raw = decode([v])
        except Exception:
            mask[v] = False
            continue
        if not isinstance(raw, str) or '\ufffd' in raw or '\x00' in raw or '\x02' in raw:
            mask[v] = False
            continue
        stripped = raw.strip()
        if not stripped or len(stripped) < 2 or not _WORD_RE.match(stripped):
            mask[v] = False
    return mask


@dataclass(frozen=True)
class ConceptBank:
    """Autonomous multi-concept causal state bank discovered by CP on dictionary profiles.

    Each qualifying lexical concept ``s in {0, ..., S-1}`` owns a dedicated orthogonal block of
    columns ``offsets[s]:offsets[s+1]`` storing the intra-concept contrast vector of its active
    member(s). Updating ONLY the winning concept slot on each token guarantees ZERO cross-concept
    decay across arbitrary intervening text (300,000+ filler tokens or chat turn markers).
    """
    slot_of: np.ndarray      # (V,) int32, -1 if not mapped to a bank slot
    offsets: np.ndarray      # (S + 1,) int32, cumulative column offsets; width = offsets[-1]
    codes: np.ndarray        # (V, d_max) float32, intra-concept contrast coordinates
    alpha: float = 0.90

    def __post_init__(self):
        slot_of = np.asarray(self.slot_of, dtype=np.int32)
        offsets = np.asarray(self.offsets, dtype=np.int32)
        codes = np.asarray(self.codes, dtype=np.float32)
        object.__setattr__(self, 'slot_of', slot_of)
        object.__setattr__(self, 'offsets', offsets)
        object.__setattr__(self, 'codes', codes)
        object.__setattr__(self, 'alpha', float(self.alpha))
        if (slot_of.ndim != 1 or offsets.ndim != 1 or len(offsets) < 2
                or codes.ndim != 2 or codes.shape[0] != len(slot_of)
                or int(offsets[0]) != 0 or np.any(np.diff(offsets) <= 0)
                or int(np.diff(offsets).max()) > codes.shape[1]
                or not np.isfinite(codes).all()
                or not (0.0 < self.alpha <= 1.0)):
            raise ValueError('Parametri della banca multi-concetto non validi.')
        n_slots = len(offsets) - 1
        if len(slot_of) and (int(slot_of.min()) < -1 or int(slot_of.max()) >= n_slots):
            raise ValueError('Indici di slot della banca multi-concetto fuori intervallo.')

    @property
    def n_slots(self):
        return int(len(self.offsets) - 1)

    @property
    def width(self):
        return int(self.offsets[-1])

    def slot_members(self, slot_idx):
        return np.flatnonzero(self.slot_of == int(slot_idx))

    def arrays(self):
        return {
            'enc.bank.slot_of': np.ascontiguousarray(self.slot_of, np.int32),
            'enc.bank.offsets': np.ascontiguousarray(self.offsets, np.int32),
            'enc.bank.codes': np.ascontiguousarray(self.codes, np.float32),
            'enc.bank.alpha': np.asarray([self.alpha], np.float64),
        }

    @classmethod
    def from_arrays(cls, tensors):
        if 'enc.bank.slot_of' not in tensors:
            return None
        try:
            alpha = float(tensors['enc.bank.alpha'].ravel()[0]) if 'enc.bank.alpha' in tensors else 0.90
            return cls(
                slot_of=tensors['enc.bank.slot_of'],
                offsets=tensors['enc.bank.offsets'],
                codes=tensors['enc.bank.codes'],
                alpha=alpha,
            )
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError('Parametri della banca multi-concetto non validi.') from exc


def _helmert_simplex(m):
    """Exact centered unit-norm regular simplex in R^{m x (m-1)}."""
    if m <= 1:
        return np.zeros((m, 0), dtype=np.float32)
    h = np.zeros((m, m - 1), dtype=np.float64)
    for j in range(m - 1):
        scale = 1.0 / np.sqrt((j + 1) * (j + 2))
        h[:j + 1, j] = scale
        h[j + 1, j] = -(j + 1) * scale
    nrm = np.linalg.norm(h, axis=1, keepdims=True)
    return (h / np.maximum(nrm, 1e-12)).astype(np.float32)


def cohesive_concept_partition(layer, profiles, counts, min_cos=0.90, leaf_cos=0.35):
    """Top-down cohesive CP partition across all levels of a dictionary ``ConceptModel``.

    Walks from coarse to fine: freezes a CP concept early only when all of its observed
    members are tightly aligned (``min cos >= min_cos``); otherwise descends to finer
    CP levels. At the finest level, retains each cluster's coherent core (``>= 2`` members
    with positive cosine alignment) and marks scattered boilerplate / singletons as ``-1``.
    """
    prof = np.asarray(profiles, dtype=np.float64)
    V = len(prof)
    obs = np.asarray(counts, dtype=np.float64).reshape(-1) > 0
    assigned = np.full(V, -1, dtype=np.int32)
    if V < 2 or not obs.any():
        return assigned
    nrms = np.linalg.norm(prof, axis=1, keepdims=True)
    Pn = np.where(nrms > 1e-8, prof / np.maximum(nrms, 1e-8), 0.0)
    mems = [m.astype(np.float32) for m in layer._level_memberships(prof)]
    owners = [m.argmax(axis=1) for m in mems]
    next_id = 0
    for li, ow in enumerate(owners):
        is_last = (li == len(owners) - 1)
        rem = np.flatnonzero(obs & (assigned < 0))
        if not len(rem):
            break
        for c in np.unique(ow[rem]):
            idx = rem[ow[rem] == c]
            if len(idx) < 2:
                continue
            mean_v = Pn[idx].mean(axis=0)
            nrm = float(np.linalg.norm(mean_v))
            if nrm <= 1e-8:
                continue
            cos = Pn[idx] @ (mean_v / nrm)
            if float(cos.min()) >= float(min_cos):
                assigned[idx] = next_id
                next_id += 1
            elif is_last:
                c_mean = float(cos.mean())
                c_std = float(cos.std())
                thr = max(float(leaf_cos), 0.80 if c_mean >= 0.85 else (c_mean - c_std))
                core = idx[cos >= thr]
                if len(core) >= 2:
                    mean_c = Pn[core].mean(axis=0)
                    nc = float(np.linalg.norm(mean_c))
                    if nc > 1e-8 and float((Pn[core] @ (mean_c / nc)).mean()) >= float(leaf_cos):
                        assigned[core] = next_id
                        next_id += 1
    return assigned


def fit_concept_bank(parent, residuals, target_embeddings, counts, salience, eos=0,
                     max_slots=16, max_width=64, alpha=0.90, valid_mask=None):
    """Build an autonomous ConceptBank from CP-discovered cohesive dictionary concepts.

    Rank cohesive groups by salience, cardinality and mass. Use an exact simplex
    where it fits, otherwise combine semantic and categorical projections.
    """
    parent = np.asarray(parent, dtype=np.int64).reshape(-1)
    V = len(parent)
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    sal = (np.asarray(salience, dtype=np.float64).reshape(-1)
           if salience is not None else np.ones(V, dtype=np.float64))
    res = np.asarray(residuals, dtype=np.float64)
    tgt = np.asarray(target_embeddings, dtype=np.float64)
    if V < 4 or res.shape[0] != V or tgt.shape[0] != V:
        return None
    observed = (counts > 0) & (parent >= 0) & (np.arange(V) != int(eos))
    if valid_mask is not None and len(valid_mask) == V:
        observed = observed & np.asarray(valid_mask, dtype=bool)
    if int(observed.sum()) < 2:
        return None

    candidates = []
    for k in np.unique(parent[observed]):
        members = np.flatnonzero(observed & (parent == k))
        if len(members) < 2:
            continue
        mean_sal = float(sal[members].mean())
        if mean_sal < 0.12:
            continue
        feat = np.hstack((res[members], tgt[members, :min(tgt.shape[1], res.shape[1])]))
        centered = feat - feat.mean(axis=0, keepdims=True)
        size_bonus = math.sqrt(float(len(members))) * (1.0 if len(members) >= 3 else 0.35)
        mass_bonus = math.log1p(float(np.sum(counts[members] * sal[members])))
        score = (mean_sal ** 3) * size_bonus * mass_bonus
        candidates.append((score, int(k), members, centered))
    if not candidates:
        return None

    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen = candidates[:max(1, int(max_slots))]
    # Keep top-ranked (highest-salience semantic) slots first so slot tensor products cover them!
    n_slots = len(chosen)
    per_slot_cap = max(2, min(8, int(max_width) // max(n_slots, 1)))

    slot_of = np.full(V, -1, dtype=np.int32)
    dims = [min(len(members) - 1, per_slot_cap) for _, _, members, _ in chosen]
    used = sum(dims)
    while used < int(max_width):
        grew = False
        for si, (_, _, members, _) in enumerate(chosen):
            cap_i = min(len(members) - 1, 16, res.shape[1] + tgt.shape[1])
            if dims[si] < cap_i and used < int(max_width):
                dims[si] += 1
                used += 1
                grew = True
        if not grew:
            break

    d_max = max(dims)
    codes = np.zeros((V, d_max), dtype=np.float32)
    offsets = np.zeros(n_slots + 1, dtype=np.int32)
    for si, (_, _, members, centered) in enumerate(chosen):
        dim_s = int(dims[si])
        offsets[si + 1] = offsets[si] + dim_s
        slot_of[members] = si
        if len(members) <= dim_s + 1:
            codes[members, :dim_s] = _helmert_simplex(len(members))
        else:
            u_m, s_m, _ = np.linalg.svd(centered, full_matrices=False)
            take = min(dim_s, u_m.shape[1])
            proj = u_m[:, :take] * np.sqrt(np.maximum(s_m[:take], 1e-8))[None, :]
            for j in range(take):
                col = proj[:, j]
                if col[int(np.argmax(np.abs(col)))] < 0:
                    proj[:, j] = -col
            nrm = np.linalg.norm(proj, axis=1, keepdims=True)
            proj = np.where(nrm > 1e-8, proj / np.maximum(nrm, 1e-8), 0.0)
            # Project centred categorical contrasts independently of semantic rank.
            contrast = np.random.default_rng(si).standard_normal(proj.shape)
            contrast -= contrast.mean(axis=0, keepdims=True)
            contrast /= np.maximum(np.linalg.norm(contrast, axis=1, keepdims=True), 1e-8)
            proj += contrast
            proj /= np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), 1e-8)
            codes[members, :take] = proj.astype(np.float32)
    if 0 <= int(eos) < V:
        slot_of[int(eos)] = -1
        codes[int(eos)] = 0.0
    return ConceptBank(slot_of=slot_of, offsets=offsets, codes=codes, alpha=alpha)


def slot_product_width(bank, max_slots=6, max_dim=4):
    """Exact column width of raw pairwise slot tensor products s_a (x) s_b."""
    if bank is None or bank.n_slots < 2:
        return 0
    n_s = min(int(bank.n_slots), int(max_slots))
    dims = [min(int(bank.offsets[i + 1] - bank.offsets[i]), int(max_dim)) for i in range(n_s)]
    return sum(dims[i] * dims[j] for i in range(n_s) for j in range(i + 1, n_s))


def slot_tensor_products(bank_rows, bank, max_slots=6, max_dim=4):
    """Raw unstandardized pairwise outer products s_a (x) s_b of top ConceptBank slots.

    MUST be evaluated on raw (unstandardized) ConceptBank rows so inactive slots remain exact
    0.0 and never leak spurious non-zero cross-products.
    """
    n = len(bank_rows)
    w = slot_product_width(bank, max_slots=max_slots, max_dim=max_dim)
    if w <= 0 or n == 0:
        return np.zeros((n, max(w, 0)), dtype=np.float32)
    n_s = min(int(bank.n_slots), int(max_slots))
    offs = bank.offsets
    vecs = [bank_rows[:, int(offs[i]):min(int(offs[i + 1]), int(offs[i]) + int(max_dim))]
            for i in range(n_s)]
    parts = []
    for i in range(n_s):
        va = vecs[i]
        if va.shape[1] == 0:
            continue
        for j in range(i + 1, n_s):
            vb = vecs[j]
            if vb.shape[1] == 0:
                continue
            parts.append((va[:, :, None] * vb[:, None, :]).reshape(n, -1))
    return np.hstack(parts).astype(np.float32, copy=False)


def symbol_keys(informative, width, seed):
    """Project symbol indicators, without clustering or selecting a subset of types."""
    active = np.flatnonzero(informative)
    if not len(active):
        return None
    keys = np.zeros((len(informative), min(width, len(active))), dtype=np.float32)
    if len(active) <= width:
        keys[active, np.arange(len(active))] = 1
    else:
        z = np.random.default_rng(seed).standard_normal((len(active), width))
        z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        keys[active] = z
    return keys


def bank_binding_keys(bank, d_key, active_slots=None, seed=0):
    """Reconstruct the projected keys of a legacy partial fit."""
    if bank is None:
        return None
    d_key = max(1, int(d_key))
    V = len(bank.slot_of)
    if active_slots is None:
        slots = list(range(bank.n_slots))
    else:
        slots = [int(s) for s in active_slots if 0 <= int(s) < bank.n_slots]
    if not slots:
        return None
    total_w = sum(int(bank.offsets[s + 1] - bank.offsets[s]) for s in slots)
    if total_w <= d_key:
        out_d = max(1, total_w)
        K = np.zeros((V, out_d), dtype=np.float32)
        pos = 0
        for s in slots:
            dim_s = int(bank.offsets[s + 1] - bank.offsets[s])
            members = np.flatnonzero(bank.slot_of == s)
            K[members, pos:pos + dim_s] = bank.codes[members, :dim_s]
            pos += dim_s
        return K if np.any(K) else None

    rng = np.random.default_rng(int(seed))
    K = np.zeros((V, d_key), dtype=np.float32)
    for s in slots:
        members = np.flatnonzero(bank.slot_of == s)
        m = len(members)
        if m < 2:
            continue
        if m <= d_key:
            H = _helmert_simplex(m)
            Q, _ = np.linalg.qr(rng.standard_normal((d_key, m - 1)))
            vecs = (H @ Q.T).astype(np.float32)
        else:
            dim_s = int(bank.offsets[s + 1] - bank.offsets[s])
            vecs = rng.standard_normal((m, d_key)).astype(np.float32)
            vecs -= vecs.mean(axis=0, keepdims=True)
            vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
            if dim_s > 0:
                Q_b, _ = np.linalg.qr(rng.standard_normal((d_key, min(dim_s, d_key))))
                sem = bank.codes[members, :Q_b.shape[1]] @ Q_b.T
                vecs = 0.7 * vecs + 0.3 * sem.astype(np.float32)
                vecs -= vecs.mean(axis=0, keepdims=True)
                vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
        K[members] = vecs
    return K if np.any(K) else None


def concept_bank_rows(ids, bank, state=None, eos=0):
    """Advance the ConceptBank causally over ``ids`` in O(T * d_slot) with zero cross-concept decay."""
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    n = len(ids)
    w_tot = bank.width
    n_slots = bank.n_slots
    if state is None:
        num = np.zeros(w_tot, dtype=np.float64)
        den = np.zeros(n_slots, dtype=np.float64)
    else:
        num = np.asarray(state[0], dtype=np.float64).copy()
        den = np.asarray(state[1], dtype=np.float64).copy()
    if n == 0:
        return np.zeros((0, w_tot), dtype=np.float32), (num, den)

    alpha = float(bank.alpha)
    floor = 1e-6
    slots = bank.slot_of[ids]
    valid = ids != int(eos)
    offsets = bank.offsets
    codes = bank.codes

    if n == 1:
        s = int(slots[0])
        if valid[0] and s >= 0:
            o0, o1 = int(offsets[s]), int(offsets[s + 1])
            dim_s = o1 - o0
            num[o0:o1] = (1.0 - alpha) * num[o0:o1] + alpha * codes[int(ids[0]), :dim_s].astype(np.float64)
            den[s] = (1.0 - alpha) * den[s] + alpha
        row = np.empty(w_tot, dtype=np.float32)
        for s_i in range(n_slots):
            o0, o1 = int(offsets[s_i]), int(offsets[s_i + 1])
            row[o0:o1] = (num[o0:o1] / max(den[s_i], floor)).astype(np.float32)
        return row.reshape(1, w_tot), (num, den)

    out = np.empty((n, w_tot), dtype=np.float32)
    arange_n = np.arange(n, dtype=np.int64)
    for s_i in range(n_slots):
        o0, o1 = int(offsets[s_i]), int(offsets[s_i + 1])
        dim_s = o1 - o0
        idx = np.flatnonzero((slots == s_i) & valid)
        if not len(idx):
            vec = (num[o0:o1] / max(den[s_i], floor)).astype(np.float32)
            out[:, o0:o1] = vec[None, :]
            continue
        vals = codes[ids[idx], :dim_s].astype(np.float64)
        init_n = num[o0:o1].reshape(1, dim_s)
        init_d = np.array([[den[s_i]]], dtype=np.float64)
        num_inc, _ = lfilter([alpha], [1.0, alpha - 1.0], vals, axis=0, zi=(1.0 - alpha) * init_n)
        den_inc, _ = lfilter([alpha], [1.0, alpha - 1.0], np.ones((len(idx), 1), dtype=np.float64),
                             axis=0, zi=(1.0 - alpha) * init_d)
        num_all = np.vstack((init_n, num_inc))
        den_all = np.vstack((init_d, den_inc))
        vecs = (num_all / np.maximum(den_all, floor)).astype(np.float32)
        pos_map = np.searchsorted(idx, arange_n, side='right')
        out[:, o0:o1] = vecs[pos_map]
        num[o0:o1] = num_inc[-1]
        den[s_i] = float(den_inc[-1, 0])
    return out, (num, den)


def relation_rows(z, attributes, state=None):
    """Ordered second moment of concept contrasts with exact frozen readout across filler tokens."""
    z64 = np.asarray(z, dtype=np.float64)
    attr64 = z64 if attributes is z else np.asarray(attributes, dtype=np.float64)
    n, d = z64.shape
    width = attr64.shape[1]
    if state is None:
        past = np.zeros(d, dtype=np.float64)
        moment = np.zeros((d, width), dtype=np.float64)
        trace = np.zeros(width, dtype=np.float64)
    else:
        past = np.asarray(state[0], dtype=np.float64).copy()
        moment = np.asarray(state[1], dtype=np.float64).copy()
        trace = np.asarray(state[2], dtype=np.float64).copy()
    if n == 0:
        return np.zeros((0, width), dtype=np.float32), (past, moment, trace)

    decay = 1.0 - 1.0 / 8.0
    if n == 1:
        row = z64[0]
        if float(np.dot(row, row)) > 1e-24:
            resp = row @ moment
            rn = float(np.linalg.norm(resp))
            if rn > 1e-8:
                trace = resp / max(1.0, rn)
        moment = moment + np.outer(past, attr64[0])
        past = decay * past + row
        return trace.astype(np.float32).reshape(1, width), (past, moment, trace)

    bound = max(1, (4 << 20) // max(8 * d * width, 1))
    result = np.empty((n, width), dtype=np.float32)
    for start in range(0, n, bound):
        stop = min(start + bound, n)
        rows = z64[start:stop]
        t_len = len(rows)
        hist, _ = lfilter([1.0], [1.0, -decay], rows, axis=0, zi=(decay * past)[None, :])
        # Decay the prefix at every position. Only nonzero attributes
        # change the second moment, and only nonzero keys need a read.
        active = np.flatnonzero(np.einsum('ij,ij->i', rows, rows) > 1e-24)
        attrs = attr64[start:stop]
        updates = np.flatnonzero(np.any(attrs, axis=1))
        if len(updates):
            previous = np.vstack((past, hist[:-1]))[updates]
            # Contiguous time axis for the cumulative sum. Slice zero is
            # the incoming moment, before the first update in this block.
            products = np.empty((d, width, len(updates) + 1), dtype=np.float64)
            products[:, :, 0] = moment
            np.einsum('ij,ik->jki', previous, attrs[updates], out=products[:, :, 1:])
            np.cumsum(products, axis=2, out=products)
            if len(active):
                before = np.searchsorted(updates, active, side='left')
                resp = np.einsum('ij,ijk->ik', rows[active], products.transpose(2, 0, 1)[before])
            moment = products[:, :, -1].copy()
        elif len(active):
            resp = rows[active] @ moment
        if len(active):
            rn = np.linalg.norm(resp, axis=1)
            mask = rn > 1e-8
            if mask.any():
                vals = resp[mask] / np.maximum(1.0, rn[mask, None])
                all_vals = np.vstack((trace[None, :], vals))
                pos_map = np.searchsorted(active[mask], np.arange(t_len), side='right')
                result[start:stop] = all_vals[pos_map]
                trace = vals[-1].copy()
            else:
                result[start:stop] = trace
        else:
            result[start:stop] = trace
        past = hist[-1].copy()
    return result, (past, moment, trace)


def salience_threshold(salience, counts=None, eos=0):
    """Data-driven content-word threshold (weighted median salience excluding EOS)."""
    sal = np.asarray(salience, dtype=np.float64).reshape(-1)
    if len(sal) <= 2:
        return 0.0
    valid = np.ones(len(sal), dtype=bool)
    if 0 <= int(eos) < len(valid):
        valid[int(eos)] = False
    if counts is not None and len(counts) == len(sal):
        c = np.asarray(counts, dtype=np.float64).reshape(-1)
        valid &= c > 0
        if valid.any():
            idx = np.flatnonzero(valid)
            order = np.argsort(sal[idx])
            s_ord = sal[idx[order]]
            w_ord = np.cumsum(c[idx[order]])
            mid = 0.55 * float(w_ord[-1])
            pos = int(np.searchsorted(w_ord, mid))
            return float(s_ord[min(pos, len(s_ord) - 1)])
    vals = sal[valid]
    return float(np.percentile(vals, 50)) if len(vals) else 0.0


def salient_trace_rows(ids, embeddings, salience, threshold, horizons=(4, 16), state=None, eos=0):
    """Salient-only frozen content traces: update ONLY on high-salience tokens, freeze on fillers.

    Each horizon ``h`` maintains an exponential moving average of ``embeddings[w_t]`` updated
    exclusively when ``salience[w_t] >= threshold`` (and ``w_t != eos``), so content concepts
    (e.g. a country, subject, or topic mentioned in a question) never wash out across articles,
    prepositions, punctuation, or dialogue markers. Exact bulk/cursor parity at every token.
    """
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    n = len(ids)
    d = int(embeddings.shape[1])
    h_tuple = tuple(int(h) for h in horizons)
    n_h = len(h_tuple)
    if state is None:
        nums = [np.zeros(d, dtype=np.float64) for _ in range(n_h)]
        dens = [0.0 for _ in range(n_h)]
    else:
        nums = [np.asarray(v, dtype=np.float64).copy() for v in state[0]]
        dens = [float(v) for v in state[1]]
    if n == 0 or n_h == 0:
        return np.zeros((n, n_h * d), dtype=np.float32), (nums, dens)

    # A rare type can outweigh a very common one by more than 10^6.
    # Only the empty trace should need a floor when normalizing these weights.
    floor = np.finfo(np.float64).tiny
    thr = float(threshold)
    sal_ids = salience[ids]
    valid = (ids != int(eos)) & (sal_ids >= thr)

    if n == 1:
        tok = int(ids[0])
        if valid[0]:
            w = float(sal_ids[0])
            emb = embeddings[tok].astype(np.float64)
            for hi, h in enumerate(h_tuple):
                alpha = 1.0 / float(h)
                nums[hi] = (1.0 - alpha) * nums[hi] + alpha * (w * emb)
                dens[hi] = (1.0 - alpha) * dens[hi] + alpha * w
        row = np.concatenate([
            (nums[hi] / max(dens[hi], floor)).astype(np.float32) for hi in range(n_h)
        ])
        return row.reshape(1, n_h * d), (nums, dens)

    idx = np.flatnonzero(valid)
    arange_n = np.arange(n, dtype=np.int64)
    out = np.empty((n, n_h * d), dtype=np.float32)
    if not len(idx):
        for hi in range(n_h):
            vec = (nums[hi] / max(dens[hi], floor)).astype(np.float32)
            out[:, hi * d:(hi + 1) * d] = vec[None, :]
        return out, (nums, dens)

    w_vals = sal_ids[idx].astype(np.float64)[:, None]
    emb_vals = embeddings[ids[idx]].astype(np.float64) * w_vals
    pos_map = np.searchsorted(idx, arange_n, side='right')
    for hi, h in enumerate(h_tuple):
        alpha = 1.0 / float(h)
        init_n = nums[hi].reshape(1, d)
        init_d = np.array([[dens[hi]]], dtype=np.float64)
        num_inc, _ = lfilter([alpha], [1.0, alpha - 1.0], emb_vals, axis=0, zi=(1.0 - alpha) * init_n)
        den_inc, _ = lfilter([alpha], [1.0, alpha - 1.0], w_vals, axis=0, zi=(1.0 - alpha) * init_d)
        num_all = np.vstack((init_n, num_inc))
        den_all = np.vstack((init_d, den_inc))
        vecs = (num_all / np.maximum(den_all, floor)).astype(np.float32)
        out[:, hi * d:(hi + 1) * d] = vecs[pos_map]
        nums[hi] = num_inc[-1]
        dens[hi] = float(den_inc[-1, 0])
    return out, (nums, dens)


def informative_symbols(windows, mass, eos, valid_mask):
    """Mean conditional surprisal given a neighbour on either side, on training profiles only."""
    n = len(mass)
    pairs = windows[:, 0].astype(np.int64) * n + windows[:, 1]
    keys, counts = np.unique(pairs, return_counts=True)
    current, previous = divmod(keys, n)
    # Profile sampling guarantees representation of rare symbols. Restore
    # their population weights before estimating either conditional entropy.
    support = np.bincount(current, weights=counts, minlength=n)
    counts = counts * (mass / np.maximum(support, 1))[current]
    keep = np.ones(n, dtype=bool)
    for symbol, neighbour in ((current, previous), (previous, current)):
        freq = np.bincount(neighbour, weights=counts, minlength=n)
        cost = counts * np.log(freq[neighbour] / counts)
        total = np.bincount(symbol, weights=cost, minlength=n)
        support = np.bincount(symbol, weights=counts, minlength=n)
        score = total / np.maximum(support, 1)
        keep &= score > total.sum() / max(1, support.sum())
    keep[eos] = False
    return keep if valid_mask is None else keep & valid_mask
