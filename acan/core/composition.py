"""Ordered numeric concept pairs, fitted by the ordinary tabular learner."""
from dataclasses import dataclass

import numpy as np

from acan.concept_algebra import categorical_reading
from .concepts import ConceptModel, Encoder, _softmax


@dataclass(frozen=True)
class PairLayer:
    """Frozen first-level membership map of a fully observed numeric table."""
    mean: np.ndarray
    scale: np.ndarray
    mass: np.ndarray
    centre: np.ndarray
    variance: np.ndarray

    @classmethod
    def from_model(cls, model):
        if (model.labels or model.encoder.categorical or model.cross is not None
                or getattr(model, 'projection', None) is not None):
            raise ValueError('Servono coppie numeriche senza proiezione o covarianza.')
        levels = model._graph_levels()
        root = levels[0] if levels else model.statistics
        centre, variance, _ = model._parameters(root)
        return cls(model.encoder.mean, model.encoder.std, root['C'], centre, variance)

    def __post_init__(self):
        d, k = self.mean.size, self.mass.size
        if (not d or d % 2 or not k or self.mean.shape != (d,) or self.scale.shape != (d,)
                or self.mass.shape != (k,) or self.centre.shape != (k, d)
                or self.variance.shape != (k, d)
                or not all(np.isfinite(a).all() for a in vars(self).values())
                or np.any(self.scale <= 0) or np.any(self.variance <= 0)
                or np.any(self.mass < 0) or self.mass.sum() <= 0):
            raise ValueError('Parametri non validi nella composizione dei concetti.')

    def route(self, pairs):
        # The terms independent of the concept cancel in the softmax.
        x = (np.asarray(pairs, np.float64) - self.mean) / self.scale
        inv = 1. / self.variance
        bias = np.log(np.maximum(self.mass, 1e-300)) - .5 * (
            self.centre**2 * inv + np.log(self.variance)).sum(1)
        logp = bias + x @ (self.centre * inv).T - .5 * (x * x) @ inv.T
        return _softmax(logp)[0].astype(np.float32)


def fit_pairs(q, starts, seed, sample_size=1024):
    """Fit ordered, disjoint sibling pairs. Never join separate observations."""
    layers = []
    rng = np.random.default_rng(seed)
    q = np.asarray(q, np.float32)
    starts = np.asarray(starts, bool)
    if q.ndim != 2 or starts.shape != (len(q),) or sample_size < 1:
        raise ValueError('Servono osservazioni ordinate e un indicatore di inizio per riga.')
    while len(q) >= 2:
        i = np.arange(len(q))
        offset = i - np.maximum.accumulate(np.where(starts, i, 0))
        end = np.flatnonzero(offset % 2)
        if len(end) < 32:
            break
        pairs = np.column_stack((q[end - 1], q[end]))
        chosen = rng.choice(len(end), min(len(end), sample_size), replace=False)
        sample = pairs[chosen].astype(np.float64)
        model = ConceptModel(max_concepts=16, seed=seed, restarts=1, covariance=False)
        model.fit(sample, encoder=Encoder().fit_chunks([sample]))
        layer = PairLayer.from_model(model)
        if len(layer.mass) < 2:
            break
        layers.append(layer)
        q = layer.route(pairs)
        starts = offset[end] == 1
    return tuple(layers)


def compose_rows(q, layers, carries, selected=None):
    """Emit the last completed block at each scale. Only carry unpaired siblings."""
    n = len(q)
    ends = np.arange(n)
    out, state = [], []
    for layer, (pending, current) in zip(layers, carries):
        if pending is not None:
            q = np.vstack((pending, q))
            first = 0
        else:
            first = 1
        pending = q[-1].copy() if len(q) % 2 else None
        ends = ends[first::2]
        if len(ends):
            pairs = q[:2 * len(ends)].reshape(len(ends), -1)
            q = layer.route(pairs)
            indices = np.zeros(n, dtype=np.intp)
            indices[ends] = 1
            np.cumsum(indices, out=indices)
            out.append(np.vstack((current, q))[indices])
            current = q[-1].copy()
        else:
            q = np.empty((0, len(layer.mass)), np.float32)
            out.append(np.broadcast_to(current, (n, len(current))))
        state.append((pending, current))
    if selected is not None:
        out = [out[i] for i in selected]
    return (np.hstack(out) if out else np.empty((n, 0), np.float32)), state


def _without_row(group, y, prior):
    """Read each observed outcome with its own observation subtracted."""
    _, ix, mass = np.unique(group, return_inverse=True, return_counts=True)
    _, iy = np.unique(y, return_inverse=True)
    width = int(iy.max()) + 1
    keys, inverse, counts = np.unique(ix * width + iy, return_inverse=True, return_counts=True)
    distinct = np.bincount(keys // width)[ix] - (counts[inverse] == 1)
    return categorical_reading(counts[inverse] - 1, mass[ix] - 1, distinct, prior, 1., np)


def split_relevance(parent, child, outcome, categories):
    """Cross-validated log score for retaining a child identity within a parent.

    One categorical target per row. Only a gain per parent survives fitting.
    """
    if not len(outcome):
        return {}
    prior = (np.bincount(outcome)[outcome] - .5) / (len(outcome) - 1 + .5 * categories)
    broad = _without_row(parent, outcome, prior)
    nested = np.unique(np.column_stack((parent, child)), axis=0, return_inverse=True)[1].reshape(-1)
    fine = _without_row(nested, outcome, broad)
    gains = np.log(fine) - np.log(broad)
    result = {}
    for key in np.unique(parent):
        rows = parent == key
        diff = gains[rows]
        if len(np.unique(child[rows])) > 1 and ConceptModel._paired_accepts(diff):
            result[key] = diff.mean()
    return result


def informative_scales(q, layers, ids, starts, local, vocabulary):
    """Test each complete block beyond the local columns on training pages.

    Compare leave-one-out reads conditioning on the last category with and
    without the block's dominant concept. Test its full log score, not
    just the slope at zero weight. No counts survive this screening.
    """
    retained = []
    offset = np.arange(len(ids))
    offset -= np.maximum.accumulate(np.where(starts, offset, 0))
    age = offset
    complete = np.arange(len(ids))
    for level, layer in enumerate(layers):
        ends = np.flatnonzero(offset % 2)
        q = layer.route(np.column_stack((q[ends - 1], q[ends])))
        offset = offset[ends] // 2
        complete = complete[ends]
        # A block of width w reaches at most 2w-1 symbols back.
        w = 2 ** (level + 1)
        if 2 * w - 1 <= local:
            continue
        at = np.flatnonzero(~starts[1:] & (age[:-1] >= w - 1))
        if not len(at):
            continue
        which = np.searchsorted(complete, at, side='right') - 1
        child = q.argmax(1)[which]
        x, y = ids[at].astype(np.int64), ids[at + 1]
        prior = (np.bincount(y)[y] - .5) / (len(y) - 1 + .5 * vocabulary)
        broad = _without_row(x, y, prior)
        fine = _without_row(x * q.shape[1] + child, y, broad)
        if ConceptModel._paired_accepts(np.log(fine) - np.log(broad)):
            retained.append(level)
    return tuple(retained)


def concept_contrasts(parent, useful, residuals):
    """Centered categorical coordinates inside supported graph concepts.

    Use the full simplex where it fits. For a wider alphabet use the numeric
    reconstruction residuals of the same graph as a bounded projection.
    """
    members = np.flatnonzero(useful)
    if not len(members):
        return None
    d = min(len(members), residuals.shape[1])
    z = np.zeros((len(parent), d), np.float32)
    if d == len(members):
        z[members] = np.eye(d)
    else:
        z[members] = residuals[members]
    for group in np.unique(parent[members]):
        rows = members[parent[members] == group]
        z[rows] -= z[rows].mean(axis=0)
    z /= np.maximum(1., np.linalg.norm(z, axis=1, keepdims=True))
    return z if np.any(z) else None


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
    alpha: float = 0.75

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

    def arrays(self):
        return {
            'enc.bank.slot_of': np.ascontiguousarray(self.slot_of, np.int32),
            'enc.bank.offsets': np.ascontiguousarray(self.offsets, np.int32),
            'enc.bank.codes': np.ascontiguousarray(self.codes, np.float32),
            'enc.bank.alpha': np.asarray([self.alpha], np.float32),
        }

    @classmethod
    def from_arrays(cls, tensors):
        if 'enc.bank.slot_of' not in tensors:
            return None
        try:
            alpha = float(tensors['enc.bank.alpha'].ravel()[0]) if 'enc.bank.alpha' in tensors else 0.75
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

    Ignores unassigned tokens (``parent < 0``), EOS, and optional ``valid_mask == False``
    byte-level fragments, allocates orthogonal intra-concept contrast coordinates per slot
    (exact Helmert simplex for small concepts so even distributionally identical peers remain
    100% distinguishable, truncated SVD for large concepts), and caps total width to ``max_width``.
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
        disp = float(np.mean(np.sum(centered * centered, axis=1)))
        if disp <= 1e-8 and len(members) > 16:
            continue
        disp_term = max(np.sqrt(max(disp, 0.0)), 0.25 if len(members) <= 16 else 0.0)
        score = mean_sal * disp_term * np.log1p(float(len(members)))
        candidates.append((score, int(k), members, centered))
    if not candidates:
        return None

    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen = candidates[:max(1, int(max_slots))]
    chosen.sort(key=lambda item: item[1])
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
            codes[members, :take] = proj.astype(np.float32)
    if 0 <= int(eos) < V:
        slot_of[int(eos)] = -1
        codes[int(eos)] = 0.0
    return ConceptBank(slot_of=slot_of, offsets=offsets, codes=codes, alpha=alpha)


def bank_binding_keys(bank, d_key, active_slots=None, seed=0):
    """Build orthogonal intra-concept key/value vectors for relational binding ``M_t``.

    Uses exact block-diagonal ConceptBank simplex coordinates whenever they fit inside
    ``d_key`` (zero cross-concept interference!), otherwise embeds each active concept's
    centered orthogonal simplex / Johnson-Lindenstrauss basis in ``R^{d_key}``.
    Unassigned / boilerplate tokens map strictly to zero so they never pollute ``M_t``
    or overwrite a queried relation readout.
    """
    V = len(bank.slot_of)
    d_key = max(1, int(d_key))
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
            # Blend intra-concept bank codes with orthogonal JL directions so even synonymous
            # entities inside a large concept remain separable in M_t.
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
    """Advance the ConceptBank causally over ``ids`` in O(T * d_slot) with zero cross-concept decay.

    Each position ``t`` emits the normalized state of ALL concept slots after observing ``ids[t]``
    (strictly causal: ``ids[t+1]`` is never touched). Inactive concept slots are NEVER decayed.
    Exact parity between vectorized blocks and single-token streaming cursor.
    """
    from scipy.signal import lfilter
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


def relation_rows(z, attributes, state=None, salience=None):
    """Ordered second moment of concept contrasts with exact frozen readout across filler tokens.

    1. Accumulates exact zero-decay ordered cross-moments ``M_t = M_{t-1} + h_{t-1} a_t^T``
       (read strictly before write so no token can recall itself);
    2. Latches the readout trace ONLY on active contrast queries with non-zero recall
       (``||z_t|| > 0`` and ``||z_t M_{t-1}|| > 1e-8``) and holds it 100% frozen across
       intervening filler, punctuation, and query words;
    3. Vectorized in bounded chunks with exact parity between bulk evaluation and single-token cursor.
    """
    from scipy.signal import lfilter
    z64 = np.asarray(z, dtype=np.float64)
    attr64 = np.asarray(attributes, dtype=np.float64)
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
    bound = max(1, (4 << 20) // max(8 * d * width, 1))
    result = np.empty((n, width), dtype=np.float32)
    for start in range(0, n, bound):
        stop = min(start + bound, n)
        rows = z64[start:stop]
        t_len = len(rows)
        hist, _ = lfilter([1.0], [1.0, -decay], rows, axis=0, zi=(decay * past)[None, :])
        previous = np.vstack((past, hist[:-1]))
        products = np.einsum('ij,ik->ijk', previous, attr64[start:stop])
        products[0] += moment
        np.cumsum(products, axis=0, out=products)

        active = np.flatnonzero(np.einsum('ij,ij->i', rows, rows) > 1e-24)
        if len(active):
            resp = np.empty((len(active), width), dtype=np.float64)
            if active[0] == 0:
                resp[0] = rows[0] @ moment
                if len(active) > 1:
                    resp[1:] = np.einsum('ij,ijk->ik', rows[active[1:]], products[active[1:] - 1])
            else:
                resp[:] = np.einsum('ij,ijk->ik', rows[active], products[active - 1])
            rn = np.linalg.norm(resp, axis=1)
            hit_mask = rn > 1e-8
            if hit_mask.any():
                hits = active[hit_mask]
                vals = resp[hit_mask] / np.maximum(1.0, rn[hit_mask, None])
                all_vals = np.vstack((trace[None, :], vals))
                pos_map = np.searchsorted(hits, np.arange(t_len), side='right')
                result[start:stop] = all_vals[pos_map].astype(np.float32)
                trace = vals[-1].copy()
            else:
                result[start:stop] = trace.astype(np.float32)
        else:
            result[start:stop] = trace.astype(np.float32)
        past = hist[-1].copy()
        moment = products[-1].copy()
    return result, (past, moment, trace)


