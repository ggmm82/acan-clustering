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


def relation_rows(z, attributes, state=None):
    """Ordered second moment of concept contrasts, read strictly before updating.

    The two traces use the same horizon as the existing concept coordinates.
    Work on bounded chunks even for a single very long input.
    """
    from scipy.signal import lfilter
    n, d = z.shape
    width = attributes.shape[1]
    if state is None:
        state = (np.zeros(d), np.zeros((d, width)), np.zeros(width))
    past, moment, trace = state
    decay = 1. - 1. / 8.
    bound = max(1, (4 << 20) // (8 * d * width))
    result = np.empty((n, width), np.float32)
    for start in range(0, n, bound):
        rows = z[start:start + bound].astype(np.float64, copy=False)
        hist, _ = lfilter([1.], [1., -decay], rows, axis=0, zi=(decay * past)[None, :])
        previous = np.vstack((past, hist[:-1]))
        products = np.einsum('ij,ik->ijk', previous, attributes[start:start + bound])
        products[0] += moment
        np.cumsum(products, axis=0, out=products)
        # Exclude the current outer product so no symbol can recall itself.
        response = np.empty((len(rows), width), np.float64)
        response[0] = rows[0] @ moment
        response[1:] = np.einsum('ij,ijk->ik', rows[1:], products[:-1])
        response /= np.maximum(1., np.linalg.norm(response, axis=1, keepdims=True))
        values, _ = lfilter([1.], [1., -decay], response, axis=0, zi=(decay * trace)[None, :])
        result[start:start + len(values)] = values
        past, moment, trace = hist[-1].copy(), products[-1].copy(), values[-1].copy()
    return result, (past, moment, trace)
