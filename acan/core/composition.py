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


def compose_rows(q, layers, carries):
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
    return np.hstack(out), state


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
