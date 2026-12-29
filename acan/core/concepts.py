"""The concept graph on tables (profile ``concept-graph-v1``).

One model, defined in acan/concept_algebra.py and acan/MODEL.md,
shared with the causal text table (acan/lm/tabular_lm.py).

* a concept is a node holding additive statistics of its members;
* membership is mass times expected similarity, on the observed attributes only;
* generalization adds together the pair whose merge costs the reader least;
* concepts form levels. Level 1 holds the general concepts of the whole table;
  each further level holds the particular behaviours that are distinct only at
  the scale of the level above. A level is the cut of the generalization that
  maximizes the pair criterion against the level above, and it is kept only if
  it reads unseen observations better;
* consecutive levels are joined by a dense matrix: a concept may descend from
  several concepts of the level above, so what is one concept is one node even
  when it is reached from different general concepts;
* inside a level two concepts are joined by an edge when observations hesitate
  between them.

The streaming predictor can also accumulate a shared quadratic feature moment.
"""
from contextlib import contextmanager
from copy import copy
from shutil import disk_usage
from tempfile import TemporaryFile

import numpy as np
import pandas as pd

from acan.concept_algebra import KAPPA_GRID, LOG_2PI, categorical_reading, centre_variance, natural_em_dict, pair_mass, reader_cost, reader_radius, unbiased
from acan.core import discriminative, innovation, perspectives
from acan.core.scan import Scan, huygens_pair_costs, scan, scan_numeric_matrix, scan_part

TIE = .05                                                       # relative difference of pair criteria that counts as a tie
CONSTANT = 1e-6                                                 # standardized dispersion below which an attribute is constant


class Encoder:
    """Standardized numeric columns and categorical codes; statistics from training only."""

    def fit(self, frame):
        self.numeric = [c for c in frame if pd.api.types.is_numeric_dtype(frame[c])]
        self.categorical = [c for c in frame if c not in self.numeric]
        values = frame[self.numeric].to_numpy(float) if self.numeric else np.zeros((len(frame), 0))
        self.mean = np.nan_to_num(np.nanmean(values, axis=0)) if values.size else np.zeros(0)
        std = np.nan_to_num(np.nanstd(values, axis=0)) if values.size else np.zeros(0)
        self.std = np.where(std > 1e-12, std, 1.)
        self.categories = {c: sorted(frame[c].dropna().astype(str).unique()) for c in self.categorical}
        self.offsets, start = {}, 0
        for c in self.categorical:
            self.offsets[c] = start
            start += len(self.categories[c])
        self.width = start
        return self

    @staticmethod
    def _frame_numeric_matrix(frame, columns):
        if isinstance(frame, np.ndarray):
            arr = np.asarray(frame, dtype=np.float64)
            return arr if arr.ndim == 2 else arr.reshape(-1, len(columns))
        if not columns:
            return np.zeros((len(frame), 0), dtype=np.float64)
        if all(c in frame and pd.api.types.is_numeric_dtype(frame[c]) for c in columns):
            return frame[columns].to_numpy(dtype=np.float64, copy=False)
        values = np.full((len(frame), len(columns)), np.nan, dtype=np.float64)
        for j, c in enumerate(columns):
            if c in frame:
                values[:, j] = pd.to_numeric(frame[c], errors='coerce').to_numpy(float)
        return values

    def fit_chunks(self, chunks):
        """The same statistics from a table read a chunk at a time: sums are enough."""
        count = total = square = None
        for frame in chunks:
            if count is None:
                if isinstance(frame, np.ndarray):
                    width = frame.shape[1] if frame.ndim == 2 else 0
                    self.numeric = [f'x{j}' for j in range(width)]
                    self.categorical = []
                else:
                    self.numeric = [c for c in frame if pd.api.types.is_numeric_dtype(frame[c])]
                    self.categorical = [c for c in frame if c not in self.numeric]
                count, total, square = (np.zeros(len(self.numeric)) for _ in range(3))
                seen = {c: set() for c in self.categorical}
            values = self._frame_numeric_matrix(frame, self.numeric)
            present = ~np.isnan(values)
            values = np.where(present, values, 0.)
            count, total, square = count+present.sum(0), total+values.sum(0), square+(values*values).sum(0)
            for c in self.categorical:
                seen[c].update(frame[c].dropna().astype(str).unique())
        if count is None:
            raise ValueError('Tabella vuota.')
        self.mean = np.where(count > 0, total/np.maximum(count, 1), 0.)
        std = np.sqrt(np.maximum(square/np.maximum(count, 1)-self.mean**2, 0.))
        self.std = np.where(std > 1e-12, std, 1.)
        self.categories = {c: sorted(seen[c]) for c in self.categorical}
        self.offsets, start = {}, 0
        for c in self.categorical:
            self.offsets[c] = start
            start += len(self.categories[c])
        self.width = start
        return self

    def transform(self, frame):
        n = len(frame)
        if (not self.categorical and self.numeric and isinstance(frame, np.ndarray)
                and frame.ndim == 2 and frame.dtype == np.float32 and frame.shape[1] == len(self.numeric)):
            mean32 = np.asarray(self.mean, dtype=np.float32)
            inv_std32 = np.asarray(1.0 / self.std, dtype=np.float32)
            x = np.subtract(frame, mean32)
            x *= inv_std32
            if not np.isnan(x).any():
                return x, np.broadcast_to(np.float32(1.0), x.shape), np.zeros((n, 0), dtype=np.float32)
            mask = ~np.isnan(x)
            x[~mask] = 0.0
            return x, mask.astype(np.float32), np.zeros((n, 0), dtype=np.float32)
        if self.numeric:
            raw = self._frame_numeric_matrix(frame, self.numeric)
            x = (raw - self.mean) / self.std
        else:
            x = np.zeros((n, 0), dtype=np.float64)
        mask = ~np.isnan(x)
        if not self.categorical:
            return np.where(mask, x, 0.), mask.astype(float), np.zeros((n, 0), dtype=np.float64)
        onehot = np.zeros((n, self.width))
        for c in self.categorical:
            if c not in frame:
                continue
            index = {value: i for i, value in enumerate(self.categories[c])}
            codes = frame[c].map(lambda v: index.get(str(v), -1) if pd.notna(v) else -1).to_numpy()
            rows = np.flatnonzero(codes >= 0)
            onehot[rows, self.offsets[c]+codes[rows]] = 1
        return np.where(mask, x, 0.), mask.astype(float), onehot

    def block(self, column):
        return slice(self.offsets[column], self.offsets[column]+len(self.categories[column]))


def _logsumexp(values, axis):
    top = values.max(axis=axis, keepdims=True)
    return (np.log(np.exp(values-top).sum(axis=axis, keepdims=True))+top).squeeze(axis)


def _softmax(logits):
    top = logits.max(axis=1, keepdims=True)
    e = np.exp(logits-top)
    total = e.sum(axis=1, keepdims=True)
    return e/total, (top+np.log(total))[:, 0]


class _TiledReading:
    """A factored categorical reading: sparse evidence plus one normalizer per leaf."""

    def __init__(self, head, width):
        self.head = {k: v for k, v in head.items() if k != 'probability'}
        self.shape = head['counts'].shape
        self.width = width
        self.normalizer = None

    def tiles(self):
        for start in range(0, self.shape[1], self.width):
            yield np.arange(start, min(start + self.width, self.shape[1]))


class ConceptModel:
    max_levels = 16                                             # capacity limit, not a requested depth
    resolution = 0.
    novelty = .05                                               # share of the worst-read rows proposed as a new concept
    birth_rows = 32                                             # rows a birth needs at least
    split_rows = 48                                             # rows a concept needs in the block to propose a split
    merge_cosine = 0.988                                        # two centres this aligned are proposed for union
    growth_candidates = 2                                       # unions tried per block
    growth_splits = 8                                           # divisions accepted per block
    growth_trials = 24                                          # divisions judged per block
    live_rows = 200_000                                         # rows between two readings of the outcome while reading
    calibration_rows = 6144                                     # held-out rows that judge a proposed structure
    calibration_pool = 16384                                    # held-out rows a cut on one name is judged on

    def __init__(self, max_concepts=1024, rows_per_concept=4, kappa=1., seed=0,
                 judged_rows=2000, merge_fraction=.05, em_steps=3, restarts=1, restart_rows=5000,
                 covariance=True, covariance_attributes=128, shared_start=128, bins=None, refine_rows=20000, chunk_rows=100000, workers=1,
                 distinct=False, growth_every=0, live_rows=200_000, memory_budget=None):
        self.shared_start = shared_start
        self.live_rows = int(live_rows)                         # rows between two readings of the outcome while reading
        self.growth_every = max(0, int(growth_every))           # rows between two structure proposals (0: every block)
        self.bins, self.refine_rows = bins, refine_rows          # concepts of a block of the scan; rows the levels are refined on
        self.rows = 0                                           # rows read by the fit so far
        self.rows_learned = 0                                   # rows the graph has learned on
        self.chunk_rows = chunk_rows                             # rows read at a time from a large table
        self.workers = workers                                   # processes that read the chunks of a large table
        self.report = None                                       # called with what is happening while learning, if set
        self.distinct = distinct                                 # the reading weighs the level above by the values a concept has
        self.distinct0, self.kappa0 = bool(distinct), float(kappa)  # the settings the search starts from
        self.covariance, self.covariance_attributes = covariance, covariance_attributes
        self.cross, self.cov = None, np.zeros(0, int)            # cross products of the working level, if adopted
        self.projection = None                                   # optional target-predictive routing subspace
        self.perspectives = []                                   # complementary orthogonal concept perspectives
        self.max_concepts, self.rows_per_concept = int(max_concepts), rows_per_concept
        self.memory_budget = None if memory_budget is None else max(int(memory_budget), 64 << 20)
        self._live_head = None                                   # transient snapshot for live generation during streaming learn
        self.kappa, self.seed, self.judged_rows = kappa, seed, judged_rows
        self.merge_fraction, self.em_steps = merge_fraction, em_steps
        self.restarts, self.restart_rows = restarts, restart_rows

    def _memory_budget_bytes(self):
        """Effective RAM budget in bytes: explicit memory_budget if provided, else hardware-adaptive default."""
        budget = getattr(self, 'memory_budget', None)
        if budget is not None and int(budget) > 0:
            return int(budget)
        try:
            from acan.lm.concept_lm import default_budget
            return int(default_budget())
        except Exception:
            return 1 << 30

    def _effective_max_levels(self):
        """Hierarchy depth ceiling: scales logarithmically with effective concept capacity (no fixed bottleneck)."""
        if 'max_levels' in self.__dict__:
            return max(2, int(self.max_levels))
        k_cap = max(int(self._online_max_concepts()), 4)
        return max(int(self.max_levels), int(np.ceil(np.log(k_cap) / np.log(1.30))) + 2)

    def _perspective_max_concepts(self):
        """Leaf capacity per complementary perspective, scaling cleanly with hardware RAM budget."""
        budget = self._memory_budget_bytes()
        k_leaf = max(256, min(2048, int(budget // 1_048_576)))
        req = int(self.max_concepts)
        if req > 0:
            k_leaf = min(k_leaf, max(req, 16))
        return int(k_leaf)

    # ---- nodes: additive statistics --------------------------------------------
    def _blocks(self):
        return [self.encoder.block(name) for name in self.encoder.categorical]

    def _statistics(self, t, data):
        """Sums over the members. ``PV`` and ``PP`` add up the scale each member has in the level above."""
        x, mask, onehot = data[:3]
        s = dict(C=t.sum(0), Cm=t.T@mask, U=t.T@x, Q=t.T@(x*x), N=t.T@onehot)
        if len(data) > 3:
            scale, frequency, impurity = data[3:]
            s.update(PV=t.T@(mask*scale), PP=t.T@frequency, PG=t.T@impurity)
        else:                                                    # the root gives every row the same scale
            s.update(PV=s['Cm'].copy(), PP=np.outer(s['C'], self.root_p), PG=np.outer(s['C'], self.root_g))
        return s

    def _hard_statistics(self, owner, k, data):
        """Exact hard-assigned sufficient statistics without materializing an (N, K) one-hot matrix."""
        x, mask, onehot = data[:3]
        owner = np.asarray(owner, dtype=np.int64)
        k = int(k)
        c = np.bincount(owner, minlength=k).astype(np.float64)
        d_x = x.shape[1]
        w_cat = onehot.shape[1]
        u = np.zeros((k, d_x), dtype=np.float64)
        has_above = len(data) > 3
        fast_proj = (getattr(self, 'projection', None) is not None and not w_cat and not has_above)
        if fast_proj:
            cm = np.broadcast_to(c[:, None], (k, d_x)).copy()
            q = np.zeros((k, d_x), dtype=np.float64)
            n_mat = np.zeros((k, 0), dtype=np.float64)
            if len(owner):
                from scipy import sparse
                inc = sparse.csr_matrix(
                    (np.ones(len(owner), dtype=np.float32), (owner, np.arange(len(owner), dtype=np.int32))),
                    shape=(k, len(owner)),
                )
                u = (inc @ np.asarray(x, dtype=np.float32)).astype(np.float64)
            return dict(C=c, Cm=cm, U=u, Q=q, N=n_mat,
                        PV=cm.copy(), PP=np.outer(c, self.root_p), PG=np.outer(c, self.root_g))
        cm = np.zeros((k, d_x), dtype=np.float64)
        q = np.zeros((k, d_x), dtype=np.float64)
        n_mat = np.zeros((k, w_cat), dtype=np.float64)
        if has_above:
            scale, frequency, impurity = data[3:]
            pv = np.zeros((k, d_x), dtype=np.float64)
            pp = np.zeros((k, frequency.shape[1]), dtype=np.float64)
            pg = np.zeros((k, impurity.shape[1]), dtype=np.float64)
        if len(owner):
            order = np.argsort(owner, kind='stable')
            zs = owner[order]
            cuts = np.flatnonzero(np.r_[True, zs[1:] != zs[:-1], True])
            starts = cuts[:-1]
            cids = zs[starts]
            xo = x[order]
            mo = mask[order]
            cm[cids] = np.add.reduceat(mo, starts, axis=0)
            u[cids] = np.add.reduceat(xo, starts, axis=0)
            q[cids] = np.add.reduceat(xo * xo, starts, axis=0)
            if w_cat:
                n_mat[cids] = np.add.reduceat(onehot[order], starts, axis=0)
            if has_above:
                pv[cids] = np.add.reduceat(mo * scale[order], starts, axis=0)
                if frequency.shape[1]:
                    pp[cids] = np.add.reduceat(frequency[order], starts, axis=0)
                if impurity.shape[1]:
                    pg[cids] = np.add.reduceat(impurity[order], starts, axis=0)
        s = dict(C=c, Cm=cm, U=u, Q=q, N=n_mat)
        if has_above:
            s.update(PV=pv, PP=pp, PG=pg)
        else:
            s.update(PV=cm.copy(), PP=np.outer(c, self.root_p), PG=np.outer(c, self.root_g))
        return s

    @staticmethod
    def _rows(data, rows):
        """The rows ``rows`` of a data tuple: numeric, mask, categorical one-hot and what the level above gives."""
        head = tuple(part[rows] for part in data[:3])
        return head + tuple(part[rows] for part in data[3:]) if len(data) > 3 else head

    def _root_scale(self, x, onehot):
        """Scale of the root for every row: unit variance, the frequencies and the impurity of the table."""
        return (np.ones_like(x), np.broadcast_to(self.root_p, onehot.shape),
                np.broadcast_to(self.root_g, (len(x), len(self.root_g))))

    def _prior(self, s):
        """Scale of the level above as seen by each concept: the mean over its members."""
        variance = np.where(s['Cm'] > 1e-9, s['PV']/np.maximum(s['Cm'], 1e-12), 1.)
        frequency = s['PP']/np.maximum(s['C'], 1e-12)[..., None] if s['PP'].shape[-1] else s['PP']
        return np.maximum(variance, 1e-9), np.maximum(frequency, 1e-12)

    def _parameters(self, s, prior=None):
        """Centres; variances and frequencies shrink to the level above by kappa pseudo-members."""
        prior_v, prior_p = prior or self._prior(s)
        g, v = centre_variance(s['Cm'], s['U'], s['Q'], prior_v, self.kappa, np)
        v = np.maximum(v, self.resolution)                       # no finer than the attribute is measured
        size = np.zeros_like(s['N'])
        distinct = np.ones_like(s['N'])
        for block in self._blocks():
            size[..., block] = s['N'][..., block].sum(-1, keepdims=True)
            if self.distinct:
                distinct[..., block] = (s['N'][..., block] > 1e-9).sum(-1, keepdims=True)
        log_p = np.log(categorical_reading(s['N'], size, distinct, prior_p, self.kappa, np))
        return g, v, log_p

    @staticmethod
    def _resolution(data):
        """Variance of one step of each numeric attribute: a value on a grid is known to within a step.

        A count or a grade takes few values; a Gaussian narrower than their spacing is a point
        mass, and its density says nothing. The spacing is the smallest gap between two values.
        """
        x, mask = data[:2]
        floor = np.zeros(x.shape[1])
        for j in range(x.shape[1]):
            values = np.unique(x[mask[:, j] > 0, j])
            if len(values) > 1:
                floor[j] = np.diff(values).min()**2/12
        return floor

    # ---- membership ------------------------------------------------------------
    def _log_density(self, s, data, weights):
        x, mask, onehot = data[:3]
        wn, wc = weights
        g, v, log_p = self._parameters(s)
        a = 1/v
        together = self.cross is not None and s is self.statistics
        if together:                                             # these attributes are recognized together
            wn = wn.copy()
            wn[self.cov] = 0
        if not together and onehot.shape[1] == 0 and len(x) >= 256 and len(g) >= 32:
            x32 = np.asarray(x, dtype=np.float32)
            m32 = np.asarray(mask, dtype=np.float32)
            wn32 = np.asarray(wn, dtype=np.float32)
            a32 = np.asarray(a, dtype=np.float32)
            g32 = np.asarray(g, dtype=np.float32)
            c32 = np.asarray(g * g * a + np.log(v) + LOG_2PI, dtype=np.float32)
            xw = x32 * wn32
            num32 = -0.5 * ((xw * x32) @ a32.T - 2.0 * (xw @ (g32 * a32).T) + (m32 * wn32) @ c32.T)
            return num32.astype(np.float64)
        numeric = -.5*(((x*x)*wn)@a.T-2*(x*wn)@(g*a).T+(mask*wn)@(g*g*a+np.log(v)+LOG_2PI).T)
        if together:
            numeric = numeric+self._block_density(x, mask)
        return numeric+(onehot*wc)@log_p.T

    # ---- attributes that vary together, in the working level only ---------------
    def _cross(self, t, data):
        """Sum over the members of the products between features: still additive."""
        xc = data[0][:, self.cov]
        p = len(self.cov)
        return (t.T@(xc[:, :, None]*xc[:, None, :]).reshape(len(xc), p*p)).reshape(-1, p, p)

    def _covariance(self):
        """Centre and covariance of the features of each concept, shrunk to the scale of the root."""
        c, u = self.statistics['C'], self.statistics['U'][:, self.cov]
        g = u/np.maximum(c, 1e-12)[:, None]
        scatter = self.cross-c[:, None, None]*g[:, :, None]*g[:, None, :]
        return g, (scatter+self.kappa*np.eye(len(self.cov)))/(c+self.kappa)[:, None, None]

    def _block_density(self, x, mask):
        """Log-density of the features taken together; a missing one is dropped from the Gaussian exactly."""
        g, sigma = self._covariance()
        xc, mc = x[:, self.cov], mask[:, self.cov] > 0
        out = np.zeros((len(xc), len(g)))
        patterns, which = np.unique(mc, axis=0, return_inverse=True)
        for index, pattern in enumerate(patterns):
            rows = np.flatnonzero(which.reshape(-1) == index)
            if not pattern.any():
                continue
            factor = np.linalg.cholesky(sigma[:, pattern][:, :, pattern])
            volume = 2*np.log(np.diagonal(factor, axis1=1, axis2=2)).sum(1)
            for i in range(len(g)):
                d = np.linalg.solve(factor[i], (xc[rows][:, pattern]-g[i, pattern]).T)
                out[rows, i] = -.5*((d*d).sum(0)+volume[i]+pattern.sum()*LOG_2PI)
        return out

    def _block_unseen(self, x, mask, t):
        """The same log-density from concepts that do not contain the row: a rank-one change, in closed form."""
        p = len(self.cov)
        _, sigma = self._covariance()
        volume = np.linalg.slogdet(sigma)[1]
        distance = -2*self._block_density(x, mask)-volume-p*LOG_2PI
        c = self.statistics['C'][None]
        rest = np.maximum(c-t, 0)
        safe = np.maximum(rest, 1e-12)
        q = distance/(c+self.kappa)
        left = np.maximum(1-t*c/safe*q, 1e-12)
        away = (c/safe)**2*(rest+self.kappa)*q/left
        unseen = volume[None]+p*np.log(c+self.kappa)+np.log(left)-p*np.log(rest+self.kappa)
        alone = rest < 1e-9                                      # nobody else: the scale of the root
        away = np.where(alone, (x[:, self.cov]**2).sum(1)[:, None], away)
        unseen = np.where(alone, 0., unseen)
        return -.5*(away+unseen+p*LOG_2PI)

    def _together(self, data, weights, judged):
        """Let the features of a concept vary together, if unseen rows are then read better.

        Only the working level, after the search: the search stays linear in the attributes.
        """
        if getattr(self, 'projection', None) is not None:
            return
        block = np.array([j for j, name in enumerate(self.encoder.numeric) if name not in self.labels], int)
        if not (self.covariance and 1 < len(block) <= self.covariance_attributes
                and bool((data[1][:, block] > 0).all())):
            return
        plain, before = self.statistics, self._score(self.statistics, data, weights, judged)
        self.cov = block
        t = self._route(plain, data, weights)[0]
        for _ in range(4):
            self.statistics = self._statistics(t, data)
            self.cross = self._cross(t, data)
            t = self._route(self.statistics, data, weights)[0]
        self.statistics, self.cross = self._statistics(t, data), self._cross(t, data)
        gain = self._score(self.statistics, data, weights, judged)-before
        if gain.mean() <= gain.std()/np.sqrt(len(gain))+1e-9:
            self.statistics, self.cross, self.cov = plain, None, np.zeros(0, int)

    def _route(self, s, data, weights):
        prior = np.log(np.maximum(s['C'], 1e-300)/s['C'].sum())
        n, k = len(data[0]), len(prior)
        if n > 2048 and n * k > 2_000_000:
            t_out = np.empty((n, k), dtype=np.float64)
            lse_out = np.empty(n, dtype=np.float64)
            for s0 in range(0, n, 2048):
                s1 = min(s0 + 2048, n)
                sub = self._rows_at(data, slice(s0, s1))
                t_ch, lse_ch = _softmax(self._log_density(s, sub, weights) + prior)
                t_out[s0:s1] = t_ch
                lse_out[s0:s1] = lse_ch
            return t_out, lse_out
        return _softmax(self._log_density(s, data, weights)+prior)

    def _route_argmax(self, s, data, weights):
        """Exact argmax concept assignment without computing exp() / softmax or large float64 buffers."""
        x, mask, onehot = data[:3]
        wn, wc = weights
        g, v, _ = self._parameters(s)
        prior = np.log(np.maximum(s['C'], 1e-300) / s['C'].sum())
        together = self.cross is not None and s is self.statistics
        if not together and onehot.shape[1] == 0 and len(x) >= 256 and len(g) >= 32:
            n = len(x)
            a32 = np.asarray(1.0 / v, dtype=np.float32)
            g32 = np.asarray(g, dtype=np.float32)
            ga32 = g32 * a32
            c32 = np.asarray(g * g * (1.0 / v) + np.log(v) + LOG_2PI, dtype=np.float32)
            wn32 = np.asarray(wn, dtype=np.float32)
            pr32 = np.asarray(prior, dtype=np.float32)
            out = np.empty(n, dtype=np.int64)
            tile = 2048
            for s0 in range(0, n, tile):
                s1 = min(s0 + tile, n)
                x32 = np.asarray(x[s0:s1], dtype=np.float32)
                m32 = np.asarray(mask[s0:s1], dtype=np.float32)
                xw = x32 * wn32
                logits = -0.5 * ((xw * x32) @ a32.T - 2.0 * (xw @ ga32.T) + (m32 * wn32) @ c32.T)
                logits += pr32
                out[s0:s1] = logits.argmax(1)
            return out
        return (self._log_density(s, data, weights) + prior).argmax(1)

    @staticmethod
    def _observe_parents(candidate, upper, lower):
        """Learn parent shares from the same training rows at both resolutions.

        The parent used to seed a child is only the fallback for an unseen
        column. No calibration targets or vocabulary dimensions enter this sum.
        """
        from scipy import sparse
        links = candidate['parents']
        if links is None or not len(lower):
            return
        batch = sparse.csc_matrix((np.ones(len(lower)), (upper, lower)), shape=links.shape)
        old = candidate.get('overlap')
        candidate['overlap'] = batch if old is None else old + batch

    @staticmethod
    def _measured_parents(candidate):
        overlap = candidate.get('overlap')
        if overlap is None:
            return candidate['parents']
        mass = np.asarray(overlap.sum(axis=0)).ravel()
        normalized = overlap.multiply(1. / np.maximum(mass, 1.)).tocsc()
        # Materialize only the matrix already allocated for the proposal.
        parents = candidate['parents']
        seen = np.flatnonzero(mass)
        parents[:, seen] = 0.
        entries = normalized.tocoo()
        parents[entries.row, entries.col] = entries.data
        return parents

    @staticmethod
    def _hard_parent_index(parents):
        """Return int64 child->parent vector if ``parents`` is an exact 1-hot single-parent matrix, else None."""
        if parents is None:
            return None
        p_arr = np.asarray(parents)
        if p_arr.ndim != 2 or p_arr.shape[0] == 0 or p_arr.shape[1] == 0:
            return None
        idx = p_arr.argmax(axis=0)
        if np.count_nonzero(p_arr) == len(idx) and np.all(p_arr[idx, np.arange(len(idx))] == 1.):
            return idx.astype(np.int64, copy=False)
        return None

    # ---- edges inside a level --------------------------------------------------
    def _edges(self, t):
        """Connect the two concepts each observation belongs to most, by the product of its memberships."""
        k = t.shape[1]
        if k < 2:
            return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
        top = np.argpartition(-t, 1, axis=1)[:, :2]
        rows = np.arange(len(t))
        weight = t[rows, top[:, 0]]*t[rows, top[:, 1]]
        low, high = top.min(1), top.max(1)
        total = np.zeros(k*k)
        np.add.at(total, low*k+high, weight)
        index = np.flatnonzero(total > 0)
        return index//k, index % k, total[index]

    # ---- dispersion against the level above ------------------------------------
    def _dispersion(self, s, pairs=False):
        """Per attribute, the dispersion of each concept divided by the dispersion of the level above.

        ``pairs`` uses pairs of distinct members (a single member has no dispersion to compare).
        Returns (ratios, is_read): one column per attribute, and which attributes are read.
        """
        prior_v, prior_p = self._prior(s)
        cm = np.maximum(s['Cm'], 1e-12)
        variance = np.maximum(s['Q']/cm-(s['U']/cm)**2, 0)
        if pairs:
            variance = unbiased(variance, s['Cm'], np)
        # An attribute that is already constant in the level above has nothing left to share: ratio one.
        columns = [np.where(prior_v > CONSTANT, variance/np.maximum(prior_v, CONSTANT), 1.)]
        read = ([False] * s['U'].shape[1] if getattr(self, 'projection', None) is not None
                else [name in self.labels for name in self.encoder.numeric])
        base = s['PG']/np.maximum(s['C'], 1e-12)[..., None]
        for place, (name, block) in enumerate(zip(self.encoder.categorical, self._blocks())):
            size = np.maximum(s['N'][..., block].sum(-1), 1e-12)
            gini = 1-((s['N'][..., block]/size[..., None])**2).sum(-1)
            if pairs:
                gini = unbiased(gini, size, np)
            columns.append(np.where(base[..., place] > CONSTANT, gini/np.maximum(base[..., place], CONSTANT), 1.)[..., None])
            read.append(name in self.labels)
        return np.concatenate(columns, -1), np.asarray(read, bool)

    def _radius(self, s):
        """Spread of a concept in the part that is recognized, on the scale of the level above."""
        ratio, read = self._dispersion(s)
        recognized = ~read if (~read).any() else np.ones_like(read)
        return reader_radius(ratio[..., recognized].mean(-1), np)

    def pair_criterion(self, s, within=False):
        """Quadratic CP: mean over pairs of distinct observations of [same concept] x similarity.

        The similarity of two observations is centred on the average pair of the level above,
        so the value is zero for one concept and for single observations, and it grows only
        with concepts that are both large and distinct at that scale.
        """
        ratio, _ = self._dispersion(s, pairs=True)
        n = s['C'].sum()
        similarity = 1-np.minimum(ratio, 2.)                     # bounded: as unlike as it can be alike
        pairs = pair_mass(s['C'], np)
        # ``within`` averages over the pairs that share a concept: how much more alike they are,
        # whatever the size of the concepts.
        return float((pairs*similarity.mean(-1)).sum()/max(pairs.sum() if within else n*(n-1), 1e-12))

    # ---- generalization: where the reader loses least --------------------------
    def _pair_costs(self, s, first, second, own=None):
        """Reader's loss for each listed pair. A row reads the concepts it belongs to: reads received = mass."""
        if own is None:
            own = self._radius(s)
        together = self._radius({key: value[first]+value[second] for key, value in s.items()})
        return reader_cost(s['C'][first], own[first], s['C'][second], own[second], together)

    def _best_merge_pair(self, s):
        """Exact upper-triangle argmin in row order, including NumPy's first-tie rule.

        Bound the joined statistics AND the intermediate dispersion arrays. A triangle
        of indices alone can exceed the scratch budget, so enumerate by linear rank.
        """
        k = len(s['C'])
        starts = np.cumsum(np.arange(k, 0, -1, dtype=np.int64)) - k
        size = sum(a[0].nbytes for a in s.values())
        scratch = min(32 << 20, self._memory_budget_bytes() // 32)
        batch = max(1, scratch // (4 * size + 128))
        own = self._radius(s)
        best = None
        for start in range(0, starts[-1], batch):
            rank = np.arange(start, min(start + batch, starts[-1]))
            left = np.searchsorted(starts, rank, side='right') - 1
            right = left + 1 + rank - starts[left]
            costs = self._pair_costs(s, left, right, own)
            pos = int(costs.argmin())
            if best is None or costs[pos] < best[0]:
                best = costs[pos], int(left[pos]), int(right[pos])
        return best[1:]

    def _merge_costs(self, s, weights=None, rows=None):
        """All pairs for the given concepts (rows x k)."""
        k = len(s['C'])
        index = np.arange(k) if rows is None else np.asarray(rows)
        cost = np.empty((len(index), k))
        everyone = np.arange(k)
        for place, concept in enumerate(index):
            cost[place] = self._pair_costs(s, np.full(k, concept), everyone)
        cost[np.arange(len(index)), index] = np.inf
        return cost

    def _generalize(self, s, data, weights, count):
        """Add together the disjoint pairs that cost the reader least. Every pair is a candidate."""
        k = len(s['C'])
        first, second = np.triu_indices(k, 1)
        if (not self.encoder.categorical and k > 32 and not self.labels
                and s['U'].shape[1] > 0 and bool((s['Cm'] >= s['C'][:, None] - 1e-6).all())):
            mat = huygens_pair_costs(s['C'], s['U'], s['Q'], s['PV'])
            cost = mat[first, second]
        else:
            # Adding a pair materializes its sufficient statistics, including categorical counts.
            batch = min(100000, max(1, 1000000//max(self.encoder.width+len(self.encoder.numeric), 1)))
            cost = np.concatenate([self._pair_costs(s, first[start:start+batch], second[start:start+batch])
                                   for start in range(0, len(first), batch)])
        used, pairs = np.zeros(k, bool), []
        for place in np.argsort(cost):
            i, j = first[place], second[place]
            if not used[i] and not used[j]:
                used[i] = used[j] = True
                pairs.append((i, j))
                if len(pairs) == count:
                    break
        keep = np.ones(k, bool)
        merged = {key: value.copy() for key, value in s.items()}
        for i, j in pairs:
            for key in merged:
                merged[key][i] += merged[key][j]
            keep[j] = False
        return {key: value[keep] for key, value in merged.items()}

    def _em(self, s, data, weights, steps, rate=1.):
        """The unified Fisher natural-gradient step on fixed rows: ``rate=1`` is exact batch EM."""
        for _ in range(steps):
            t, _ = self._route(s, data, weights)
            s = natural_em_dict(s, self._statistics(t, data), rate)
            alive = s['C'] > 1e-8
            if not alive.all():
                s = {key: value[alive] for key, value in s.items()}
        return s

    # ---- judgment --------------------------------------------------------------
    def _project(self, data):
        """Project raw standardized predictors onto the target-predictive routing subspace when fitted."""
        proj = getattr(self, 'projection', None)
        if proj is None:
            return data
        x = data[0]
        W = proj['W']
        if len(x) >= 64 and W.shape[0] >= 64:
            w32 = proj.get('_W32')
            if w32 is None or w32.shape != W.shape:
                w32 = np.ascontiguousarray(W, dtype=np.float32)
                proj['_W32'] = w32
            z = (np.asarray(x, dtype=np.float32) @ w32).astype(np.float64)
            z -= proj['mean']
            z /= proj['std']
        else:
            z = (x @ W - proj['mean']) / proj['std']
        m = np.ones_like(z, dtype=np.float64)
        return (z, m, data[2])

    def _weights(self, target_weight):
        proj = getattr(self, 'projection', None)
        if proj is not None:
            wn = np.ones(int(proj['W'].shape[1]))
            wc = np.ones(self.encoder.width)
            return wn, wc
        wn = np.ones(len(self.encoder.numeric))
        wc = np.ones(self.encoder.width)
        for label in self.labels:
            if label in self.encoder.numeric:
                wn[self.encoder.numeric.index(label)] = target_weight
            else:
                wc[self.encoder.block(label)] = target_weight
        return wn, wc

    def _score(self, s, data, weights, rows, structure=False):
        """Log-probability of what each row must read, from concepts that never saw that row.

        The row's own contribution is subtracted from the additive statistics before it is
        recognized and read. With a target, the target is read from the features. Without
        one, every attribute is read in turn from the others, as when a table is completed:
        an attribute that the others do not predict gains nothing from more concepts.
        ``structure`` asks for the second reading also when there is a target: it is how a
        level is judged as a description of the table.
        """
        x, mask, onehot = (part[rows] for part in data[:3])
        scale, frequency = (part[rows] for part in data[3:5]) if len(data) > 3 else self._root_scale(x, onehot)[:2]
        t = self._route(s, (x, mask, onehot), weights)[0]
        k, encoder = len(s['C']), self.encoder
        above = self._prior(s)
        scores = np.empty(len(x))
        # Each categorical observation contributes to exactly one bin in its attribute.
        # Leave it out of that bin, keeping totals and distinct counts for the entire block.
        # This avoids materializing a rows x concepts x categories tensor for a wide target.
        blocks = self._blocks()
        categorical = []
        for block in blocks:
            observed = onehot[:, block]
            present = observed.sum(1) > 0
            binary = ((observed == 0) | (observed == 1)).all() and np.all(observed.sum(1) <= 1)
            codes = observed.argmax(1) if observed.shape[1] else np.zeros(len(x), int)
            counts = s['N'][:, block]
            categorical.append((present, codes, counts, counts.sum(1), (counts > 1e-9).sum(1), binary))
        size = max(int(4e6//(k*max(x.shape[1]+len(blocks), 1))), 1)
        # Centre and variance of every concept with all its members. Leaving a row out changes them only
        # where the row has weight: elsewhere the change is below rounding, and they are reused.
        whole_g, whole_v = centre_variance(s['Cm'], s['U'], s['Q'], above[0], self.kappa, np)
        whole_v = np.maximum(whole_v, self.resolution)
        log_v = np.log(whole_v)
        smallest = np.where(s['Cm'] > 0, s['Cm'], np.inf).min(1) if s['Cm'].shape[1] else s['C']
        floor = 1e-12*np.where(np.isfinite(smallest), smallest, s['C'])
        for start in range(0, len(x), size):
            part = slice(start, start+size)
            r = t[part][:, :, None]
            xs, ms = x[part][:, None], mask[part][:, None]
            mass = np.maximum(s['C'][None]-t[part], 0)
            alone = mass < 1e-9
            numeric = None
            if encoder.numeric:
                # Every numeric attribute at once: rows x concepts x attributes, one log-density each.
                numeric = (xs-whole_g[None])**2
                numeric /= whole_v[None]
                numeric += log_v[None]
                empty = np.flatnonzero((s['Cm'] <= 1e-9).any(1))
                if len(empty):                                   # a concept without members of an attribute
                    v = np.where(s['Cm'][empty][None] > 1e-9, whole_v[empty][None], scale[part][:, None])
                    numeric[:, empty] = (xs-whole_g[empty][None])**2/v+np.log(v)
                numeric += LOG_2PI
                numeric *= -.5*ms
                row, concept = np.nonzero(t[part] > floor[None])
                if len(row):                                     # the concepts the row belongs to: without it
                    w = t[part][row, concept][:, None]
                    xe, me = x[part][row], mask[part][row]
                    cm = np.maximum(s['Cm'][concept]-w*me, 0)
                    g, ve = centre_variance(cm, s['U'][concept]-w*xe, np.maximum(s['Q'][concept]-w*xe*xe, 0),
                                            above[0][concept], self.kappa, np)
                    ve = np.where(cm > 1e-9, np.maximum(ve, self.resolution), scale[part][row])
                    numeric[row, concept] = -.5*((xe-g)**2/ve+np.log(ve)+LOG_2PI)*me
            terms, read = [], ([False] * x.shape[1] if getattr(self, 'projection', None) is not None
                               else [name in self.labels for name in encoder.numeric])
            for name, block, info in zip(encoder.categorical, blocks, categorical):
                present, codes, counts, totals, distinct, binary = info
                if not binary:
                    # Custom matrix encoders may supply several values or weights for an attribute.
                    # Preserve the original weighted log-density, one observation at a time.
                    terms_block = np.empty_like(mass)
                    for i, obs in enumerate(onehot[part, block]):
                        left = np.maximum(counts-r[i]*obs, 0)
                        d = (left > 1e-9).sum(1, keepdims=True) if self.distinct else 1.
                        prob = categorical_reading(left, left.sum(1, keepdims=True), d,
                                                   above[1][:, block], self.kappa, np)
                        prior = np.maximum(frequency[start+i, block], 1e-12)
                        terms_block[i] = np.log(np.where(alone[i, :, None], prior, prob))@obs
                    terms.append(terms_block)
                elif counts.shape[1]:
                    code = codes[part]
                    before = counts[:, code].T
                    after = np.maximum(before-t[part], 0.)
                    total = np.maximum(totals-before, 0.)+after
                    d = distinct-(before > 1e-9).astype(int)+(after > 1e-9) if self.distinct else 1.
                    prior = above[1][:, block.start+code].T
                    probability = categorical_reading(after, total, d, prior, self.kappa, np)
                    fallback = frequency[np.arange(start, start+len(code)), block.start+code][:, None]
                    term = np.where(alone, np.log(np.maximum(fallback, 1e-12)), np.log(probability))
                    terms.append(term*present[part,None])
                else:
                    terms.append(np.zeros_like(mass))
                read.append(name in self.labels)
            if numeric is None:
                terms = np.stack(terms, -1)
            elif terms:
                terms = np.concatenate((numeric, np.stack(terms, -1)), -1)
            else:
                terms = numeric
            if self.cross is not None and s is self.statistics:  # the features are read together
                terms[..., self.cov] = 0
                terms[..., self.cov[0]] = self._block_unseen(x[part], mask[part], t[part])
            observed = np.column_stack((mask[part], *[item[0][part] for item in categorical])) > 0
            read = np.asarray(read, bool)
            prior = np.log(np.maximum(mass, 1e-300))
            if self.labels and not structure:
                routed, _ = _softmax(prior+terms[..., ~read].sum(-1))
                scores[part] = np.log(np.maximum((routed*np.exp(terms[..., read].sum(-1))).sum(1), 1e-300))
            else:
                # Attribute j read from all the others: sum_k softmax(total - terms_j)_k exp(terms_jk)
                # = exp(LSE_k total - LSE_k(total - terms_j)), for every attribute at once.
                total = prior+terms.sum(-1)
                # LSE over concepts of (total - terms_j) for every attribute j: laid out as rows x attributes
                # x concepts so the sum runs over contiguous memory, computed in place.
                left = np.subtract(total[:, None, :], np.moveaxis(terms, 2, 1), order='C')
                top = left.max(-1)
                left -= top[..., None]
                np.exp(left, out=left)
                value = (_logsumexp(total, 1)[:, None]-(np.log(left.sum(-1))+top))*observed
                scores[part] = value.sum(1)/np.maximum(observed.sum(1), 1)
        return scores

    # ---- training --------------------------------------------------------------
    def _block(self, k, n):
        """Concepts of a block of the scan: a quarter of the specific concepts allowed, between 32 and 128.

        A table of at most 256 rows is not generalized in blocks: every row is a specific concept.
        """
        if self.bins:
            return int(self.bins)
        if n <= 256:
            return int(n)
        return int(min(128, max(32, 1 << int(np.log2(max(k//4, 1))))))

    def _path(self, data, weights, judged, rng, progress=None, restarts=None, start=None, specific=None):
        """From specific concepts to one concept; every step is judged and measured against the level above.

        The specific concepts come from one pass over the rows (acan/core/scan.py): blocks of rows
        generalized two by two where the reader loses least. ``specific`` gives them when the pass
        was made on more rows than ``data`` holds.
        """
        n = len(data[0])
        cap_k = int(self.max_concepts) if int(self.max_concepts) > 0 else min(512, max(16, int(self._online_max_concepts())))
        k = int(min(start or cap_k, max(n//self.rows_per_concept, 1)))
        path = []
        fast_numeric = (specific is None and not self.encoder.categorical and not self.labels
                        and n > 256 and data[0].shape[1] >= 12 and bool((data[1] > 0).all()))
        # The blocks depend on the order of the rows: a small table is read in a few orders.
        for restart in range(1 if specific is not None else restarts or (self.restarts if n <= self.restart_rows else 1)):
            if specific is not None:
                s = specific
            elif fast_numeric:
                pv = data[3] if len(data) > 3 else np.ones(data[0].shape[1], dtype=np.float64)
                bins = min(self._block(k, n), 64)
                raw = scan_numeric_matrix(data[0], pv, np.ones(data[0].shape[1], bool),
                                          bins=bins, max_rows=min(n, 8192), seed=int(rng.integers(0, 2**31 - 1)))
                m_c = len(raw['C'])
                s = dict(C=raw['C'], Cm=np.broadcast_to(raw['C'][:, None], raw['U'].shape).copy(),
                         U=raw['U'], Q=raw['Q'], PV=raw['PV'],
                         N=np.zeros((m_c, 0)), PP=np.zeros((m_c, 0)), PG=np.zeros((m_c, 0)))
            else:
                s = scan(self, data, self._block(k, n), rng.permutation(n))
            s = self._em(s, data, weights, 5 if fast_numeric else 10)
            judged_at, first_k = np.inf, len(s['C'])
            while True:
                k_now = len(s['C'])
                step = dict(k=k_now, restart=restart, data=data, statistics=s, pair_criterion=self.pair_criterion(s),
                            score=-np.inf, error=0.)
                # Judging is the costly part: among many concepts, a step is judged when one in ten is gone.
                if k_now <= 64 or k_now <= .9*judged_at:
                    scores, judged_at = self._score(s, data, weights, judged), k_now
                    step.update(score=float(scores.mean()), scores=scores, error=float(scores.std()/np.sqrt(len(scores))))
                path.append(step)
                self._tell('levels', concepts=k_now, start=first_k, search=1 if start is None else 2,
                           score=step['score'] if np.isfinite(step['score']) else None)
                if np.isfinite(step['score']) and progress is not None and progress(step) is False:
                    return path
                if len(s['C']) == 1:
                    break
                frac = max(self.merge_fraction, 0.10) if (fast_numeric and k_now > 64) else self.merge_fraction
                s = self._generalize(s, data, weights, max(int(len(s['C'])*frac), 1))
                em_k = min(self.em_steps, 2) if (fast_numeric and k_now > 64) else self.em_steps
                s = self._em(s, data, weights, em_k)
        return path

    @staticmethod
    def _hard(t):
        result = np.zeros_like(t)
        result[np.arange(len(t)), t.argmax(1)] = 1
        return result

    def _above(self, s, data, weights, hard=False):
        """What a level gives to every row: membership, centre, dispersion, frequencies and impurity."""
        t = self._route(s, data, weights)[0]
        if hard:                                                 # as a partition: every row in its concept
            t = self._hard(t)
            s = self._statistics(t, data)
        cm = np.maximum(s['Cm'], 1e-12)
        centre = s['U']/cm
        variance = unbiased(np.maximum(s['Q']/cm-centre**2, 0), s['Cm'], np)
        variance = np.where(s['Cm'] > 1, np.maximum(variance, CONSTANT), self._prior(s)[0])
        size = np.zeros_like(s['N'])
        for block in self._blocks():
            size[:, block] = s['N'][:, block].sum(1, keepdims=True)
        frequency = (s['N']+self.kappa*self._prior(s)[1])/(size+self.kappa)
        above = s['PG']/np.maximum(s['C'], 1e-12)[:, None]
        impurity = np.empty_like(above)
        for place, block in enumerate(self._blocks()):
            members = s['N'][:, block].sum(1)
            own = unbiased(1-((s['N'][:, block]/np.maximum(members, 1e-12)[:, None])**2).sum(1), members, np)
            impurity[:, place] = np.where(members > 1, own, above[:, place])
        return t, t@centre, t@variance, t@frequency, t@impurity

    def _context(self, s, data, weights, hard=False):
        """The table as the next level sees it: every row minus the centre of its concept, with its scale.

        The root does the same with the mean and the deviation of the table. A behaviour that
        shows up in several concepts of this level is, seen from below, one and the same.
        """
        _, centre, variance, frequency, impurity = self._above(s, data, weights, hard)
        return (data[0]-centre*data[1], data[1], data[2], variance, frequency, impurity)

    @staticmethod
    def _most_general(steps):
        """The cut with the largest pair criterion; among near ties (TIE), the one with fewest concepts."""
        top = max(step['pair_criterion'] for step in steps)
        return min((step for step in steps if step['pair_criterion'] >= top-TIE*abs(top)), key=lambda step: step['k'])

    def _tell(self, phase, **facts):
        """What is happening now, for whoever follows the learning: the phase and its quantities."""
        if self.report is not None:
            self.report(dict(phase=phase, **facts))

    def _roots(self, base):
        """Frequencies and impurities of the table, and the grid of its numbers: the scale of the root."""
        observed = np.zeros(self.encoder.width)
        for block in self._blocks():
            observed[block] = max(base[2][:, block].sum(), 1)
        self.root_p = np.maximum(base[2].sum(0)/observed, 1e-12)
        self.root_g = np.array([1-(self.root_p[block]**2).sum() for block in self._blocks()])
        self.resolution = self._resolution(base)

    def fit(self, frame, labels=(), encoder=None, progress=None):
        self.category_regions = {}
        self.observed_targets = {}
        if len(frame) > self.refine_rows:                        # a large table is read a chunk at a time
            step = self.chunk_rows
            self._total = len(frame)
            scale = encoder or Encoder().fit(frame)              # the scale of the whole table, as in the fit
            rng = np.random.default_rng(self.seed)
            held = np.zeros(len(frame), bool)
            held[rng.choice(len(frame), max(1, len(frame)//5), replace=False)] = True
            body = frame.iloc[~held] if hasattr(frame, 'iloc') else frame[~held]
            judge = frame.iloc[held] if hasattr(frame, 'iloc') else frame[held]
            take = (lambda pos: body.iloc[pos:pos+step]) if hasattr(body, 'iloc') else (lambda pos: body[pos:pos+step])

            def read(skip=0):
                start = max(int(skip or 0), 0)
                return (take(pos) for pos in range(start, len(body), step))

            self.fit_chunks(read, labels, scale, progress, calibration=judge)
            self._add_held_rows(judge)                           # the fifth judges, then counts like every row
            return self
        self.labels = list(labels)
        self.encoder = encoder or Encoder().fit(frame)
        self.rows = len(frame)
        data = self.encoder.transform(frame)
        self._learn(data, progress)
        for label in self.labels:                               # a categorical label is read like an outcome
            if label in getattr(self.encoder, 'categories', {}):
                self._fit_table_outcome(label, frame, data)
        return self

    def _fit_table_outcome(self, label, frame, data):
        """The outcome of a table read in memory, counted and read as the text is.

        The label is counted row by row inside every level and inside the nested levels of the
        categorical columns, then read by the same head. The smoothing and the weight of the identity
        reading are chosen on a fifth of the rows held out of the counts: a table is small and
        in-sample they would always pick the finest reading.
        """
        names = list(self.encoder.categories[label])
        index = {str(value): i for i, value in enumerate(names)}
        values = frame[label].astype(str).map(lambda v: index.get(v, -1)).to_numpy(np.int64)
        if not (values >= 0).any():
            return None
        self.candidates = []
        basis = self._unit_simplex_basis(len(names)) if 2 <= len(names) <= 64 else None
        self.outcome = self._outcome_counts(len(names), basis=basis, label=label)
        rng = np.random.default_rng(self.seed)
        held = np.zeros(len(frame), bool)
        held[rng.choice(len(frame), max(1, len(frame)//5), replace=False)] = True
        judge = frame.iloc[held] if hasattr(frame, 'iloc') else frame[held]
        self._add_outcome(self._rows_at(data, ~held), values[~held])
        head = self._fit_outcome_head(label, names, self.outcome['counts'], self.outcome.get('identity'),
                                      None, None, [(judge, values[held])], cond=self.outcome.get('cond'))
        self._add_outcome(self._rows_at(data, held), values[held])         # every row counts once
        head = self._fit_outcome_head(label, names, self.outcome['counts'], self.outcome.get('identity'),
                                      None, None, [(judge, values[held])], chosen=self._chosen(head),
                                      cond=self.outcome.get('cond'))
        self.observed_targets = getattr(self, 'observed_targets', None) or {}
        self.observed_targets[label] = head
        getattr(self, 'category_regions', {}).pop(label, None)
        return head

    def _add_held_rows(self, judge):
        """The fifth a large table held out judges the reading first, then counts like every other row.

        The graph was learned while those rows were out of the stream; here their sums and their
        outcome enter every level once and the reading is rebuilt with the settings already chosen.
        """
        if not len(judge):
            return
        data = self.encoder.transform(judge)
        self._add_rows(data, self.train_weights)
        self.rows += len(judge)
        self._tell('learn', rows=int(self.rows), total=int(getattr(self, '_total', 0) or self.rows),
                   concepts=int(len(self.statistics['C'])),
                   levels=[int(len(level['mass'])) for level in (getattr(self, 'levels', None) or ())])
        for label in self.labels:
            if label not in getattr(self.encoder, 'categories', {}):
                continue
            head = (getattr(self, 'observed_targets', None) or {}).get(label)
            if head is None or not getattr(self, 'outcome', None) or not self.outcome.get('counts'):
                continue
            names = list(self.encoder.categories[label])
            index = {str(value): i for i, value in enumerate(names)}
            values = judge[label].astype(str).map(lambda v: index.get(v, -1)).to_numpy(np.int64)
            chosen = self._chosen(head)
            self._add_outcome(data, values)
            self.observed_targets[label] = self._fit_outcome_head(
                label, names, self.outcome['counts'], self.outcome.get('identity'), None, None,
                [(judge, values)], chosen=chosen, cond=self.outcome.get('cond'))

    def _outcome_counts(self, categories, basis=None, label=None):
        """Empty outcome counts: one matrix per level of the graph; conditional cross-moments when basis is given."""
        cond = self._init_cond_stats(basis, label=label) if basis is not None else None
        return dict(categories=int(categories),
                    counts=[np.zeros((len(level['mass']), int(categories)), np.float32) for level in self.levels],
                    total=[0]*len(self.levels), identity=None, cond=cond)

    @staticmethod
    def _rows_at(data, mask):
        return tuple(part[mask] for part in data)

    @staticmethod
    def _chosen(head):
        """What a reading chose, to rebuild it when more rows have been counted."""
        identity = head.get('identity') or {}
        cond = head.get('conditional') or {}
        return dict(evidence=head.get('evidence'), kappa=head.get('kappa'), graph=head.get('graph'), semantic_weight=head.get('semantic_weight'),
                    routing_power=head.get('routing_power', 1.),
                    identity_kappa=identity.get('kappa'), identity_weight=identity.get('weight'),
                    powers=cond.get('powers'), cond_lam=cond.get('lam'), cond_beta=float(cond.get('beta', 0.)),
                    transport=cond.get('transport', False))

    # ---- unified within-concept additive conditional operator ------------------
    @staticmethod
    def _unit_simplex_basis(n_classes):
        """Regular unit-norm centered simplex in R^{C x (C-1)} for tabular classification."""
        c = int(n_classes)
        if c < 2:
            return None
        H = np.zeros((c, c - 1), dtype=np.float64)
        for j in range(c - 1):
            H[:j + 1, j] = 1.0 / np.sqrt((j + 1) * (j + 2))
            H[j + 1, j] = -(j + 1) / np.sqrt((j + 1) * (j + 2))
        norms = np.linalg.norm(H, axis=1, keepdims=True)
        return (H / np.maximum(norms, 1e-12)).astype(np.float32)

    def _predictor_indices(self, label=None):
        """Observed predictor slices (numeric indices, categorical block slices) excluding labels."""
        excluded = set(self.labels)
        if label is not None:
            excluded.add(label)
        num = [j for j, name in enumerate(self.encoder.numeric) if name not in excluded]
        cat = [self.encoder.block(name) for name in self.encoder.categorical if name not in excluded]
        return num, cat

    def _predictor_matrix(self, data, label=None):
        """Observed standardized predictor matrix (N x D_p) excluding target labels."""
        num, cat = self._predictor_indices(label)
        if not cat and len(num) == data[0].shape[1]:
            arr = np.asarray(data[0])
            return arr if arr.dtype in (np.float32, np.float64) else arr.astype(np.float64)
        parts = []
        if num:
            parts.append(np.asarray(data[0][:, num], dtype=np.float64))
        for block in cat:
            parts.append(np.asarray(data[2][:, block], dtype=np.float64))
        if not parts:
            return np.zeros((len(data[0]), 0), dtype=np.float64)
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)

    def _cond_max_concepts(self, d, l_dim=None):
        """Maximum concept count for the conditional operator W_k, scaling automatically with hardware RAM."""
        d = max(int(d), 1)
        l_w = max(int(l_dim) if l_dim is not None else d, 1)
        budget = self._memory_budget_bytes()
        # Reserve up to 30% of memory_budget for Mxx + Mxy (including 1.8x temporary overlap during online promotion).
        cond_budget = max(135_000_000, int(0.30 * budget))
        per_concept = max(int(1.8 * 8 * d * (d + l_w)), 1)
        cap = max(32, cond_budget // per_concept)
        if int(self.max_concepts) > 0:
            cap = min(cap, max(int(self.max_concepts), 32))
        return int(cap)

    def _working_mu_x(self, label=None, basis_proj=None):
        """Predictor mean per working-level concept (K_work x d_c) from additive table statistics."""
        levels = list(getattr(self, 'levels', None) or ())
        if not levels:
            return None
        table = levels[-1].get('table')
        if not table or 'U' not in table or 'C' not in table:
            return None
        num, cat = self._predictor_indices(label)
        parts = []
        if num:
            cm = table.get('Cm')
            if cm is not None and cm.shape == table['U'].shape:
                denom = np.maximum(cm[:, num], 1e-12)
            else:
                denom = np.maximum(np.asarray(table['C'], dtype=np.float64)[:, None], 1e-12)
            mu_num = np.asarray(table['U'][:, num], dtype=np.float64) / denom
            empty = np.asarray(table['C'], dtype=np.float64) <= 1e-12
            if empty.any():
                mu_num[empty] = 0.0
            parts.append(mu_num)
        if cat:
            n_mat = table.get('N')
            if n_mat is None:
                return None
            c_den = np.maximum(np.asarray(table['C'], dtype=np.float64)[:, None], 1e-12)
            for block in cat:
                parts.append(np.asarray(n_mat[:, block], dtype=np.float64) / c_den)
        if not parts:
            return None
        mu = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
        if basis_proj is not None and mu.shape[1] == basis_proj.shape[0]:
            mu = mu.astype(np.float32, copy=False) @ np.asarray(basis_proj, dtype=np.float32)
        return mu.astype(np.float32)

    def _cond_level_index(self, d_eff=None, l_dim=None):
        """Hierarchy level holding the within-concept conditional operator W_k.

        Uses the finest hierarchy level whose concept count fits within ``_cond_max_concepts``
        (the working level itself whenever it fits, falling back to the finest eligible ancestor
        only once the working level outgrows the conditional RAM budget).
        """
        levels = list(getattr(self, 'levels', None) or ())
        if not levels:
            return -1
        if len(levels) == 1:
            return 0
        has_candidates = bool(getattr(self, 'candidates', None))
        k_cap = self._cond_max_concepts(d_eff if d_eff is not None else 64, l_dim=l_dim)
        k_last = int(len(levels[-1]['mass']))
        if k_last <= k_cap and not has_candidates:
            return len(levels) - 1
        pool = list(range(len(levels) - 1)) if has_candidates else list(range(len(levels)))
        bounded = [li for li in pool if int(len(levels[li]['mass'])) <= k_cap]
        if bounded:
            return bounded[-1]
        return min(pool, key=lambda li: int(len(levels[li]['mass'])))

    def _init_cond_stats(self, basis, label=None, level=None, k=None):
        """Allocate exact additive cross-moment accumulators (C, Ux, Uy, Mxx, Mxy) at level l_cond."""
        if basis is None:
            return None
        basis = np.asarray(basis, dtype=np.float32)
        if basis.ndim != 2 or basis.shape[1] < 1 or basis.shape[1] > 256:
            return None
        num, cat = self._predictor_indices(label)
        d_raw = len(num) + sum(block.stop - block.start for block in cat)
        if d_raw < 1 or d_raw > 2048:
            return None
        l_dim = int(basis.shape[1])
        proj = getattr(self, 'projection', None)
        b_cond = None
        if (label is None and not cat and proj is not None and proj.get('B_cond') is not None
                and proj['B_cond'].shape[0] == d_raw and proj['B_cond'].shape[1] < d_raw):
            b_cond = np.asarray(proj['B_cond'], dtype=np.float32)
            d = int(b_cond.shape[1])
        else:
            d = int(d_raw)
        li = self._cond_level_index(d_eff=d, l_dim=l_dim) if level is None else int(level)
        if li < 0:
            return None
        k_n = int(len(self.levels[li]['mass'])) if k is None else int(k)
        return dict(level=int(li), label=label, k=k_n, d=d, d_raw=d_raw, L=l_dim, basis=basis, B=b_cond,
                    C=np.zeros(k_n, dtype=np.float64),
                    Ux=np.zeros((k_n, d), dtype=np.float64),
                    Uy=np.zeros((k_n, l_dim), dtype=np.float64),
                    Mxx=np.zeros((k_n, d, d), dtype=np.float64),
                    Mxy=np.zeros((k_n, d, l_dim), dtype=np.float64),
                    prior_W=None, prior_map=None)

    def _add_cond_stats(self, cond, memberships, data, values, known, t_override=None):
        """Accumulate exact additive cross-moments for the conditional operator W_k."""
        if cond is None:
            return
        if t_override is None:
            if cond['level'] >= len(memberships):
                return
            t = memberships[cond['level']][known]
        else:
            t = t_override[known]
        x = self._predictor_matrix(data, label=cond.get('label'))[known]
        if not len(x):
            return
        b_cond = cond.get('B')
        if b_cond is not None:
            if x.shape[1] != b_cond.shape[0]:
                return
            x = (x.astype(np.float32, copy=False) @ b_cond).astype(np.float64)
        elif x.shape[1] != cond['d']:
            return
        y = values[known]
        basis = cond['basis']
        k_n = cond['k']
        if t.ndim == 2 and t.shape[1] != k_n:
            return
        use_hard = (t.ndim == 1 or getattr(self, 'projection', None) is not None or (k_n >= 8 and len(x) > 4096))
        if use_hard:
            z = t if t.ndim == 1 else t.argmax(1)
            order = np.argsort(z, kind='stable')
            zs = z[order]
            xs = x[order]
            ys = y[order]
            cuts = np.flatnonzero(np.r_[True, zs[1:] != zs[:-1], True])
            for idx in range(len(cuts) - 1):
                lo, hi = int(cuts[idx]), int(cuts[idx + 1])
                c_id = int(zs[lo])
                xk = xs[lo:hi]
                xk32 = xk.astype(np.float32, copy=False)
                yk32 = basis[ys[lo:hi]].astype(np.float32, copy=False)
                cond['C'][c_id] += hi - lo
                cond['Ux'][c_id] += xk.sum(0)
                cond['Uy'][c_id] += yk32.sum(0, dtype=np.float64)
                cond['Mxx'][c_id] += (xk32.T @ xk32).astype(np.float64)
                cond['Mxy'][c_id] += (xk32.T @ yk32).astype(np.float64)
        else:
            ye = basis[y].astype(np.float64, copy=False)
            cond['C'] += t.sum(0)
            cond['Ux'] += t.T @ x
            cond['Uy'] += t.T @ ye
            for c_id in range(k_n):
                w = t[:, c_id]
                if float(w.sum()) <= 1e-12:
                    continue
                wx = x * w[:, None]
                cond['Mxx'][c_id] += wx.T @ x
                cond['Mxy'][c_id] += wx.T @ ye

    def _solve_conditional(self, cond, lam, mu_work=None):
        """Empirical-Bayes closed-form ridge solution W_k = (S_xx,k + lam I)^{-1} (S_xy,k + lam W_prior,k)."""
        c = np.asarray(cond['C'], dtype=np.float64)
        k_n, d, l_dim = cond['k'], cond['d'], cond['L']
        n_tot = float(c.sum())
        if n_tot <= 1e-6:
            return None
        mu_x0 = cond['Ux'].sum(0) / n_tot
        mu_y0 = cond['Uy'].sum(0) / n_tot
        proj = getattr(self, 'projection', None)
        b_cond = cond.get('B')
        if b_cond is not None and proj is not None and proj.get('W0_cond') is not None and proj['W0_cond'].shape == (d, l_dim):
            w0 = np.asarray(proj['W0_cond'], dtype=np.float64)
        elif b_cond is None and proj is not None and proj.get('W0') is not None and proj['W0'].shape == (d, l_dim):
            w0 = np.asarray(proj['W0'], dtype=np.float64)
        else:
            sxx0 = cond['Mxx'].sum(0) - n_tot * np.outer(mu_x0, mu_x0)
            sxy0 = cond['Mxy'].sum(0) - n_tot * np.outer(mu_x0, mu_y0)
            w0 = np.linalg.solve(sxx0 + max(float(lam), 1.0) * np.eye(d), sxy0)
        prior_w = cond.get('prior_W')
        prior_map = cond.get('prior_map')
        use_parent = (prior_w is not None and prior_map is not None
                      and len(prior_map) == k_n and prior_w.shape[1:] == (d, l_dim))
        lam_f = float(lam)
        active = c > 1e-6
        mu_x = np.broadcast_to(mu_x0, (k_n, d)).copy()
        W = np.empty((k_n, d, l_dim), dtype=np.float64)
        if use_parent:
            W[:] = np.asarray(prior_w, dtype=np.float64)[np.asarray(prior_map, dtype=np.int64)]
        else:
            W[:] = w0[None, :, :]
        act_ids = np.flatnonzero(active)
        if len(act_ids):
            c_act = c[act_ids]
            mx = cond['Ux'][act_ids] / c_act[:, None]
            my = cond['Uy'][act_ids] / c_act[:, None]
            mu_x[act_ids] = mx
            eye = lam_f * np.eye(d, dtype=np.float64)
            # Chunked batched solve keeps peak temporary memory bounded even for large K_cond.
            step = max(1, min(128, 32_000_000 // max(8 * d * d, 1)))
            for s0 in range(0, len(act_ids), step):
                sl = slice(s0, s0 + step)
                ids = act_ids[sl]
                cs = c_act[sl]
                mxs = mx[sl]
                mys = my[sl]
                a_mat = cond['Mxx'][ids] - cs[:, None, None] * (mxs[:, :, None] * mxs[:, None, :]) + eye[None, :, :]
                rhs = cond['Mxy'][ids] - cs[:, None, None] * (mxs[:, :, None] * mys[:, None, :]) + lam_f * W[ids]
                W[ids] = np.linalg.solve(a_mat, rhs)
        b = np.einsum('kd,kdl->kl', mu_x, W)
        mw = None
        if mu_work is not None and mu_work.ndim == 2 and mu_work.shape[1] == d:
            mw = np.asarray(mu_work, dtype=np.float32)
        return dict(level=int(cond['level']), label=cond.get('label'), B=b_cond,
                    mu_x=mu_x.astype(np.float32), W=W.astype(np.float32), b=b.astype(np.float32),
                    mu_work=mw, basis=cond['basis'].astype(np.float32), lam=lam_f, beta=0.)

    def _ancestor_weights(self, weights, level, cache=None):
        """Transport the predictive leaf posterior along the actual graph edges."""
        from scipy import sparse
        for depth in range(len(self.levels) - 1, level, -1):
            edges = self.levels[depth].get('parents')
            if edges is None or edges.shape[1] != weights.shape[1]:
                return None
            # Usually one edge per child. Keep fractional parents fractional.
            # Cache the compact maps on the fitted reading for token-by-token
            # inference. A new reading gets its own cache, including on resume.
            matrix = cache.get(depth) if cache is not None else None
            if matrix is None:
                matrix = sparse.csr_matrix(edges) if np.count_nonzero(edges) < edges.size // 4 else edges
                if cache is not None:
                    cache[depth] = matrix
            weights = (matrix @ weights.T).T
        return weights

    def _conditional_theta(self, conditional, data, t_cond, t_work=None, chunk=1024):
        """Compute per-row natural parameter theta(x) = sum_c T_c(x) W_c^T (x - mu_center(x)).

        When the working level is finer than the conditional level and ``mu_work`` is present,
        each row is centered orthogonally around its working-level concept mean ``T_work @ mu_work``
        so the fine categorical head and the conditional operator decompose mean and local gradient.
        """
        x = self._predictor_matrix(data, label=conditional.get('label'))
        b_cond = conditional.get('B')
        if b_cond is not None and x.shape[1] == b_cond.shape[0]:
            x = x.astype(np.float32, copy=False) @ np.asarray(b_cond, dtype=np.float32)
        W = np.asarray(conditional['W'], dtype=np.float32)
        k_cond, _, l_dim = W.shape
        mu_work = conditional.get('mu_work')
        use_fine = (mu_work is not None and t_work is not None
                    and t_work.shape[1] == mu_work.shape[0] and mu_work.shape[1] == W.shape[1])
        b = None if use_fine else (
            np.asarray(conditional.get('b'), dtype=np.float32) if conditional.get('b') is not None
            else np.einsum('kd,kdl->kl', np.asarray(conditional['mu_x'], dtype=np.float32), W)
        )
        n = len(x)
        out = np.zeros((n, l_dim), dtype=np.float32)
        if not n:
            return out
        t32 = np.asarray(t_cond, dtype=np.float32)
        tw32 = np.asarray(t_work, dtype=np.float32) if use_fine else None
        mw32 = np.asarray(mu_work, dtype=np.float32) if use_fine else None
        if n == 1:
            # Keep the same positive responsibilities as the batched paths.
            # Even tiny weights can matter after the conditional tilt.
            x32 = x[0].astype(np.float32, copy=False)
            if use_fine:
                x32 = x32 - (tw32[0] @ mw32)
            w_row = t32[0]
            active = np.flatnonzero(w_row > 0.)
            if not len(active):
                active = np.array([int(w_row.argmax())])
            acc = np.zeros(l_dim, dtype=np.float32)
            if use_fine:
                for c_id in active:
                    acc += w_row[c_id] * (x32 @ W[c_id])
            else:
                for c_id in active:
                    acc += w_row[c_id] * (x32 @ W[c_id] - b[c_id])
            out[0] = acc
            return out
        if k_cond >= 32:
            # Sparse-concept path: O(active pairs) with zero (n, K, L) intermediate allocation.
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                xb = x[start:end].astype(np.float32, copy=False)
                if use_fine:
                    xb = xb - (tw32[start:end] @ mw32)
                tb = t32[start:end]
                rows_nz, cols_nz = np.nonzero(tb > 0.)
                if len(rows_nz) == 0:
                    rows_nz = np.arange(end - start, dtype=np.int64)
                    cols_nz = tb.argmax(axis=1)
                order = np.argsort(cols_nz, kind='stable')
                cs = cols_nz[order]
                rs = rows_nz[order]
                ws = tb[rs, cs]
                cuts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1], True])
                acc = np.zeros((end - start, l_dim), dtype=np.float32)
                for ci in range(len(cuts) - 1):
                    lo, hi = int(cuts[ci]), int(cuts[ci + 1])
                    cid = int(cs[lo])
                    r_sub = rs[lo:hi]
                    contrib = xb[r_sub] @ W[cid]
                    if not use_fine:
                        contrib = contrib - b[cid]
                    np.add.at(acc, r_sub, ws[lo:hi, None] * contrib)
                out[start:end] = acc
            return out
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            xb = x[start:end].astype(np.float32, copy=False)
            if use_fine:
                xb = xb - (tw32[start:end] @ mw32)
                xw = np.tensordot(xb, W, axes=([1], [1]))
            else:
                xw = np.tensordot(xb, W, axes=([1], [1])) - b[None, :, :]
            out[start:end] = np.einsum('nk,nkl->nl', t32[start:end], xw)
        return out

    def _joint_reading_step(self, weights, head, direction, y, basis, beta, tolerance,
                            extra=None, log_base=None):
        """One paired Fisher step. The extra direction must beat the nested reading too."""
        if len(y) <= 3:
            return None
        log_prior64 = np.log(np.maximum(np.asarray(head['prior'], np.float64).ravel(), 1e-300))
        use_f32 = len(log_prior64) > 256
        dt = np.float32 if use_f32 else np.float64
        log_prior = log_prior64.astype(dt)
        basis_t = np.ascontiguousarray(basis.T, dtype=dt)
        dir_arr = np.asarray(direction, dtype=dt)
        beta_dt = dt(beta)
        size = 4 if extra is not None else 3
        ex0 = np.asarray(extra[0], dtype=dt) if size == 4 else None
        ex1_t = np.ascontiguousarray(extra[1].T, dtype=dt) if size == 4 else None
        grad, fisher = np.zeros(size, dtype=np.float64), np.zeros((size, size), dtype=np.float64)

        def evaluate(proposals, derivatives=False):
            scores = {k: np.empty(len(y), dtype=np.float64) for k in proposals}
            for start in range(0, len(y), 256):
                sl = slice(start, start + 256)
                target = y[sl]
                rows = np.arange(len(target))
                if log_base is None:
                    log_ratio = self._mix_reading(np.asarray(weights[sl], dt), head['probability']).astype(dt, copy=False)
                    self._log_base_inplace(log_ratio)
                else:
                    log_ratio = np.array(log_base[sl], dtype=dt, copy=True)
                log_ratio -= log_prior
                tilt = (dir_arr[sl] @ basis_t)
                tilt *= beta_dt
                features = [log_ratio, tilt, log_prior]
                if size == 4:
                    features.append(ex0[sl] @ ex1_t)
                for k, params in proposals.items():
                    p0, p1, p2 = dt(params[0]), dt(params[1]), dt(params[2])
                    logits = np.multiply(log_ratio, p0)
                    logits += p1 * tilt
                    logits += p2 * log_prior
                    if k == 4:
                        logits += dt(params[3]) * features[3]
                    logits -= logits.max(axis=1, keepdims=True)
                    scores[k][sl] = logits[rows, target].astype(np.float64)
                    np.exp(logits, out=logits)
                    z = logits.sum(axis=1, dtype=np.float64)
                    scores[k][sl] -= np.log(np.maximum(z, 1e-300))
                    if derivatives:
                        logits /= np.maximum(z.astype(dt)[:, None], dt(1e-30))
                        means = np.empty((size, len(target)), dtype=np.float64)
                        for i, f in enumerate(features):
                            if i == 2:
                                means[2] = (logits @ log_prior).astype(np.float64)
                                grad[2] += float(np.sum(means[2] - log_prior64[target]))
                                pf = logits * log_prior[None, :]
                            else:
                                means[i] = np.einsum('ij,ij->i', logits, f).astype(np.float64)
                                grad[i] += float(np.sum(means[i] - f[rows, target].astype(np.float64)))
                                pf = logits * f
                            for j in range(i + 1):
                                if j == 2:
                                    dot_ij = float(np.sum((pf @ log_prior).astype(np.float64)))
                                else:
                                    dot_ij = float(np.vdot(pf, features[j]))
                                fisher[i, j] += dot_ij - float(means[i] @ means[j])
            return scores

        initial = np.array([1., 1., 1., 0.])
        base = evaluate({3: initial[:3]}, derivatives=True)[3]
        fisher += np.tril(fisher, -1).T
        proposals = {}
        for k in range(3, size + 1):
            h = fisher[:k, :k]
            if len(y) <= k or not np.isfinite(h).all():
                continue
            eig = np.linalg.eigvalsh(h)
            if eig[0] <= np.finfo(np.float32).eps * eig[-1]:
                continue
            params = initial[:k] - np.linalg.solve(h, grad[:k])
            if np.isfinite(params).all() and np.all(params > 0.):
                proposals[k] = params
        scores = evaluate(proposals) if proposals else {}
        chosen = None
        for k, score in scores.items():
            if not self._paired_accepts(score - base - k / len(y), tolerance=tolerance):
                continue
            if chosen is None or self._paired_accepts(score - scores[chosen] - (k - chosen) / len(y),
                                                       tolerance=tolerance):
                chosen = k
        if chosen is None:
            return None
        return tuple(map(float, proposals[chosen])), -float(scores[chosen].mean())

    def _refine_reading(self, weights, head, theta, y, solved, data, tolerance, log_base=None, innov_cache=None):
        stats = (getattr(self, 'outcome', None) or {}).get('innovation')
        if innov_cache is not None and 'residual' in innov_cache:
            residual = innov_cache['residual']
        else:
            residual = innovation.factor(stats, solved.get('B'))
            if innov_cache is not None:
                innov_cache['residual'] = residual
        if residual is None:
            extra = None
        else:
            if innov_cache is not None and 'coords' in innov_cache:
                coords = innov_cache['coords']
            else:
                coords = innovation.coordinates(data[0], residual)
                if innov_cache is not None:
                    innov_cache['coords'] = coords
            extra = (coords, residual['basis'])
        step = self._joint_reading_step(weights, head, theta, y, solved['basis'], solved['beta'],
                                        tolerance, extra=extra, log_base=log_base)
        if step is None:
            return None
        refined, loss = step
        a, b, c = refined[:3]
        solved['powers'] = (a, c)
        solved['beta'] *= b
        if len(refined) == 4:
            solved['innovation'] = dict(residual, strength=refined[3])
        return loss

    @staticmethod
    def _scale_graph(log_p, conditional, prior):
        powers = conditional.get('powers')
        if powers is not None:
            dt = log_p.dtype
            a, c = dt.type(powers[0]), dt.type(powers[1])
            log_p *= a
            lp = np.log(np.maximum(np.asarray(prior, np.float64).ravel(), 1e-300)).astype(dt)
            log_p += dt.type(c - a) * lp

    @staticmethod
    def _apply_conditional(probability, theta, conditional, chunk=256, prior=None):
        """Normalize the graph and prior contributions together with the local exponential tilt."""
        beta = float(conditional.get('beta', 0.))
        if beta <= 0. or not len(probability):
            return probability
        basis_t = np.ascontiguousarray(np.asarray(conditional['basis'], dtype=np.float32).T)
        n, v = probability.shape
        residual = conditional.get('innovation')
        if residual is not None:
            theta, coordinates = theta
        out = np.empty((n, v), dtype=np.float64)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            logits = np.log(np.maximum(probability[start:end], 1e-300))
            ConceptModel._scale_graph(logits, conditional, prior)
            logits += beta * (theta[start:end] @ basis_t)
            if residual is not None:
                logits += residual['strength'] * (coordinates[start:end] @ residual['basis'].T)
            top = logits.max(axis=1, keepdims=True)
            e = np.exp(logits - top)
            out[start:end] = e / np.maximum(e.sum(axis=1, keepdims=True), 1e-300)
        return out

    @staticmethod
    def _slice_sym_ctx(sym_ctx, idx):
        """Slice a generic symbolic context dict by integer indices or slice."""
        if sym_ctx is None:
            return None
        out = {}
        if sym_ctx.get('lags') is not None:
            n_cur = len(sym_ctx['lags'])
            out['lags'] = sym_ctx['lags'][idx]
        else:
            n_cur = 0
        if sym_ctx.get('traces') is not None:
            out['traces'] = [arr[idx] for arr in sym_ctx['traces']]
        if sym_ctx.get('state_h') is not None:
            out['state_h'] = sym_ctx['state_h'][idx]
        if '_traces_e_id' in sym_ctx:
            out['_traces_e_id'] = sym_ctx['_traces_e_id']
        if sym_ctx.get('doc_starts') is not None:
            out['doc_starts'] = sym_ctx['doc_starts'][idx]
        if sym_ctx.get('salience') is not None:
            out['salience'] = sym_ctx['salience']
        if sym_ctx.get('source_docs') is not None:
            out['source_docs'] = sym_ctx['source_docs']
            out['eos'] = sym_ctx.get('eos', 0)
            prev_sel = sym_ctx.get('sel')
            base_sel = np.arange(n_cur, dtype=np.int64) if prev_sel is None else np.asarray(prev_sel, dtype=np.int64)
            out['sel'] = base_sel[idx]
        return out

    def _disc_concept_weights(self, data, concept_level, rdata=None):
        """Compute concept responsibilities at ``concept_level`` for Concept-FiLM modulation."""
        lv_idx = int(concept_level)
        if lv_idx < 0:
            return None
        levels = self._graph_levels()
        if lv_idx >= len(levels):
            return None
        if rdata is None:
            rdata = self._project(data)
        weights = self._weights(0.)
        if lv_idx == 0 or getattr(self, 'above', None) is None:
            return self._route(levels[lv_idx], rdata, weights)[0].astype(np.float32)
        local = self._context(self.above, rdata, weights)
        return self._route(levels[lv_idx], local, weights)[0].astype(np.float32)

    @staticmethod
    def _materialize_sym_traces(disc_reading, sym_ctx, require_traces=False):
        """Precompute full-document causal state_h / traces ONCE on ``sym_ctx`` so chunked loops slice in O(1)."""
        if disc_reading is None or sym_ctx is None or sym_ctx.get('lags') is None:
            return sym_ctx
        state_layers = int(disc_reading.get('state_layers', 0))
        k_lags = int(disc_reading.get('k_lags', 0))
        horizons = tuple(disc_reading.get('horizons') or ())
        sal_horizons = tuple(disc_reading.get('sal_horizons') or ())
        sal_tau = float(disc_reading.get('sal_tau', 0.50))
        n_total = len(horizons) + len(sal_horizons)
        need_state = state_layers > 0 and sym_ctx.get('state_h') is None
        need_traces = (
            k_lags > 0 and n_total > 0
            and (sym_ctx.get('traces') is None or len(sym_ctx['traces']) != n_total)
            and (state_layers == 0 or require_traces
                 or int(disc_reading.get('skip_traces', 0)) > 0
                 or disc_reading.get('role_weights') is not None)
        )
        if not need_state and not need_traces:
            return sym_ctx

        out = dict(sym_ctx)
        E_cur = disc_reading['E']
        eos_id = int(sym_ctx.get('eos', disc_reading.get('eos', 0)))
        sel = sym_ctx.get('sel')

        if need_state:
            if sym_ctx.get('source_docs') is not None:
                h_parts = []
                for doc_ids, pos_idx in sym_ctx['source_docs']:
                    h_doc, _ = discriminative.extract_state_block(doc_ids, disc_reading)
                    h_parts.append(h_doc[pos_idx])
                full_h = np.vstack(h_parts)
                out['state_h'] = full_h[sel] if sel is not None else full_h
            else:
                lags = sym_ctx['lags']
                doc_starts = sym_ctx.get('doc_starts')
                if doc_starts is None:
                    doc_starts = np.zeros(len(lags), dtype=bool)
                    if len(doc_starts):
                        doc_starts[0] = True
                h_seq, _ = discriminative.extract_state_block(
                    lags[:, 0], disc_reading, doc_starts=doc_starts,
                )
                out['state_h'] = h_seq

        if need_traces:
            if sym_ctx.get('source_docs') is not None:
                sal = sym_ctx.get('salience')
                tr_parts = [[] for _ in range(n_total)]
                for doc_ids, pos_idx in sym_ctx['source_docs']:
                    _, tr_doc, _ = discriminative.extract_symbolic_block(
                        doc_ids, E_cur, sal, horizons=horizons, k_lags=k_lags, eos=eos_id,
                        sal_horizons=sal_horizons, sal_tau=sal_tau,
                    )
                    for hi, arr in enumerate(tr_doc):
                        tr_parts[hi].append(arr[pos_idx])
                full_tr = [np.vstack(parts) for parts in tr_parts]
                out['traces'] = [arr[sel] for arr in full_tr] if sel is not None else full_tr
            else:
                lags = sym_ctx['lags']
                doc_starts = sym_ctx.get('doc_starts')
                if doc_starts is None:
                    doc_starts = np.zeros(len(lags), dtype=bool)
                    if len(doc_starts):
                        doc_starts[0] = True
                traces = []
                if horizons:
                    traces.extend(discriminative.recompute_traces_from_lags(
                        E_cur, lags[:, 0], sym_ctx.get('salience'), doc_starts, horizons=horizons,
                    ))
                if sal_horizons:
                    traces.extend(discriminative.recompute_salient_traces_from_lags(
                        E_cur, lags[:, 0], sym_ctx.get('salience'), doc_starts,
                        horizons=sal_horizons, sal_tau=sal_tau, eos=eos_id,
                    ))
                out['traces'] = traces
        return out

    def _disc_theta(self, disc_reading, data, sym_ctx=None):
        """Compute natural parameters theta_disc(x, S) for a discriminative reading, or None if unavailable."""
        if disc_reading is None:
            return None
        state_layers = int(disc_reading.get('state_layers', 0))
        k_lags = int(disc_reading.get('k_lags', 0))
        d_num = int(disc_reading.get('d_num', 0))
        lags = traces = state_h = None
        if k_lags > 0 or state_layers > 0:
            if sym_ctx is None or sym_ctx.get('lags') is None:
                return None
            sym_ready = self._materialize_sym_traces(disc_reading, sym_ctx)
            lags = sym_ready['lags']
            traces = sym_ready.get('traces')
            state_h = sym_ready.get('state_h')
        if d_num > data[0].shape[1] or (not k_lags and not state_layers and d_num != data[0].shape[1]):
            return None
        x_num = data[0][:, -d_num:] if d_num > 0 else None
        if k_lags == 0 and state_layers == 0 and x_num is None:
            return None
        q_c = None
        if disc_reading.get('G') is not None:
            q_c = self._disc_concept_weights(data, disc_reading.get('concept_level', -1))
            if q_c is not None and q_c.shape[1] != disc_reading['G'].shape[0]:
                q_c = None
        return discriminative.compute_theta(
            disc_reading, lags=lags, traces=traces, state_h=state_h, x_num=x_num, q_concept=q_c,
        )

    def _calibrate_discriminative(self, weights, head, theta, y, conditional, persp_head, data, tolerance,
                                  disc_model, sym_ctx=None, log_base=None, max_rows=512, max_steps=6):
        """Calibrate single-normalization convex fusion (s_prior, s_graph, s_disc) via Newton-Fisher."""
        if disc_model is None or len(y) < 16 or int(getattr(disc_model, 'rows_seen', 0)) < 32:
            return None, None
        n = len(y)
        if max_rows and n > max_rows:
            sub = np.linspace(0, n - 1, int(max_rows), dtype=np.int64)
            y_s = y[sub]
            w_s = None if weights is None else weights[sub]
            lb_s = None if log_base is None else log_base[sub]
            data_s = self._rows_at(data, sub)
            sym_s = self._slice_sym_ctx(sym_ctx, sub)
            if isinstance(theta, tuple):
                th_s = (theta[0][sub], theta[1][sub])
            elif theta is not None:
                th_s = theta[sub]
            else:
                th_s = None
        else:
            y_s, w_s, lb_s, data_s, sym_s, th_s = y, weights, log_base, data, sym_ctx, theta
        g_lvs = self._graph_levels()
        out_cur = getattr(self, 'outcome', None)
        pref_lvl = (int(out_cur['disc_level']) if (isinstance(out_cur, dict) and 'disc_level' in out_cur)
                    else int(getattr(disc_model, 'concept_level', 0 if disc_model.k_concepts > 0 else -1)))
        c_lvl = (pref_lvl if (disc_model.k_concepts > 0 and 0 <= pref_lvl < len(g_lvs)
                              and len(g_lvs[pref_lvl]['C']) == disc_model.k_concepts) else -1)
        export = disc_model.export_reading(concept_level=c_lvl)
        # Ensure calibration uses fresh causal state_h/traces computed over disc_model's CURRENT weights
        if sym_s is not None and sym_s.get('lags') is not None and (export['horizons'] or export.get('state_layers', 0) > 0):
            sym_eval = dict(sym_s)
            if sym_eval.get('_traces_e_id') != (id(disc_model.E), int(disc_model.rows_seen)):
                sym_eval.pop('traces', None)
                sym_eval.pop('state_h', None)
        else:
            sym_eval = sym_s
        theta_d = self._disc_theta(export, data_s, sym_ctx=sym_eval)
        if theta_d is None:
            return None, None

        prior64 = np.asarray(head['prior'], dtype=np.float64).ravel()
        v_all = len(prior64)
        log_prior = np.log(np.maximum(prior64, 1e-300))
        has_cond = conditional is not None and float(conditional.get('beta', 0.)) > 0. and th_s is not None
        residual = conditional.get('innovation') if has_cond else None
        if has_cond and residual is not None:
            th_main, coords = th_s
        else:
            th_main, coords = th_s, None
        has_persp = bool(persp_head and persp_head.get('items') and getattr(self, 'perspectives', None))
        p_items = persp_head['items'] if has_persp else ()
        p_specs = [self.perspectives[int(it['index'])] for it in p_items] if has_persp else ()
        persp_readers = (
            [perspectives.prepare_tile_reader(spec, item, perspectives.route_topk(spec, data_s[0], temp=item['temp']))
             for spec, item in zip(p_specs, p_items)]
            if has_persp else ()
        )
        prob_obj = None if lb_s is not None else head.get('probability')
        tiled_prob = isinstance(prob_obj, _TiledReading)
        dt = np.float32 if v_all > 256 else np.float64

        def base_log_fn(cols):
            if lb_s is not None:
                logits = np.array(lb_s[:, cols], dtype=dt, copy=True)
            else:
                col_mat = self._reading_columns(prob_obj, cols) if (tiled_prob or len(cols) < v_all) else prob_obj
                logits = np.asarray(w_s.astype(dt, copy=False) @ col_mat.astype(dt, copy=False), dtype=dt)
                self._log_base_inplace(logits)
            if has_cond:
                if conditional.get('powers') is not None:
                    self._scale_graph(logits, conditional, prior64[cols])
                basis = np.ascontiguousarray(conditional['basis'][cols].T, dtype=dt)
                logits += dt(conditional['beta']) * (th_main.astype(dt, copy=False) @ basis)
                if residual is not None:
                    logits += dt(residual['strength']) * (
                        coords.astype(dt, copy=False) @ residual['basis'][cols].astype(dt, copy=False).T
                    )
            if has_persp:
                lp_c = log_prior[cols].astype(dt)
                pr_c = prior64[cols]
                logits -= lp_c
                logits *= dt(persp_head['s_base'])
                logits += dt(persp_head['s_prior']) * lp_c
                tile_cols = slice(int(cols[0]), int(cols[-1]) + 1) if len(cols) < v_all else None
                for item, reader in zip(p_items, persp_readers):
                    logits += dt(item['alpha']) * perspectives.read_tile_log_ratio(
                        reader, tile_cols, lp_c, pr_c, dtype=dt
                    )
            return logits

        res = discriminative.calibrate_fusion(
            base_log_fn, theta_d, export['E'], export['b'], y_s, prior64,
            tolerance=tolerance, tile_width=4096, max_steps=max_steps,
        )
        if res is None:
            return None, None
        (s_prior, s_graph, s_disc), fused_nll, _ = res
        export['s_prior'] = float(s_prior)
        export['s_graph'] = float(s_graph)
        export['s_disc'] = float(s_disc)
        return export, float(fused_nll)

    def _apply_reading(self, probability, theta, conditional, persp_head, data, prior,
                       chunk=256, disc_head=None, sym_ctx=None):
        """Single-normalization exponential family combining graph, conditional, innovation, perspectives, and discriminative EF."""
        has_cond = conditional is not None and float(conditional.get('beta', 0.)) > 0. and theta is not None
        has_persp = bool(persp_head and persp_head.get('items') and getattr(self, 'perspectives', None))
        theta_disc = (self._disc_theta(disc_head, data, sym_ctx=sym_ctx)
                      if (disc_head is not None and float(disc_head.get('s_disc', 0.)) > 0.) else None)
        has_disc = theta_disc is not None
        if not has_cond and not has_persp and not has_disc:
            return probability
        if not has_persp and not has_disc:
            return self._apply_conditional(probability, theta, conditional, chunk=chunk, prior=prior)
        n, v = probability.shape
        if not n:
            return probability
        prior64 = np.asarray(prior, dtype=np.float64).ravel()
        log_prior = np.log(np.maximum(prior64, 1e-300))
        basis_t = (np.ascontiguousarray(np.asarray(conditional['basis'], dtype=np.float32).T)
                   if has_cond else None)
        beta = float(conditional.get('beta', 0.)) if has_cond else 0.0
        residual = conditional.get('innovation') if has_cond else None
        if residual is not None:
            theta, coordinates = theta
        s_base = float(persp_head['s_base']) if has_persp else 1.0
        s_prior = float(persp_head['s_prior']) if has_persp else 1.0
        p_items = persp_head['items'] if has_persp else ()
        p_specs = [self.perspectives[int(it['index'])] for it in p_items] if has_persp else ()
        x_std = data[0]
        disc_E_t = np.ascontiguousarray(disc_head['E'].T, dtype=np.float32) if has_disc else None
        disc_b = np.asarray(disc_head['b'], dtype=np.float64) if has_disc else None
        role = None
        if has_disc and disc_head.get('role_weights') is not None:
            context = self._materialize_sym_traces(disc_head, sym_ctx)
            role = discriminative.role_query(disc_head, prior64, context)
        out = np.empty((n, v), dtype=np.float64)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            logits = np.log(np.maximum(probability[start:end], 1e-300))
            if has_cond:
                self._scale_graph(logits, conditional, prior64)
                logits += beta * (theta[start:end] @ basis_t)
                if residual is not None:
                    logits += residual['strength'] * (coordinates[start:end] @ residual['basis'].T)
            if has_persp:
                logits -= log_prior
                logits *= s_base
                logits += s_prior * log_prior
                xb = x_std[start:end]
                for spec, item in zip(p_specs, p_items):
                    routed = perspectives.route_topk(spec, xb, temp=item['temp'])
                    logits += float(item['alpha']) * perspectives.tile_log_ratio(
                        spec, item, routed, None, log_prior, prior64
                    )
            if has_disc:
                logits -= log_prior
                logits *= float(disc_head['s_graph'])
                logits += float(disc_head['s_prior']) * log_prior
                d_logits = (theta_disc[start:end] @ disc_E_t).astype(np.float64) + disc_b[None, :] - log_prior[None, :]
                logits += float(disc_head['s_disc']) * d_logits
                if role is not None:
                    for a in range(0, v, 4096):
                        cols = slice(a, min(a + 4096, v))
                        logits[:, cols] += discriminative.role_score(disc_head, role[start:end], cols)
            top = logits.max(axis=1, keepdims=True)
            e = np.exp(logits - top)
            out[start:end] = e / np.maximum(e.sum(axis=1, keepdims=True), 1e-300)
        return out

    def _calibrate_perspectives(self, weights, head, theta, y, conditional, data, tolerance,
                                log_base=None, persp_states=None, max_rows=1024, persp_cache=None, max_steps=2):
        """Calibrate complementary perspectives and fit convex log-linear PoE weights via Newton-Fisher.

        Uses 1-pass exact vocabulary-tiled streaming softmax + Fisher moments with pre-sliced
        CSC perspective readers so peak RAM stays <= 32 MB and runtime stays ~1-2s even at V=32,000.
        Accepts the multi-perspective reading only when it beats the calibrated primary reading
        by more than the paired 1-SE threshold plus an AIC optimism penalty ``df / n``.
        """
        specs = getattr(self, 'perspectives', None) or []
        if not specs or not persp_states or len(persp_states) != len(specs) or len(y) < 16:
            return None, None
        prior64 = np.asarray(head['prior'], dtype=np.float64).ravel()
        log_prior = np.log(np.maximum(prior64, 1e-300))
        y = np.asarray(y, dtype=np.int64)
        x_std = data[0]

        # 1. Select per-perspective (kappa, temp) on all calibration targets (observed columns only).
        if persp_cache is not None and 'cal_items' in persp_cache:
            cal_items = persp_cache['cal_items']
        else:
            cal_items = []
            for idx_p, (spec, st) in enumerate(zip(specs, persp_states)):
                counts_p = st.get('counts')
                if not counts_p or float(counts_p[-1].sum()) <= 0.:
                    continue
                cfg = perspectives.calibrate_perspective(spec, counts_p, x_std, y, prior64)
                cal_items.append(dict(index=idx_p, counts=counts_p, **cfg))
            if persp_cache is not None:
                persp_cache['cal_items'] = cal_items
        if not cal_items:
            return None, None

        # 2. Subsample up to max_rows evenly for full-vocabulary convex Newton-Fisher calibration.
        n_all = len(y)
        if n_all > max_rows:
            sel = np.linspace(0, n_all - 1, int(max_rows), dtype=np.int64)
        else:
            sel = np.arange(n_all, dtype=np.int64)
        y_s = y[sel]
        x_s = x_std[sel]
        n_s = len(y_s)
        m_cnt = len(cal_items)
        v_all = int(len(prior64))

        has_cond = conditional is not None and float(conditional.get('beta', 0.)) > 0. and theta is not None
        basis_full = (np.asarray(conditional['basis'], dtype=np.float32) if has_cond else None)
        beta = float(conditional.get('beta', 0.)) if has_cond else 0.0
        residual = conditional.get('innovation') if has_cond else None
        if has_cond:
            if residual is not None:
                th_s = np.ascontiguousarray(theta[0][sel], dtype=np.float32)
                co_s = np.ascontiguousarray(theta[1][sel], dtype=np.float32)
            else:
                th_s = np.ascontiguousarray(theta[sel], dtype=np.float32)
                co_s = None
        else:
            th_s, co_s = None, None
        w_s = None if log_base is not None else np.asarray(weights[sel], dtype=np.float32)
        lb_s = None if log_base is None else log_base[sel]
        prob_obj = None if log_base is not None else head['probability']
        powers = conditional.get('powers') if has_cond else None

        # Precompute top-k routing and CSC-sliced perspective readers ONCE across all Newton passes.
        if persp_cache is not None and 'readers' in persp_cache:
            readers = persp_cache['readers']
        else:
            readers = [
                perspectives.prepare_tile_reader(
                    specs[it['index']], it,
                    perspectives.route_topk(specs[it['index']], x_s, temp=it['temp']),
                )
                for it in cal_items
            ]
            if persp_cache is not None:
                persp_cache['readers'] = readers
        log_prior32 = log_prior.astype(np.float32)
        tile_v = min(v_all, max(512, min(4096, (16 << 20) // max(4 * n_s, 1))))
        cache_lrs = (n_s * v_all * m_cnt <= 20_000_000)
        if cache_lrs:
            tile_lr_cache = (persp_cache.setdefault('tile_lrs', {}) if persp_cache is not None else {})
        else:
            tile_lr_cache = None

        def _eval_batch(param_list, grad_idx=None):
            """1-pass exact vocabulary-tiled streaming softmax + optional exact Newton-Fisher moments."""
            n_prop = len(param_list)
            f_n = 2 + m_cnt
            m_max = [np.full(n_s, -np.inf, dtype=np.float64) for _ in range(n_prop)]
            z_sum = [np.zeros(n_s, dtype=np.float64) for _ in range(n_prop)]
            tgt_l = [np.zeros(n_s, dtype=np.float64) for _ in range(n_prop)]
            p32_list = [np.asarray(p, dtype=np.float32) for p in param_list]
            if grad_idx is not None:
                s1 = np.zeros((n_s, f_n), dtype=np.float64)
                s2 = np.zeros((n_s, f_n, f_n), dtype=np.float64)
                tgt_f = np.zeros((n_s, f_n), dtype=np.float64)
            else:
                s1 = s2 = tgt_f = None

            for c0 in range(0, v_all, tile_v):
                c1 = min(c0 + tile_v, v_all)
                cols = np.arange(c0, c1, dtype=np.int64)
                lp_c = log_prior32[c0:c1]
                pr_c = prior64[c0:c1]
                if lb_s is not None:
                    prim_lr = np.array(lb_s[:, c0:c1], dtype=np.float32, copy=True)
                else:
                    tile_p = self._reading_columns(prob_obj, cols)
                    prim_lr = np.asarray(w_s @ tile_p, dtype=np.float32)
                    self._log_base_inplace(prim_lr)
                if has_cond:
                    if powers is not None:
                        a_p, c_p = float(powers[0]), float(powers[1])
                        prim_lr *= np.float32(a_p)
                        prim_lr += np.float32(c_p - a_p) * lp_c
                    prim_lr += np.float32(beta) * (th_s @ basis_full[c0:c1].T)
                    if residual is not None:
                        prim_lr += np.float32(residual['strength']) * (co_s @ residual['basis'][c0:c1].T)
                prim_lr -= lp_c
                col_sel = slice(c0, c1) if v_all > tile_v else None
                if tile_lr_cache is not None and (c0, c1) in tile_lr_cache:
                    lrs = tile_lr_cache[(c0, c1)]
                else:
                    lrs = [
                        perspectives.read_tile_log_ratio(rdr, col_sel, lp_c, pr_c, dtype=np.float32)
                        for rdr in readers
                    ]
                    if tile_lr_cache is not None:
                        tile_lr_cache[(c0, c1)] = lrs
                hit = np.flatnonzero((y_s >= c0) & (y_s < c1))
                hit_col = (y_s[hit] - c0) if len(hit) else None

                for pk, p32 in enumerate(p32_list):
                    logits = np.multiply(prim_lr, p32[0])
                    logits += p32[1] * lp_c
                    for j, lr in enumerate(lrs):
                        if p32[2 + j] != 0.0:
                            logits += p32[2 + j] * lr
                    if len(hit):
                        tgt_l[pk][hit] = logits[hit, hit_col].astype(np.float64)
                    t_max = logits.max(axis=1).astype(np.float64)
                    logits -= t_max.astype(np.float32)[:, None]
                    np.exp(logits, out=logits)
                    t_z = logits.sum(axis=1, dtype=np.float64)
                    new_m = np.maximum(m_max[pk], t_max)
                    prev_sc = np.exp(m_max[pk] - new_m)
                    cur_sc = np.exp(t_max - new_m)
                    z_sum[pk] = z_sum[pk] * prev_sc + t_z * cur_sc
                    if pk == grad_idx:
                        s1 *= prev_sc[:, None]
                        s2 *= prev_sc[:, None, None]
                        feats = [prim_lr, lp_c] + lrs
                        if len(hit):
                            tgt_f[hit, 0] = prim_lr[hit, hit_col]
                            tgt_f[hit, 1] = lp_c[hit_col]
                            for j, lr in enumerate(lrs):
                                tgt_f[hit, 2 + j] = lr[hit, hit_col]
                        for a in range(f_n):
                            if a == 1:
                                s1[:, 1] += cur_sc * (logits @ lp_c).astype(np.float64)
                                qf = logits * lp_c[None, :]
                            else:
                                qf = logits * feats[a]
                                s1[:, a] += cur_sc * qf.sum(axis=1, dtype=np.float64)
                            for b in range(a + 1):
                                if b == 1:
                                    m2 = (qf @ lp_c).astype(np.float64)
                                else:
                                    m2 = np.einsum('ij,ij->i', qf, feats[b]).astype(np.float64)
                                s2[:, a, b] += cur_sc * m2
                    m_max[pk] = new_m

            scores_list = [
                tgt_l[pk] - (m_max[pk] + np.log(np.maximum(z_sum[pk], 1e-300)))
                for pk in range(n_prop)
            ]
            if grad_idx is None:
                return scores_list, None, None
            inv_z = 1.0 / np.maximum(z_sum[grad_idx], 1e-300)
            means = s1 * inv_z[:, None]
            grad = (means - tgt_f).sum(axis=0)
            hess = np.zeros((f_n, f_n), dtype=np.float64)
            for a in range(f_n):
                for b in range(a + 1):
                    hess[a, b] = float(np.sum(s2[:, a, b] * inv_z - means[:, a] * means[:, b]))
            hess += np.tril(hess, -1).T
            return scores_list, grad, hess

        def _clip_params(cand):
            out_p = np.asarray(cand, dtype=np.float64).copy()
            out_p[0] = float(np.clip(out_p[0], 0.05, 5.0))
            out_p[1] = float(np.clip(out_p[1], 0.05, 5.0))
            out_p[2:] = np.clip(out_p[2:], 0.0, 5.0)
            return out_p

        base_params = np.zeros(2 + m_cnt, dtype=np.float64)
        base_params[0] = 1.0
        base_params[1] = 1.0
        init_params = base_params.copy()
        init_params[2:] = 0.25

        # Pass 1: score baseline AND initial PoE point + exact Newton-Fisher moments in ONE pass.
        (base_scores, cur_scores), grad, hess = _eval_batch([base_params, init_params], grad_idx=1)
        base_loss = float(-base_scores.mean())
        cur_loss = float(-cur_scores.mean())
        params = init_params.copy()
        best_params, best_scores, best_loss = params.copy(), cur_scores, cur_loss
        if base_loss < best_loss:
            best_params, best_scores, best_loss = base_params.copy(), base_scores, base_loss

        # Up to max_steps Newton-Fisher passes (each evaluates full + half step simultaneously).
        n_steps = max(1, int(max_steps))
        for step_i in range(n_steps):
            h_reg = hess + 1e-2 * np.eye(len(params))
            if not np.isfinite(h_reg).all() or not np.isfinite(grad).all():
                break
            try:
                step = np.linalg.solve(h_reg, grad)
            except np.linalg.LinAlgError:
                break
            c1 = _clip_params(params - step)
            c2 = _clip_params(params - 0.5 * step)
            want_grad = (0 if step_i + 1 < n_steps else None)
            (sc1, sc2), g1, h1 = _eval_batch([c1, c2], grad_idx=want_grad)
            l1, l2 = float(-sc1.mean()), float(-sc2.mean())
            if np.isfinite(l1) and l1 <= l2 and l1 < cur_loss - 1e-5:
                params, cur_scores, cur_loss = c1, sc1, l1
                grad, hess = g1, h1
                if cur_loss < best_loss:
                    best_params, best_scores, best_loss = params.copy(), cur_scores, cur_loss
            elif np.isfinite(l2) and l2 < cur_loss - 1e-5:
                params, cur_scores, cur_loss = c2, sc2, l2
                if cur_loss < best_loss:
                    best_params, best_scores, best_loss = params.copy(), cur_scores, cur_loss
                break
            else:
                break

        # Prune negligible perspective weights and re-evaluate cleanly if any were dropped.
        active_mask = best_params[2:] >= 0.02
        if not active_mask.any():
            return None, None
        if not active_mask.all():
            best_params[2:][~active_mask] = 0.0
            (best_scores,), _, _ = _eval_batch([best_params], grad_idx=None)
            best_loss = float(-best_scores.mean())
        n_active = int(active_mask.sum())
        df = 2 + n_active
        if not self._paired_accepts(best_scores - base_scores - df / n_s, tolerance=tolerance):
            return None, None
        chosen_items = []
        for j, it in enumerate(cal_items):
            if best_params[2 + j] >= 0.02:
                chosen_items.append(dict(
                    index=int(it['index']),
                    alpha=float(best_params[2 + j]),
                    kappa=float(it['kappa']),
                    temp=float(it['temp']),
                    counts=it['counts'],
                    stats=it['stats'],
                ))
        return dict(s_base=float(best_params[0]), s_prior=float(best_params[1]), items=chosen_items), best_loss

    @staticmethod
    def _log_base_inplace(probability):
        """Keep representable tail probabilities. Apply the inference floor in log space.

        The inference floor itself rounds to zero in float32. Taking the log
        first lets even sparse vocabulary tiles use the same finite fallback.
        """
        with np.errstate(divide='ignore'):
            np.log(probability, out=probability)
        np.maximum(probability, np.log(1e-300), out=probability)

    @staticmethod
    def _conditional_grid(cond, large):
        if large:
            ridge = (50., 150., 400., 1200.) if cond.get('B') is not None else (100., 400., 1600., 4000.)
            return ridge, (4., 8., 12., 16., 20., 24.), 1.
        return (1., 5., 20., 100.), (0.5, 1., 2., 4., 8.), 1.2

    def _calibrate_conditional(self, weights, probability, directions, y, basis, betas, tol, log_base=None):
        """Compare every ridge and tilt on all held events with one tiled normalization."""
        base = np.empty(len(y))
        scores = {(lam, beta): np.empty(len(y)) for lam in directions for beta in betas}
        prob = (None if log_base is not None else
                (probability if isinstance(probability, _TiledReading)
                 else np.asarray(probability, dtype=np.float32)))
        basis_t = np.ascontiguousarray(basis.T, dtype=np.float32)
        for start in range(0, len(y), 256):
            sl = slice(start, start + 256)
            if log_base is not None:
                p = log_base[sl]
                rows = np.arange(len(p))
            else:
                w = np.array(weights[sl], dtype=np.float32, copy=True)
                # Prevent subnormal BLAS inputs. For exceptionally rare targets
                # recover the log score from the original double precision weights.
                w[w < np.finfo(np.float32).tiny] = 0.
                p = self._mix_reading(w, prob)
                rows = np.arange(len(p))
                rare = p[rows, y[sl]] < np.finfo(np.float32).tiny
                self._log_base_inplace(p)
                if rare.any():
                    exact = np.einsum('ij,ji->i', weights[sl][rare], self._reading_columns(probability, y[sl][rare]))
                    p[rows[rare], y[sl][rare]] = np.log(np.maximum(exact, 1e-300))
            base[sl] = p[rows, y[sl]]
            for lam, theta in directions.items():
                values = self._conditional_grid_ll(p, theta[sl], y[sl], basis_t, betas)
                for beta in betas:
                    scores[lam, beta][sl] = values[beta]
        winner = max(scores, key=lambda pair: scores[pair].mean())
        return winner if self._paired_accepts(scores[winner] - base, tolerance=tol) else None

    @staticmethod
    def _conditional_grid_ll(log_p, theta, targets, basis_t, betas, chunk=256):
        """Normalized log scores for all tilts on the identical base and rows."""
        n = len(targets)
        out = {b: np.empty(n, dtype=np.float64) for b in betas}
        for start in range(0, n, chunk):
            sl = slice(start, start + chunk)
            raw = theta[sl] @ basis_t
            rows = np.arange(len(raw))
            for b in betas:
                logits = np.multiply(raw, np.float32(b))
                logits += log_p[sl]
                logits -= logits.max(axis=1, keepdims=True)
                target = logits[rows, targets[sl]].astype(np.float64)
                np.exp(logits, out=logits)
                out[b][sl] = target - np.log(logits.sum(axis=1, dtype=np.float64))
        return out

    def _set_statistics(self, statistics):
        """Install the working-level statistics and keep the last level's description in step."""
        changed = (getattr(self, 'statistics', None) is not None
                   and len(statistics['C']) != len(self.statistics['C']))
        self.statistics = statistics
        if changed and getattr(self, 'levels', None):
            last = self.levels[-1]
            if last.get('statistics') is not None:
                last['statistics'] = statistics
                last['table'] = statistics
                last['concepts'] = len(statistics['C'])
                last['mass'] = statistics['C'] / max(float(statistics['C'].sum()), 1e-12)

    @staticmethod
    def _paired_accepts(gain, tolerance=1.):
        """Paired 1-SE rule: accept when the mean gain beats its paired standard error."""
        gain = np.asarray(gain, np.float64)
        if len(gain) < 2:
            return False
        se = float(gain.std(ddof=1) / np.sqrt(len(gain) - 1))
        return bool(gain.mean() > tolerance * se)

    @staticmethod
    def _is_sparse_counts(c):
        from scipy import sparse
        return sparse.issparse(c)

    @staticmethod
    def _empty_counts(k, n_cats):
        if int(n_cats) > 256:
            from scipy import sparse
            return sparse.csr_matrix((int(k), int(n_cats)), dtype=np.float32)
        return np.zeros((int(k), int(n_cats)), dtype=np.float64)

    @staticmethod
    def _count_mass_distinct(c):
        from scipy import sparse
        if sparse.issparse(c):
            csr = c if isinstance(c, sparse.csr_matrix) else c.tocsr()
            mass = np.asarray(csr.sum(axis=1), dtype=np.float64).ravel()
            distinct = np.diff(csr.indptr).astype(np.int64)
            return mass, distinct
        arr = np.asarray(c)
        return np.asarray(arr.sum(1, dtype=np.float64), dtype=np.float64), (arr > 1e-9).sum(1)

    @staticmethod
    def _count_col_sums(c):
        from scipy import sparse
        if sparse.issparse(c):
            return np.asarray(c.sum(axis=0), dtype=np.float64).ravel()
        return np.asarray(c, dtype=np.float64).sum(0)

    @staticmethod
    def _count_slice_cols(c, cols, dt=np.float64):
        from scipy import sparse
        if sparse.issparse(c):
            return np.asarray(c[:, cols].toarray(), dtype=dt)
        return np.asarray(c[:, cols], dtype=dt)

    @staticmethod
    def _count_merge_pair(c, i, j):
        from scipy import sparse
        if sparse.issparse(c):
            # A row coarsening is a sparse linear map. LIL would box every
            # nonzero count in the vocabulary as individual Python objects.
            cols = np.arange(c.shape[0])
            rows = cols.copy()
            rows[j] = i
            rows[rows > j] -= 1
            merge = sparse.csr_matrix((np.ones(len(cols), dtype=c.dtype), (rows, cols)),
                                      shape=(len(cols) - 1, len(cols)))
            out = merge @ c
            out.eliminate_zeros()
            out.sort_indices()
            return out
        arr = np.asarray(c, np.float64).copy()
        arr[i] = arr[i] + arr[j]
        return np.delete(arr, j, axis=0)

    @staticmethod
    def _parent_operator(parents):
        """Compile a fixed parent matrix once per reading, before tiling."""
        from scipy import sparse
        mat = np.asarray(parents)
        nonzero = np.count_nonzero(mat)
        if nonzero == mat.shape[1] and mat.shape[0]:
            ids = mat.argmax(axis=0)
            if np.all(mat[ids, np.arange(len(ids))] == 1.):
                return ids
        if mat.size > 4096 and nonzero < mat.size // 4:
            return sparse.csc_matrix(mat)
        return mat

    @staticmethod
    def _apply_parents(p_mat, reading, dt):
        from scipy import sparse
        if sparse.issparse(p_mat):
            return p_mat.T.astype(dt, copy=False) @ np.asarray(reading, dtype=dt)
        if p_mat.ndim == 1:
            return np.asarray(reading[p_mat], dtype=dt)
        return np.asarray(p_mat, dtype=dt).T @ reading

    @staticmethod
    def _add_counts_into(c, dest, dt):
        from scipy import sparse
        if sparse.issparse(c):
            coo = c.tocoo()
            if coo.nnz:
                dest[coo.row, coo.col] += coo.data.astype(dt, copy=False)
            return dest
        dest += np.asarray(c, dtype=dt)
        return dest

    def _flush_outcome_counts(self):
        """Consolidate buffered sparse outcome increments into each level's CSR count matrix."""
        out = getattr(self, 'outcome', None)
        if out is None:
            return
        buf = out.get('_buf')
        if not buf:
            return
        from scipy import sparse
        n_cats = int(out['categories'])
        owners_per_lv = buf['owners']
        vals_list = buf['vals']
        if vals_list:
            y_all = np.concatenate(vals_list) if len(vals_list) > 1 else vals_list[0]
            if len(y_all):
                ones = np.ones(len(y_all), dtype=np.float32)
                for li, own_chunks in enumerate(owners_per_lv):
                    if li < len(out['counts']) and own_chunks:
                        own_all = np.concatenate(own_chunks) if len(own_chunks) > 1 else own_chunks[0]
                        k_li = int(out['counts'][li].shape[0])
                        delta = sparse.csr_matrix((ones, (own_all, y_all)), shape=(k_li, n_cats), dtype=np.float32)
                        out['counts'][li] = out['counts'][li] + delta
                persp_buf = buf.get('persp')
                if persp_buf and getattr(self, 'perspectives', None) and out.get('perspectives'):
                    perspectives.flush_counts(self.perspectives, out['perspectives'], persp_buf, y_all, n_cats)
        cand_buf = buf.get('cand')
        if cand_buf and self.candidates:
            cy_list = cand_buf.get('vals') or []
            if cy_list:
                cy_all = np.concatenate(cy_list) if len(cy_list) > 1 else cy_list[0]
                if len(cy_all):
                    ones_c = np.ones(len(cy_all), dtype=np.float32)
                    for ci, own_chunks in enumerate(cand_buf.get('owners') or ()):
                        if ci < len(self.candidates) and own_chunks:
                            own_all = np.concatenate(own_chunks) if len(own_chunks) > 1 else own_chunks[0]
                            k_ci = int(self.candidates[ci]['counts'].shape[0])
                            delta = sparse.csr_matrix((ones_c, (own_all, cy_all)), shape=(k_ci, n_cats), dtype=np.float32)
                            self.candidates[ci]['counts'] = self.candidates[ci]['counts'] + delta
        out['_buf'] = None

    def _head_rows(self):
        return [head for head in getattr(self, 'observed_targets', {}).values() if 'counts' in head]

    def _head_parents(self):
        """The parent matrices of the levels above the working one, from the general down."""
        return [np.asarray(level.get('parents'), np.float64)
                for level in (getattr(self, 'levels', None) or ())[1:]]

    def _tile_width(self, head):
        """Keep small dense caches. Bound the scratch space of a large sparse reading."""
        if not self._is_sparse_counts(head['counts']):
            return 0
        k, v = head['counts'].shape
        budget = min(64 << 20, self._memory_budget_bytes() // 16)
        if 4 * k * v <= budget:
            return 0
        largest = max([k] + [part['counts'].shape[0] for part in head.get('shallow', ())])
        return max(1, budget // (16 * largest))

    def _prepare_reading(self, head):
        width = self._tile_width(head)
        if not width:
            return self._head_read(head)
        reading = _TiledReading(head, width)
        reading.parents = ([self._parent_operator(p) for p in self._head_parents()]
                           if head.get('shallow') and head.get('graph', True) else None)
        if (head.get('target_sum') is not None and head.get('embeddings') is not None
                and head.get('semantic_weight', 1.) > 0):
            # One partition function over ALL categories, never a softmax per tile.
            z = np.zeros((reading.shape[0], 1))
            for cols in reading.tiles():
                z += self._head_read(head, cols, parents=reading.parents, normalizing=True)
            reading.normalizer = np.maximum(z, 1e-30)
        return reading

    def _reading_columns(self, probability, columns):
        if isinstance(probability, _TiledReading):
            return self._head_read(probability.head, columns, parents=probability.parents,
                                   normalizer=probability.normalizer)
        return probability[:, columns]

    def _active_reading(self, head, active):
        """For a short prompt or an inspected node, read just its exact ancestry."""
        def rows(part, ids):
            return {key: part[key][ids] for key in ('counts', 'mass', 'distinct')}

        sub = dict(head, **rows(head, active))
        if head.get('target_sum') is not None:
            sub['target_sum'] = head['target_sum'][active]
        shallow = head.get('shallow') or []
        parents = []
        if shallow and head.get('graph', True):
            sub['shallow'] = []
            for part, parent in zip(reversed(shallow), reversed(self._head_parents())):
                incoming = parent[:, active]
                active = np.flatnonzero(incoming.any(axis=1))
                if len(active) > 64:
                    return None  # dense ancestry, use column tiles
                parents.insert(0, incoming[active])
                sub['shallow'].insert(0, rows(part, active))
        return self._head_read(sub, parents=parents)

    @contextmanager
    def repeated_predictions(self, label, directory):
        """Reuse the fixed categorical law for one read-only series of predictions.

        Keep only one vocabulary tile in RAM. The temporary file is private to
        this snapshot and is never part of a checkpoint. Without scratch space
        we can still read the same law directly from the sufficient statistics.
        """
        head = getattr(self, 'observed_targets', {}).get(label) or getattr(self, '_live_head', None)
        if not head or '_fixed_mix' in head:
            yield
            return
        reading = head.get('probability')
        if head.get('lazy') and self._tile_width(dict(counts=head['lv_stats'][-1][0])):
            reading = self._live_reading(head)
        if not isinstance(reading, _TiledReading):
            yield
            return

        def mix(weights):
            # Preserve the live reader's per-observation pruning and precision.
            if head.get('lazy'):
                from scipy import sparse
                weights = self._live_weights(weights)
                if np.count_nonzero(weights) < weights.size // 4:
                    weights = sparse.csr_matrix(weights)
            result = np.empty((weights.shape[0], reading.shape[1]), dtype=weights.dtype)
            for start, offset, shape, dtype in panels:
                tile = np.empty(shape, dtype=dtype)
                stream.seek(offset)
                if stream.readinto(tile) != tile.nbytes:
                    raise OSError('Incomplete temporary categorical reading')
                result[:, start:start + shape[1]] = weights @ tile
                del tile
            return result

        stream = None
        try:
            try:
                # Use the job volume. Container /tmp may be a small RAM disk.
                if 8 * reading.shape[0] * reading.shape[1] > disk_usage(directory).free // 2:
                    raise OSError('Insufficient scratch space')
                stream = TemporaryFile(dir=directory, buffering=0)
                panels = []
                for cols in reading.tiles():
                    tile = np.ascontiguousarray(self._reading_columns(reading, cols))
                    panels.append((int(cols[0]), stream.tell(), tile.shape, tile.dtype))
                    if stream.write(tile) != tile.nbytes:
                        raise OSError('Incomplete temporary categorical reading')
                    del tile
                stream.flush()
                head['_fixed_mix'] = mix
            except OSError:
                if stream is not None:
                    stream.close()
                    stream = None
            yield
        finally:
            head.pop('_fixed_mix', None)
            if stream is not None:
                stream.close()

    def _mix_reading(self, weights, probability):
        if not isinstance(probability, _TiledReading):
            return weights @ probability
        active = np.flatnonzero(weights.any(axis=0))
        if 0 < len(active) <= 64:
            rows = self._active_reading(probability.head, active)
            if rows is not None:
                return weights[:, active] @ rows
        result = np.empty((len(weights), probability.shape[1]), dtype=weights.dtype)
        for cols in probability.tiles():
            tile = self._reading_columns(probability, cols)
            result[:, cols[0]:cols[-1] + 1] = weights @ tile
        return result

    def _head_read(self, head, columns=None, graph=None, parents=None, *, normalizing=False, normalizer=None):
        """Read the target along the graph: every level leans on the reading of the level above.

        Level 1 leans on the frequency of the table; a concept of a deeper level leans on the
        mixture of the readings of its parents (``levels[i]['parents']``), the same law by which
        the geometry of a concept shrinks to the level above (``_prior``). A concept the model
        has just grown therefore starts from what its parents already remember, not from the
        plain frequency of the table. The strength of that leaning is the one of the whole model,
        ``categorical_reading``: ``kappa`` pseudo-rows for each value a concept has seen, so the
        share of the prior follows the counts as they accumulate (with a fixed number of
        pseudo-rows a concept holding a hundred thousand counts would be read almost raw, which a
        32 000-valued outcome cannot afford). With a single level the prior is the frequency of
        the table, exactly as before. ``graph=False`` reads toward the frequency of the table
        even when the levels above exist: the recalibration may prefer the plain prior while
        the counts are thin. ``columns`` restricts the reading to those categories.
        """
        kappa = head['kappa']
        semantic, embeddings = head.get('target_sum'), head.get('embeddings')
        weight = float(head.get('semantic_weight', 1.))
        use_semantic = semantic is not None and embeddings is not None and weight > 0.
        tiled = normalizing or normalizer is not None
        if columns is not None and use_semantic and not tiled:
            if self._tile_width(head) and parents is None:
                reading = self._prepare_reading(head if graph is None else dict(head, graph=graph))
                return self._reading_columns(reading, columns)
            return self._head_read(head, columns=None, graph=graph, parents=parents)[:, np.asarray(columns, np.int64)]
        c_head = head['counts']
        is_sparse = self._is_sparse_counts(c_head)
        f32 = ((is_sparse or np.asarray(c_head).dtype == np.float32) and columns is None)
        dt = np.float32 if f32 or tiled else np.float64
        col_inv = None
        if columns is None:
            prior = np.asarray(head['prior'], dt)
            n_cols = int(prior.shape[0])
        else:
            columns = np.asarray(columns, np.int64)
            if len(columns) > 64:
                uniq_cols, col_inv = np.unique(columns, return_inverse=True)
                if len(uniq_cols) < len(columns):
                    columns = uniq_cols
                else:
                    col_inv = None
            prior = np.asarray(head['prior'], dt)[columns]
            n_cols = int(len(columns))
        shallow = head.get('shallow') or []
        graph = bool(head.get('graph', True)) if graph is None else bool(graph)
        if shallow and graph:
            parents = ([self._parent_operator(p) for p in self._head_parents()]
                       if parents is None else parents)
            for i, part in enumerate(shallow):
                c_part = part['counts']
                m_part = np.asarray(part['mass'], dt)
                d_part = np.asarray(part['distinct'], dt)
                w_part = np.asarray(kappa, dt) * np.maximum(d_part, dt(1.))
                if columns is None and self._is_sparse_counts(c_part):
                    if prior.ndim == 1 or prior.shape[0] != c_part.shape[0]:
                        reading = np.broadcast_to(prior, (c_part.shape[0], n_cols)).astype(dt, copy=True)
                    else:
                        reading = prior if prior.flags.writeable else prior.copy()
                    reading *= w_part
                    self._add_counts_into(c_part, reading, dt)
                    reading /= (m_part + w_part)
                else:
                    c_arr = (self._count_slice_cols(c_part, columns, dt) if columns is not None
                             else np.asarray(c_part, dt))
                    reading = (c_arr + w_part * prior) / (m_part + w_part)
                next_prior = self._apply_parents(parents[i], reading, dt)
                del reading
                prior = next_prior
        if use_semantic:
            # The target basis reads the followers of a concept as a strictly positive normalized
            # exponential-family distribution over the whole vocabulary, then counts refine it.
            basis = np.asarray(embeddings, dt)
            sem_mu = np.asarray(semantic, dt) / np.maximum(np.asarray(head['mass'], dt), dt(1e-12))
            if tiled:
                score = np.clip(dt(weight) * (sem_mu @ basis[columns].T), -30., 30.)
                prior = prior * np.exp(score)
                if normalizing:
                    return prior.sum(axis=1, keepdims=True, dtype=np.float64)
                prior /= normalizer
            elif f32 and columns is None:
                k_sem = sem_mu.shape[0]
                if prior.ndim == 1 or prior.shape[0] != k_sem or not prior.flags.writeable:
                    prior = np.broadcast_to(prior, (k_sem, n_cols)).astype(np.float32, copy=True)
                for s0 in range(0, k_sem, 128):
                    s1 = min(s0 + 128, k_sem)
                    sc = np.clip(np.float32(weight) * (sem_mu[s0:s1] @ basis.T), np.float32(-30.), np.float32(30.))
                    np.exp(sc, out=sc)
                    sc *= prior[s0:s1]
                    sc /= np.maximum(sc.sum(-1, keepdims=True), np.float32(1e-30))
                    prior[s0:s1] = sc
            else:
                score = np.clip(dt(weight) * (sem_mu @ basis.T), dt(-30.), dt(30.))
                prior = prior * np.exp(score)
                prior = prior / np.maximum(prior.sum(-1, keepdims=True), dt(1e-30 if f32 else 1e-300))
        m_last = np.asarray(head['mass'], dt)
        d_last = np.asarray(head['distinct'], dt)
        if f32:
            w_last = np.float32(kappa) * np.maximum(d_last, np.float32(1.))
            if prior.ndim == 1 or prior.shape[0] != c_head.shape[0] or not prior.flags.writeable:
                out = np.broadcast_to(prior, (c_head.shape[0], n_cols)).astype(np.float32, copy=True)
            else:
                out = prior
            out *= w_last
            self._add_counts_into(c_head, out, np.float32)
            out /= (m_last + w_last)
            return out
        c_last = (self._count_slice_cols(c_head, columns, dt) if columns is not None
                  else np.asarray(c_head, np.float64))
        res = categorical_reading(c_last, m_last, d_last, prior, kappa, np)
        return res[:, col_inv] if col_inv is not None else res

    # ---- identity levels: the categorical columns of the table, nested ----
    def _identity_columns(self, label=None):
        """The categorical columns of the table as one nested hierarchy: one level per prefix."""
        categories = getattr(self.encoder, 'categories', None) or {}
        return [c for c in getattr(self.encoder, 'categorical', ())
                if c not in self.labels and c != label and c in categories]

    def _identity_cells(self, frame, columns):
        """Cell of every row at each identity level (base-NB code of the prefix labels, -1 when unknown)."""
        ok = np.ones(len(frame), bool)
        cells, cell = [], None
        for column in columns:
            categories = list(self.encoder.categories[column])
            values = (frame[column].astype(str).to_numpy() if column in frame
                      else np.full(len(frame), '', dtype=object))
            if categories:
                pos = np.clip(np.searchsorted(np.asarray(categories), values.astype(str)), 0, len(categories) - 1)
                code = np.where(np.asarray(categories)[pos] == values.astype(str), pos, -1).astype(np.int64)
            else:
                code = np.full(len(frame), -1, np.int64)
            ok = ok & (code >= 0)
            cell = code if cell is None else cell * max(len(categories), 1) + code
            cells.append(np.where(ok, cell, -1))
        return cells

    @staticmethod
    def _merge_two(ka, ca, kb, cb):
        keys = np.union1d(ka, kb)
        counts = np.zeros(len(keys), np.float64)
        counts[np.searchsorted(keys, ka)] += ca
        counts[np.searchsorted(keys, kb)] += cb
        return keys, counts

    @classmethod
    def _merged_counts(cls, parts):
        parts = [part for part in parts if part is not None and len(part[0])]
        while len(parts) > 1:
            merged = [cls._merge_two(*a, *b) for a, b in zip(parts[0::2], parts[1::2])]
            if len(parts) % 2:
                merged.append(parts[-1])
            parts = merged
        return parts[0] if parts else (np.zeros(0, np.int64), np.zeros(0, np.float64))

    def _identity_codes(self, data, columns):
        """Cell of every encoded row at each identity level, read from the one-hot columns of the encoder."""
        onehot = data[2]
        ok = np.ones(len(onehot), bool)
        cells, cell = [], None
        for column in columns:
            part = onehot[:, self.encoder.block(column)]
            code = part.argmax(1).astype(np.int64)
            ok = ok & (part.sum(1) > 0)
            cell = code if cell is None else cell*max(part.shape[1], 1) + code
            cells.append(np.where(ok, cell, -1))
        return cells

    def _identity_head(self, parts, columns, categories, prior, targets, against=None, chosen=None):
        """Build the sparse identity reading and choose its smoothing on the validation rows.

        With ``against`` (the probability the graph's concepts give to the same rows) the weight of
        the identity reading in the mixture is chosen on those rows too: one is the whole reading when
        the identity levels know the answer, zero leaves it to the concepts. ``chosen`` keeps a
        smoothing and a weight already chosen, to rebuild the reading as more rows are counted.
        """
        levels = []
        widths = [len(self.encoder.categories[column]) for column in columns]
        for i, part in enumerate(parts):
            keys, counts = self._merged_counts(part)
            raw = keys // categories if len(keys) else np.zeros(0, np.int64)
            cells, pos, dis = np.unique(raw, return_index=True, return_counts=True)
            mass = np.add.reduceat(counts, pos) if len(counts) else np.zeros(0)
            levels.append(dict(cells=cells, pair=keys, pc=counts, mass=mass, dis=dis.astype(np.float64),
                               buckets=int(widths[i])))
        identity = dict(columns=list(columns), prior=np.asarray(prior, np.float64), categories=int(categories),
                        levels=levels, kappa=1.)
        identity['weight'] = 1. if against is None else 0.
        if chosen is not None:
            identity['kappa'], identity['weight'] = float(chosen[0]), float(chosen[1])
            return identity
        if targets:
            best = None
            for kappa in KAPPA_GRID:
                identity['kappa'] = kappa
                total, scored = 0., []
                for cells, y in targets:
                    q = self._identity_prob(identity, cells, y, kappa)
                    scored.append(q)
                    total -= float(np.log(np.maximum(q, 1e-300)).sum())
                if best is None or total < best[0]:
                    best = (total, kappa, scored)
            identity['kappa'] = best[1]
            if against:
                q = np.concatenate(best[2])
                concept = np.concatenate([np.asarray(part, np.float64) for part in against])
                if len(q) == len(concept):
                    weights = [0., .25, .5, .75, 1.]
                    losses = [float(-np.log(np.maximum(w * q + (1. - w) * concept, 1e-300)).mean())
                              for w in weights]
                    identity['weight'] = weights[int(np.argmin(losses))]
        return identity

    def _identity_prob(self, identity, cells, targets, kappa):
        """Probability of the given targets per row, reading along the identity chain of its cells."""
        targets = np.asarray(targets, np.int64)
        p = np.asarray(identity['prior'], np.float64)[targets]
        for l, level in enumerate(identity['levels']):
            raw = np.asarray(cells[l], np.int64)
            ok = raw >= 0
            idx = np.clip(np.searchsorted(level['cells'], np.maximum(raw, 0)), 0, max(len(level['cells']) - 1, 0))
            hit = ok & (len(level['cells']) > 0) & (level['cells'][idx] == raw)
            key = raw * identity['categories'] + targets
            ik = np.clip(np.searchsorted(level['pair'], key), 0, max(len(level['pair']) - 1, 0))
            c = np.where((len(level['pair']) > 0) & (level['pair'][ik] == key), level['pc'][ik], 0.)
            mass = np.where(hit, level['mass'][idx], 0.) if len(level['mass']) else np.zeros(len(targets))
            dis = np.where(hit, level['dis'][idx], 0.) if len(level['dis']) else np.zeros(len(targets))
            w = kappa * np.maximum(dis, 1.)
            p = np.where(hit, (c + w * p) / (mass + w), p)
        return p

    def _identity_read(self, identity, cells, kappa):
        """The distribution over every category for each row, along the identity chain of its cells."""
        prior = np.asarray(identity['prior'], np.float64)
        V = prior.size
        n = len(cells[0]) if cells else 0
        out = np.empty((n, V))
        for i in range(n):
            v = prior.copy()
            for l, level in enumerate(identity['levels']):
                raw = int(cells[l][i])
                if raw < 0 or not len(level['cells']):
                    continue
                idx = int(np.clip(np.searchsorted(level['cells'], raw), 0, len(level['cells']) - 1))
                if int(level['cells'][idx]) != raw:
                    continue
                lo = int(np.searchsorted(level['pair'], raw * V))
                hi = int(np.searchsorted(level['pair'], (raw + 1) * V))
                w = kappa * max(float(level['dis'][idx]), 1.)
                mass = float(level['mass'][idx])
                v = (w * v) / (mass + w)
                if hi > lo:
                    v[level['pair'][lo:hi] % V] += level['pc'][lo:hi] / (mass + w)
            out[i] = v
        return out

    def fit_counted_numeric(self, frame, counts):
        """Fit a table of finite numeric rows with positive integral occurrence counts.

        Identical input rows have additive sufficient statistics. The scan operates on
        types, while standardization, the refinement sample and final masses use occurrences.
        """
        counts = np.asarray(counts)
        values = frame.to_numpy(dtype=float)
        if (counts.shape != (len(frame),) or not len(frame) or counts.dtype.kind not in "iu"
                or np.any(counts < 1) or not np.isfinite(values).all()):
            raise ValueError("Servono righe numeriche finite e molteplicità intere positive.")
        self.encoder = Encoder().fit(frame)
        if self.encoder.categorical:
            raise ValueError("La tabella delle coppie deve avere colonne numeriche.")
        self.labels, self.category_regions, self.observed_targets = [], {}, {}
        self.rows = int(counts.sum())
        self.encoder.mean = np.average(values, axis=0, weights=counts)
        std = np.sqrt(np.average((values-self.encoder.mean)**2, axis=0, weights=counts))
        self.encoder.std = np.where(std > 1e-12, std, 1.)
        rng = np.random.default_rng(self.seed)
        sample_ranks = rng.choice(self.rows, min(self.rows, self.refine_rows), replace=False)
        sample = self.encoder.transform(frame.iloc[np.searchsorted(counts.cumsum(), sample_ranks, side='right')])
        self._roots(sample)
        scanner = Scan(self, self._block(self.max_concepts, self.rows))
        order = rng.permutation(len(frame))
        for i in range(0, len(frame), 2048):
            ix = order[i:i+2048]
            scanner.push(self.encoder.transform(frame.iloc[ix]), counts[ix])
        self._learn(sample, None, specific=scanner.result())
        def batches():
            for i in range(0, len(frame), 2048):
                yield frame.iloc[i:i+2048], counts[i:i+2048]
        self._finish(batches, counted=True)
        return self

    def fit_chunks(self, read, labels=(), encoder=None, progress=None, resume=None, checkpoint=None,
                   checkpoint_rows=0, calibration=None, review_rows=0, outcome=None, calibration_outcome=None,
                   embeddings=None, scale_rows=None, live_head_rows=None, calibration_symbolic=None, salience=None,
                   numeric_tail=0):
        """Learn from a table too large to hold, reading the rows as they come.

        For pure-numeric streams with an external target basis ``embeddings`` and ``outcome``, the
        scale and global target-predictive subspace warm up incrementally on at most ``scale_rows``
        initial rows (default 262,144) instead of reading the entire corpus twice; mixed categorical
        tables scan all rows so every category is discovered. The main streaming pass then reads
        every row once, growing concepts and layers online while accumulating exact additive sums
        and refining the unified discriminative exponential-family operator.
        For mixed rows, numeric_tail is the number of trailing standardized predictors
        to include alongside the symbolic columns in that same operator.
        """
        def unpack(part):                                        # a row, its outcome, and optional symbolic context
            if isinstance(part, tuple):
                if len(part) == 3:
                    return part[0], part[1], part[2]
                if len(part) == 2:
                    return part[0], part[1], None
            return part, None, None

        def chunks(skip=0):
            try:
                frames = read(skip)
            except TypeError:                                    # a reader that always starts from the top
                frames, left = read(), int(skip or 0)

                def after():
                    nonlocal left
                    for part in frames:
                        frame, values, sym = unpack(part)
                        if left >= len(frame):
                            left -= len(frame)
                            continue
                        if left:
                            if hasattr(frame, 'iloc'):
                                frame = frame.iloc[left:]
                            else:
                                frame = frame[left:]
                            values = None if values is None else np.asarray(values, np.int64)[left:]
                            sym = self._slice_sym_ctx(sym, slice(left, None))
                            left = 0
                        if sym is not None:
                            yield (frame, values, sym)
                        elif values is not None:
                            yield (frame, values)
                        else:
                            yield frame

                return after()
            return frames

        self.category_regions = {}
        self.observed_targets = {}
        self.labels = list(labels)
        resume = dict(resume or {})
        passed = resume.get('phase')
        total = getattr(self, '_total', None)
        if encoder is not None:
            self.encoder = encoder
        if resume.get('encoder') is not None and getattr(self, 'encoder', None) is None:
            self.encoder = resume['encoder']
        if 'projection' in resume and passed in ('sample', 'scale', 'scan'):
            self.projection = resume['projection']
        if 'perspectives' in resume and passed in ('sample', 'scale', 'scan'):
            self.perspectives = list(resume.get('perspectives') or [])
        basis_arr = None if embeddings is None else np.asarray(embeddings, dtype=np.float64)
        if scale_rows is None:
            scale_limit = 262_144 if (basis_arr is not None and outcome and not self.labels) else 0
        else:
            scale_limit = max(0, int(scale_rows))
        if passed not in ('sample', 'scale', 'scan', 'learn', 'finish'):
            self.projection = None
            self.perspectives = []
            base = None if getattr(self, 'encoder', None) is not None else Encoder()
            count = bar = square = None
            seen = {}
            g_n = 0
            g_sx = g_sy = g_xx = g_xy = None
            p_x_parts, p_y_parts, p_got = [], [], 0
            p_cap = 32_768
            self.rows = 0
            scale_total = (min(int(total), scale_limit) if (scale_limit and total) else (scale_limit or total))
            for part in chunks(0):                                # incremental warmup of scale & predictive subspace
                frame, y_part, _ = unpack(part)
                self.rows += len(frame)
                if base is not None and count is None:
                    if isinstance(frame, np.ndarray):
                        width = frame.shape[1] if frame.ndim == 2 else 0
                        base.numeric = [f'x{j}' for j in range(width)]
                        base.categorical = []
                    else:
                        base.numeric = [c for c in frame if pd.api.types.is_numeric_dtype(frame[c])]
                        base.categorical = [c for c in frame if c not in base.numeric]
                    count, bar, square = (np.zeros(len(base.numeric)) for _ in range(3))
                    seen = {c: set() for c in base.categorical}
                num_cols = base.numeric if base is not None else getattr(self.encoder, 'numeric', [])
                cat_cols = base.categorical if base is not None else getattr(self.encoder, 'categorical', [])
                values = Encoder._frame_numeric_matrix(frame, num_cols) if num_cols else np.zeros((len(frame), 0))
                present = ~np.isnan(values)
                clean = np.where(present, values, 0.)
                if base is not None:
                    count, bar, square = count+present.sum(0), bar+clean.sum(0), square+(clean*clean).sum(0)
                    for c in base.categorical:
                        seen[c].update(frame[c].dropna().astype(str).unique())
                if (basis_arr is not None and outcome and y_part is not None and len(num_cols) > 0
                        and not cat_cols and not self.labels):
                    yv = np.asarray(y_part, dtype=np.int64)
                    valid = (yv >= 0) & (yv < len(basis_arr))
                    if valid.any():
                        xv = clean[valid]
                        xv32 = xv.astype(np.float32, copy=False)
                        ye32 = basis_arr[yv[valid]].astype(np.float32, copy=False)
                        if g_xx is None:
                            d_x, l_y = xv.shape[1], ye32.shape[1]
                            g_sx = np.zeros(d_x, dtype=np.float64)
                            g_sy = np.zeros(l_y, dtype=np.float64)
                            g_xx = np.zeros((d_x, d_x), dtype=np.float64)
                            g_xy = np.zeros((d_x, l_y), dtype=np.float64)
                        g_n += int(len(xv))
                        g_sx += xv.sum(0)
                        g_sy += ye32.sum(0, dtype=np.float64)
                        g_xx += (xv32.T @ xv32).astype(np.float64)
                        g_xy += (xv32.T @ ye32).astype(np.float64)
                        if len(num_cols) >= 48 and p_got < p_cap:
                            take = min(len(xv32), p_cap - p_got)
                            p_x_parts.append(np.ascontiguousarray(xv32[:take], dtype=np.float32))
                            p_y_parts.append(np.ascontiguousarray(yv[valid][:take], dtype=np.int32))
                            p_got += take
                self._tell('scale', rows=self.rows, total=scale_total)
                if scale_limit and not cat_cols and self.rows >= scale_limit:
                    break
            if base is not None:
                base.mean = np.where(count > 0, bar/np.maximum(count, 1), 0.)
                std = np.sqrt(np.maximum(square/np.maximum(count, 1)-base.mean**2, 0.))
                base.std = np.where(std > 1e-12, std, 1.)
                base.categories = {c: sorted(seen[c]) for c in base.categorical}
                base.offsets, start_at = {}, 0
                for c in base.categorical:
                    base.offsets[c] = start_at
                    start_at += len(base.categories[c])
                base.width = start_at
                self.encoder = base
            if g_xx is not None and g_n >= 32 and len(self.encoder.numeric) == g_xx.shape[0]:
                inv_std = 1.0 / self.encoder.std
                mu_x = g_sx / g_n
                mu_y = g_sy / g_n
                s_xx0 = (g_xx - g_n * np.outer(mu_x, mu_x)) * np.outer(inv_std, inv_std)
                s_xy0 = (g_xy - g_n * np.outer(mu_x, mu_y)) * inv_std[:, None]
                lam0 = max(1.0, min(100.0, 0.05 * g_n))
                w0 = np.linalg.solve(s_xx0 + lam0 * np.eye(s_xx0.shape[0]), s_xy0)
                c_z = w0.T @ (s_xx0 / g_n) @ w0
                c_z = 0.5 * (c_z + c_z.T)
                evals, evecs = np.linalg.eigh(c_z)
                order = np.argsort(evals)[::-1]
                r_max = min(s_xx0.shape[0], w0.shape[1], 32)
                keep = [idx for idx in order[:r_max] if evals[idx] > 1e-10]
                if len(keep) >= 2:
                    q_r = evecs[:, keep]
                    w_proj = w0 @ q_r
                    z_mean = ((mu_x - self.encoder.mean) * inv_std) @ w_proj
                    z_std = np.sqrt(np.maximum(evals[keep], 1e-10))
                    b_cond = w0_cond = None
                    if s_xx0.shape[0] > w0.shape[1] and w0.shape[1] >= 16:
                        u_w, _, _ = np.linalg.svd(w0, full_matrices=False)
                        if isinstance(numeric_tail, (int, np.integer)) and 0 < int(numeric_tail) < s_xx0.shape[0]:
                            d_all = s_xx0.shape[0]
                            tail_start = d_all - int(numeric_tail)
                            k_cap = 32 if w0.shape[1] >= 64 else 64
                            k_t = min(int(numeric_tail), k_cap, max(d_all - u_w.shape[1] - 1, 0))
                            if k_t > 0:
                                s_tail = s_xx0[tail_start:, tail_start:] / max(g_n, 1)
                                s_tail = 0.5 * (s_tail + s_tail.T)
                                ev_t, ec_t = np.linalg.eigh(s_tail)
                                ord_t = np.argsort(ev_t)[::-1]
                                keep_t = [idx for idx in ord_t[:k_t] if ev_t[idx] > 1e-6]
                                if keep_t:
                                    u_tail = np.zeros((d_all, len(keep_t)), dtype=np.float64)
                                    u_tail[tail_start:, :] = ec_t[:, keep_t]
                                    u_tail = u_tail - u_w @ (u_w.T @ u_tail)
                                    q_t, r_t = np.linalg.qr(u_tail, mode='reduced')
                                    good = np.abs(np.diag(r_t)) > 1e-5
                                    if good.any():
                                        u_w = np.hstack((u_w, q_t[:, good]))
                        b_cond = u_w.astype(np.float32)
                        w0_cond = (u_w.T @ w0).astype(np.float64)
                    self.projection = dict(W=w_proj.astype(np.float64), mean=z_mean.astype(np.float64),
                                           std=z_std.astype(np.float64), W0=w0.astype(np.float64),
                                           B_cond=b_cond, W0_cond=w0_cond)
                    if p_got >= 512 and p_x_parts:
                        x_samp = np.vstack(p_x_parts)
                        y_samp = np.concatenate(p_y_parts)
                        p_x_parts.clear()
                        p_y_parts.clear()
                        x_samp -= np.asarray(self.encoder.mean, dtype=np.float32)
                        x_samp *= np.asarray(inv_std, dtype=np.float32)
                        y_emb_samp = basis_arr[y_samp].astype(np.float32, copy=False)
                        self.perspectives = perspectives.discover(
                            x_samp, y_emb_samp, self.projection,
                            max_extra=4, r_view=32,
                            k_leaf=self._perspective_max_concepts(),
                            seed=self.seed,
                        )
                        del x_samp, y_samp, y_emb_samp
            p_x_parts.clear()
            p_y_parts.clear()
            if checkpoint is not None:
                checkpoint('scale', dict(phase='scale', rows=self.rows, encoder=self.encoder,
                                         projection=self.projection, perspectives=self.perspectives))

        pass1_rows = int(resume.get('rows') or self.rows or 0)
        if passed in ('learn', 'finish'):
            if resume.get('model'):
                self.__dict__.update(resume['model'])
            rows = int(resume.get('rows') or 0)
            if getattr(self, 'encoder', None) is None:
                self.encoder = resume.get('encoder')
        else:
            rows = 0
            self.rows = 0
            self._split_buf = None
            self._growth_stalled = 0
        held = None if calibration is None else self.encoder.transform(calibration)
        held_outcome = None if calibration_outcome is None else np.asarray(calibration_outcome, np.int64)
        # A categorical target column of the table is the outcome: the same counts during the read and
        # the same review decide the resolution, whether the target arrives with the rows (the text) or
        # as a label of the table.
        label, categories = None, (int(outcome) if outcome else None)
        known_categories = getattr(self.encoder, 'categories', None)
        if (categories is None and len(self.labels) == 1 and known_categories is not None
                and self.labels[0] in known_categories):
            label = self.labels[0]
            categories = len(known_categories[label])

        def outcome_of(frame):
            if categories is None or label is None or not hasattr(frame, 'columns') or label not in frame:
                return None
            index = {value: i for i, value in enumerate(self.encoder.categories[label])}
            return frame[label].map(lambda v: index.get(str(v), -1) if pd.notna(v) else -1).to_numpy(np.int64)

        if held_outcome is None and label is not None and calibration is not None:
            held_outcome = outcome_of(calibration)
        cap = max(int(self.refine_rows), 2)
        learned = int(getattr(self, 'rows_learned', 0) or 0)

        def prefix(count):
            # the first ``count`` rows of the table, read from the top: the rows the graph learns on
            parts, outcomes, syms, seen = [], [], [], 0
            for part in chunks(0):
                frame, values, sym = unpack(part)
                if seen >= count or not len(frame):
                    break
                room = count - seen
                piece = frame.iloc[:room] if hasattr(frame, 'iloc') else frame[:room]
                parts.append(piece)
                if values is None:
                    values = outcome_of(piece)
                if values is not None:
                    outcomes.append(np.asarray(values, np.int64)[:room])
                if sym is not None:
                    syms.append(self._slice_sym_ctx(sym, slice(0, room)))
                seen += len(piece)
            if not parts:
                return None, None, None
            table = parts[0] if len(parts) == 1 else (
                pd.concat(parts, ignore_index=True) if hasattr(parts[0], 'iloc') else np.concatenate(parts, axis=0))
            out_y = np.concatenate(outcomes) if outcomes and len(outcomes) == len(parts) else None
            out_sym = None
            if syms and len(syms) == len(parts):
                out_sym = dict(
                    lags=np.vstack([s['lags'] for s in syms]) if syms[0].get('lags') is not None else None,
                    doc_starts=(np.concatenate([s['doc_starts'] for s in syms])
                                if syms[0].get('doc_starts') is not None else None),
                    salience=syms[0].get('salience'),
                )
            return table, out_y, out_sym

        cond_basis = basis_arr if basis_arr is not None else (
            self._unit_simplex_basis(categories) if label is not None and categories and 2 <= categories <= 64 else None)

        def _init_disc(base_data, base_outcome, base_sym):
            out_d = getattr(self, 'outcome', None)
            if out_d is None or not categories or categories < 2 or base_outcome is None:
                return
            yv = np.asarray(base_outcome, dtype=np.int64)
            known = (yv >= 0) & (yv < categories)
            if int(known.sum()) < 32:
                return
            # Choose the richest stable graph level in [2..64] concepts (preferring non-leaf 8..64
            # so Concept-FiLM gets real multi-domain specialization rather than K_0 = 2).
            lvs = getattr(self, 'levels', None) or ()
            c_lvl, k_c = -1, 0
            if lvs:
                pool = range(len(lvs) - 1) if len(lvs) > 1 else range(len(lvs))
                cands = [(li, int(len(lvs[li]['mass']))) for li in pool if 2 <= len(lvs[li]['mass']) <= 64]
                if not cands and len(lvs) > 1 and 2 <= len(lvs[-1]['mass']) <= 64:
                    cands = [(len(lvs) - 1, int(len(lvs[-1]['mass'])))]
                if cands:
                    c_lvl, k_c = max(cands, key=lambda pair: (pair[1], pair[0]))
            freq = np.bincount(yv[known], minlength=categories).astype(np.float64)
            pr = (freq + 0.5) / (freq.sum() + 0.5 * categories)
            init_b = np.log(np.maximum(pr, 1e-12)).astype(np.float32)
            if base_sym is not None and base_sym.get('lags') is not None and basis_arr is not None:
                if not isinstance(numeric_tail, (int, np.integer)) or not 0 <= numeric_tail <= base_data[0].shape[1]:
                    raise ValueError('Numero di colonne numeriche aggiuntive non valido.')
                k_lags = int(base_sym['lags'].shape[1])
                d_emb = int(basis_arr.shape[1])
                horizons = discriminative.DEFAULT_TRACE_HORIZONS if base_sym.get('doc_starts') is not None else ()
                sal_arr = salience if salience is not None else base_sym.get('salience')
                sal_horizons = discriminative.DEFAULT_SALIENT_HORIZONS if horizons else ()
                sal_tau = discriminative.salience_threshold(sal_arr, prior=pr) if sal_horizons else 0.50
                eos_id = int(base_sym.get('eos', 0))
                disc = discriminative.ConceptExponentialFamily(
                    categories, d_emb, k_lags=k_lags, horizons=horizons,
                    sal_horizons=sal_horizons, sal_tau=sal_tau, use_swiglu=True,
                    state_layers=discriminative.DEFAULT_STATE_LAYERS if d_emb >= 8 else 0,
                    win_size=discriminative.DEFAULT_STATE_WIN_SIZE,
                    d_num=numeric_tail, k_concepts=k_c,
                    init_E=basis_arr, init_b=init_b, prior=pr, salience=sal_arr,
                    lr=4e-3, k_neg=512 if categories > 512 else 384, seed=self.seed, eos=eos_id,
                )
            elif (base_sym is None and not getattr(self.encoder, 'categorical', None)
                  and base_data[0].shape[1] >= 2 and categories <= 256 and cond_basis is not None
                  and int(known.sum()) >= 64):
                d_num = int(base_data[0].shape[1])
                d_emb = int(cond_basis.shape[1])
                disc = discriminative.ConceptExponentialFamily(
                    categories, d_emb, k_lags=0, horizons=(), use_swiglu=True,
                    d_num=d_num, k_concepts=k_c,
                    h_dim=min(128, max(32, 4 * d_num)),
                    init_E=cond_basis, init_b=init_b, prior=pr, lr=5e-3, seed=self.seed,
                )
            else:
                return
            disc.concept_level = int(c_lvl)
            out_d['disc'] = disc
            out_d['disc_level'] = int(c_lvl)

        def _step_disc(data_b, values_b, sym_b, rdata=None):
            out_d = getattr(self, 'outcome', None)
            disc = out_d.get('disc') if isinstance(out_d, dict) else None
            if disc is None or values_b is None:
                return
            yv = np.asarray(values_b, dtype=np.int64)
            known = (yv >= 0) & (yv < categories)
            if not known.any():
                return
            if known.all():
                dk, yk, sk, rk = data_b, yv, sym_b, rdata
            else:
                idx_k = np.flatnonzero(known)
                dk = self._rows_at(data_b, idx_k)
                yk = yv[idx_k]
                sk = self._slice_sym_ctx(sym_b, idx_k)
                rk = None if rdata is None else self._rows_at(rdata, idx_k)
            c_lvl = (int(out_d['disc_level']) if 'disc_level' in out_d
                     else int(getattr(disc, 'concept_level', 0 if disc.k_concepts > 0 else -1)))
            rk_proj = rk if getattr(self, 'above', None) is None else None
            q_c = self._disc_concept_weights(dk, c_lvl, rdata=rk_proj) if (disc.k_concepts > 0 and c_lvl >= 0) else None
            if q_c is not None and q_c.shape[1] != disc.k_concepts:
                q_c = None
            small_exact = (not disc.use_sampled) and (disc.rows_seen < 250_000)
            disc.step_chunk(
                yk,
                lags=None if (sk is None or disc.k_lags == 0) else sk.get('lags'),
                doc_starts=None if (sk is None or disc.k_lags == 0) else sk.get('doc_starts'),
                x_num=dk[0][:, -disc.d_num:] if disc.d_num > 0 else None,
                q_concept=q_c,
                batch_size=128 if small_exact else 512,
                epochs=6 if small_exact else 1,
            )

        def learn_rows(base_rows, base_outcome, base_sym=None):
            base_data = self.encoder.transform(base_rows)
            target = (base_outcome, categories, cond_basis, label) if categories and base_outcome is not None else None
            self._learn(base_data, progress, target=target)
            _init_disc(base_data, base_outcome, base_sym)
            _step_disc(base_data, base_outcome, base_sym)

        if categories and held_outcome is not None and getattr(self, 'outcome', None) is None:
            self.outcome = dict(categories=categories, counts=[], total=[], identity=None, cond=None)   # counted from the first row
        wait_cap = (getattr(self, 'projection', None) is not None and pass1_rows >= cap)
        reviewed, saved, shown = int(rows), int(rows), int(rows)
        head_shown = -10**12
        for part in chunks(rows):                                 # every row after the first ones
            frame, values, sym = unpack(part)
            if values is None:
                values = outcome_of(frame)
            rows += len(frame)
            self.rows = rows
            data = self.encoder.transform(frame)
            if values is not None and getattr(self, 'outcome', None) is not None:
                self._add_outcome(data, values, levels=False)      # the identity levels of every row, once
            should_learn = (rows >= cap) if wait_cap else (learned == 0 or rows >= 2*learned or rows >= cap)
            if learned < cap and should_learn:
                upto = min(rows, cap)                              # the graph of the prefix read so far, up to the block
                base_rows, base_outcome, base_sym = prefix(upto)
                if base_rows is not None:
                    learn_rows(base_rows, base_outcome, base_sym)
                    learned = self.rows_learned = len(base_rows)
                extra = int(rows-max(learned, 0))                  # rows of this chunk past the block
                if extra > 0:
                    sl_tail = slice(len(frame) - extra, len(frame))
                    tail_values = None if values is None else np.asarray(values, np.int64)[sl_tail]
                    tail_data = self._rows_at(data, sl_tail)
                    tail_rdata = self._add_rows(tail_data, self.train_weights, tail_values, identity=False)
                    _step_disc(tail_data, tail_values, self._slice_sym_ctx(sym, sl_tail), rdata=tail_rdata)
            elif learned >= cap:
                chunk_rdata = self._add_rows(data, self.train_weights, values, identity=False)
                _step_disc(data, values, sym, rdata=chunk_rdata)
                # Online morphogenetic concept growth: collect a compact view-space buffer
                # (r <= 32 cols -> <= 8 MB) and propose a local Bayesian-shrunk split.
                if (review_rows and held is not None and getattr(self, 'outcome', None) is not None
                        and not self.candidates
                        and len(self.statistics['C']) <= self._online_max_concepts()
                        and rows >= int(getattr(self, '_growth_next_row', 0) or 0)):
                    k_now = int(len(self.statistics['C']))
                    buf_target = min(65536, max(16384, 128 * k_now), max(4096, int(review_rows) // 2))
                    buf = getattr(self, '_split_buf', None)
                    need = buf_target - (len(buf[0][0]) if buf is not None else 0)
                    if need > 0 and len(data[0]):
                        take = min(len(data[0]), need)
                        view_sub = self._rows_at(chunk_rdata, slice(0, take))
                        sub_d = tuple(np.asarray(p, dtype=np.float32) for p in view_sub)
                        sub_v = None if values is None else np.asarray(values[:take], dtype=np.int32)
                        if buf is None:
                            buf = (sub_d, sub_v)
                        else:
                            b_d = tuple(np.concatenate([a, b], axis=0) for a, b in zip(buf[0], sub_d))
                            b_v = (None if (buf[1] is None or sub_v is None)
                                   else np.concatenate([buf[1], sub_v], axis=0))
                            buf = (b_d, b_v)
                        self._split_buf = buf
                    if buf is not None and len(buf[0][0]) >= buf_target:
                        buf_v64 = tuple(p.astype(np.float64, copy=False) for p in buf[0])
                        self._split_buf = None
                        proposed = self._propose_online_split(buf_v64, buf[1], self.train_weights, is_view=True)
                        if proposed:
                            self.candidates = proposed
                        else:
                            stalls = int(getattr(self, '_growth_stalled', 0) or 0) + 1
                            self._growth_stalled = stalls
                            cooldown = min(400_000, max(int(review_rows), 50_000) * (1 << min(stalls - 1, 2)))
                            self._growth_next_row = int(rows) + cooldown
            # between two doublings the rows count only for the identity levels, counted just above
            show = held_outcome is not None and rows-shown >= max(int(self.live_rows), 1)
            need_head = False
            if show:
                shown = rows
                need_head = True
                if live_head_rows is not None:
                    need_head = (int(live_head_rows) > 0 and (rows - head_shown >= int(live_head_rows)))
                    if need_head:
                        head_shown = rows
            reading = {}
            eff_review = int(review_rows) if review_rows else 0
            total_seen = rows + int(getattr(self, '_prior_rows', 0) or 0)
            if eff_review and categories and categories > 256:
                if total_seen >= 6_000_000:
                    eff_review *= 3
                elif total_seen >= 2_000_000:
                    eff_review *= 2
            if eff_review and learned and held is not None and rows-reviewed >= eff_review:
                reviewed = rows
                self._review(held, self.train_weights, held_outcome, reading=reading,
                             build_head=need_head, sym_ctx=calibration_symbolic)
            live = None
            if show:
                live = reading.get('nll')
                if live is None:
                    live = self._outcome_live_nll(held, held_outcome, build_head=need_head,
                                                  sym_ctx=calibration_symbolic)
            levels = [int(len(lv['mass'])) for lv in (getattr(self, 'levels', None) or ())]
            out_now = getattr(self, 'outcome', None)
            cond_now = out_now.get('cond') if isinstance(out_now, dict) else None
            cond_k = int(cond_now['k']) if cond_now is not None else None
            disc_now = out_now.get('disc') if isinstance(out_now, dict) else None
            disc_k = int(getattr(disc_now, 'k_concepts', 0) or 0) if disc_now is not None else None
            disc_lv = (int(out_now['disc_level']) if (isinstance(out_now, dict) and 'disc_level' in out_now)
                       else (int(getattr(disc_now, 'concept_level', -1)) if disc_now is not None else None))
            try:
                self._tell('learn', rows=rows, total=total, concepts=int(len(self.statistics['C'])) if levels else 0,
                           levels=levels, cond_concepts=cond_k, disc_concepts=disc_k, disc_level=disc_lv, live_nll=live)
            finally:
                self._live_head = None
            if checkpoint is not None and checkpoint_rows and rows-saved >= checkpoint_rows:
                saved = rows
                checkpoint('learn', self._state())
        if learned < cap and rows > learned:                       # all rows read: the graph learns on them
            base_rows, base_outcome, base_sym = prefix(int(rows))
            if base_rows is not None:
                learn_rows(base_rows, base_outcome, base_sym)
                learned = self.rows_learned = len(base_rows)
        self._split_buf = None
        self._live_head = None
        self._flush_outcome_counts()
        self.rows = rows
        if (label is not None and categories and bool(getattr(self, 'outcome', None))
                and self.outcome.get('counts')
                and float(self.outcome['counts'][-1].sum()) > 0
                and calibration is not None and held_outcome is not None):
            val_item = (calibration, held_outcome) if calibration_symbolic is None else (calibration, held_outcome, calibration_symbolic)
            self.finish_outcome(label, self.encoder.categories[label], [val_item], embeddings=embeddings)
        if checkpoint is not None:
            checkpoint('learn', self._state())
        return self

    def _state(self):
        """What is needed to go on from here: the graph with its sums, without the callbacks."""
        self._flush_outcome_counts()
        model = {key: value for key, value in self.__dict__.items()
                 if key not in ('report', '_total', 'encoder', 'label', 'progress', '_live_head')}
        return dict(phase='learn', rows=int(self.rows), encoder=self.encoder, model=model)

    def _routing_update(self, stats, rdata, weights):
        """One E step for either the current or a proposed partition."""
        x_r, m_r, oh_r = rdata[:3]
        k_w = len(stats['C'])
        tiled_fast = (getattr(self, 'projection', None) is not None and self.cross is None
                      and oh_r.shape[1] == 0 and len(rdata) == 3 and len(x_r) >= 256 and k_w >= 32)
        if tiled_fast:
            n_rows, d_r = x_r.shape
            wn, _ = weights
            g, v, _ = self._parameters(stats)
            prior = np.log(np.maximum(stats['C'], 1e-300) / stats['C'].sum())
            a32 = np.asarray(1.0 / v, dtype=np.float32)
            g32 = np.asarray(g, dtype=np.float32)
            ga32 = g32 * a32
            c32 = np.asarray(g * g * (1.0 / v) + np.log(v) + LOG_2PI, dtype=np.float32)
            wn32 = np.asarray(wn, dtype=np.float32)
            pr32 = np.asarray(prior, dtype=np.float32)
            m_all_one = bool(np.all(m_r == 1.0))
            wn_all_one = bool(np.all(wn32 == 1.0))
            const32 = (np.float32(-0.5) * (c32 @ wn32) + pr32) if m_all_one else None
            a32_t = np.ascontiguousarray(a32.T)
            ga32_t = np.ascontiguousarray(ga32.T)
            c_acc = np.zeros(k_w, dtype=np.float64)
            cm_acc = None if m_all_one else np.zeros((k_w, d_r), dtype=np.float64)
            u_acc = np.zeros((k_w, d_r), dtype=np.float64)
            q_acc = np.zeros((k_w, d_r), dtype=np.float64)
            owners_last = np.empty(n_rows, dtype=np.int64)
            tile = 2048
            for s0 in range(0, n_rows, tile):
                s1 = min(s0 + tile, n_rows)
                xb = np.asarray(x_r[s0:s1], dtype=np.float32)
                xb2 = xb * xb
                if m_all_one:
                    if wn_all_one:
                        logits = xb @ ga32_t
                        logits -= np.float32(0.5) * (xb2 @ a32_t)
                    else:
                        xw = xb * wn32
                        logits = xw @ ga32_t
                        logits -= np.float32(0.5) * ((xw * xb) @ a32_t)
                    logits += const32
                else:
                    mb = np.asarray(m_r[s0:s1], dtype=np.float32)
                    xw = xb if wn_all_one else (xb * wn32)
                    logits = np.float32(-0.5) * ((xw * xb) @ a32_t - np.float32(2.0) * (xw @ ga32_t) + (mb * wn32) @ c32.T)
                    logits += pr32
                owners_last[s0:s1] = logits.argmax(1)
                logits -= logits.max(axis=1, keepdims=True)
                np.exp(logits, out=logits)
                logits /= logits.sum(axis=1, keepdims=True)
                c_acc += logits.sum(0, dtype=np.float64)
                if not m_all_one:
                    cm_acc += (logits.T @ mb).astype(np.float64)
                u_acc += (logits.T @ xb).astype(np.float64)
                q_acc += (logits.T @ xb2).astype(np.float64)
            if m_all_one:
                cm_acc = np.repeat(c_acc[:, None], d_r, axis=1)
            part = dict(C=c_acc, Cm=cm_acc, U=u_acc, Q=q_acc, N=np.zeros((k_w, 0), dtype=np.float64),
                        PV=cm_acc.copy(), PP=np.outer(c_acc, self.root_p), PG=np.outer(c_acc, self.root_g))
            t = None
        else:
            t = self._route(stats, rdata, weights)[0]
            part = self._statistics(t, rdata)
            owners_last = t.argmax(1)
        return part, owners_last, t

    def _add_rows(self, data, weights, values=None, identity=True):
        """Add the exact sums of the rows read to the working level: every row enters once.

        ``identity`` false leaves the identity levels alone: the caller has already counted them.
        """
        rdata = self._seen(data)[0]
        k_w = len(self.statistics['C'])
        part, owners_last, t = self._routing_update(self.statistics, rdata, weights)
        self.statistics = {key: value+part[key] for key, value in self.statistics.items()}
        if self.cross is not None:                              # features recognized together, additive too
            self.cross = self.cross+self._cross(t, rdata)
        hard = self._hard_statistics(owners_last, k_w, data)
        last = self.levels[-1]
        last['statistics'] = self.statistics
        last['table'] = {key: value+hard[key] for key, value in last['table'].items()}
        mass = self.statistics['C']
        last['mass'] = mass/max(float(mass.sum()), 1e-12)
        last['concepts'] = int(len(mass))
        if values is not None and getattr(self, 'outcome', None) is not None:
            same_w = (not self.labels and np.allclose(weights[0], self._weights(0.)[0]))
            self._add_outcome(data, values, identity=identity, last_t=(t if same_w else None),
                              last_owners=(owners_last if same_w else None), view=rdata)
        return rdata

    def _memberships_data(self, data, last_t=None):
        """Responsibility of every level of the graph for rows already encoded, general first."""
        weights = self._weights(0.)
        rdata = self._project(data)
        levels = self._graph_levels()
        if not levels:
            if last_t is not None and last_t.shape[1] == len(self.statistics['C']):
                return [last_t]
            return [self._route(self.statistics, self._seen(data)[0], weights)[0]]
        local = None if getattr(self, 'above', None) is None else self._context(self.above, rdata, weights)
        last_idx = len(levels) - 1
        out = []
        for li, stats in enumerate(levels):
            if li == last_idx and last_t is not None and last_t.shape[1] == len(stats['C']):
                out.append(last_t)
            else:
                out.append(self._route(stats, rdata if li == 0 or local is None else local, weights)[0])
        return out

    def _add_outcome(self, data, values, levels=True, identity=True, last_t=None, last_owners=None, view=None):
        """Count the outcome inside every level of the graph and every finer candidate, as rows are read.

        Before the graph exists only the identity levels are counted (``levels=False``): they do not
        depend on it, so the rows read before the bootstrap are not read again for them.
        """
        out = self.outcome
        values = np.asarray(values, np.int64)
        known = (values >= 0) & (values < out['categories'])
        if not known.any():
            return
        weights = self._weights(0.)
        use_sparse = bool(levels and out['counts'] and self._is_sparse_counts(out['counts'][-1]))
        if levels and out['counts']:
            # Count in the graph's coordinate system, independent of which
            # generation of leaves currently holds the local operators.
            moments = out.get('innovation')
            if moments is not None:
                innovation.accumulate(moments, data[0] if known.all() else data[0][known], values[known])
            if getattr(self, 'projection', None) is not None:
                rdata = view if (view is not None and getattr(self, 'above', None) is None) else self._project(data)
                g_levels = self._graph_levels()
                if not g_levels:
                    if last_owners is not None:
                        owners = [last_owners]
                    elif last_t is not None and last_t.shape[1] == len(self.statistics['C']):
                        owners = [last_t.argmax(1)]
                    else:
                        owners = [self._route_argmax(self.statistics, view if view is not None else self._seen(data)[0], weights)]
                else:
                    local = None if getattr(self, 'above', None) is None else self._context(self.above, rdata, weights)
                    last_idx = len(g_levels) - 1
                    owners = [None] * len(g_levels)
                    if last_owners is not None and len(g_levels[last_idx]['C']) == len(self.statistics['C']):
                        owners[last_idx] = last_owners
                    elif last_t is not None and last_t.shape[1] == len(g_levels[last_idx]['C']):
                        owners[last_idx] = last_t.argmax(1)
                    else:
                        owners[last_idx] = self._route_argmax(
                            g_levels[last_idx], rdata if last_idx == 0 or local is None else local, weights)
                    # Propagate tree/dominant-parent ownership upward in O(N); keep exact routing on the
                    # immediate parent of the working level so _observe_parents measures true overlap.
                    lv_objs = getattr(self, 'levels', None) or ()
                    for li in range(last_idx - 1, -1, -1):
                        p_mat = lv_objs[li + 1].get('parents') if (li + 1) < len(lv_objs) else None
                        p_idx = (self._hard_parent_index(p_mat)
                                 if p_mat is not None and owners[li + 1] is not None else None)
                        if (p_idx is None and li < last_idx - 1 and p_mat is not None
                                and owners[li + 1] is not None):
                            p_arr = np.asarray(p_mat)
                            if p_arr.ndim == 2 and p_arr.shape[1] == len(g_levels[li + 1]['C']):
                                if float(p_arr.max(axis=0).mean()) >= 0.85:
                                    p_idx = p_arr.argmax(axis=0).astype(np.int64, copy=False)
                        if p_idx is not None and len(p_idx) == len(g_levels[li + 1]['C']):
                            owners[li] = p_idx[owners[li + 1]]
                        else:
                            owners[li] = self._route_argmax(
                                g_levels[li], rdata if li == 0 or local is None else local, weights)
                p_specs = getattr(self, 'perspectives', None) or []
                p_states = out.get('perspectives')
                has_persp = bool(p_specs and p_states and len(p_specs) == len(p_states))
                if use_sparse:
                    buf = out.get('_buf')
                    if buf is None or len(buf['owners']) != len(owners):
                        if buf is not None:
                            self._flush_outcome_counts()
                        buf = dict(owners=[[] for _ in owners], vals=[], rows=0, cand=None,
                                   persp=([[] for _ in p_specs] if has_persp else None))
                        out['_buf'] = buf
                    yk = values[known].astype(np.int32, copy=False)
                    buf['vals'].append(yk)
                    for li, own in enumerate(owners):
                        buf['owners'][li].append(own[known].astype(np.int32, copy=False))
                    if has_persp:
                        if buf.get('persp') is None:
                            buf['persp'] = [[] for _ in p_specs]
                        xk = data[0] if known.all() else data[0][known]
                        for pi, spec in enumerate(p_specs):
                            buf['persp'][pi].append(perspectives.route_argmax(spec, xk))
                    buf['rows'] += int(len(yk))
                else:
                    for li, own in enumerate(owners):
                        np.add.at(out['counts'][li], (own[known], values[known]), 1.)
                    if has_persp:
                        xk = data[0] if known.all() else data[0][known]
                        p_owners = [[perspectives.route_argmax(spec, xk)] for spec in p_specs]
                        perspectives.flush_counts(p_specs, p_states, p_owners, values[known], out['categories'])
                if out.get('cond') is not None and out['cond']['level'] < len(owners):
                    self._add_cond_stats(out['cond'], None, data, values, known, t_override=owners[out['cond']['level']])
            else:
                memberships = self._memberships_data(data, last_t=last_t)
                if use_sparse:
                    buf = out.get('_buf')
                    if buf is None or len(buf['owners']) != len(memberships):
                        if buf is not None:
                            self._flush_outcome_counts()
                        buf = dict(owners=[[] for _ in memberships], vals=[], rows=0, cand=None, persp=None)
                        out['_buf'] = buf
                    yk = values[known].astype(np.int32, copy=False)
                    buf['vals'].append(yk)
                    for li, t in enumerate(memberships):
                        buf['owners'][li].append(t.argmax(1)[known].astype(np.int32, copy=False))
                    buf['rows'] += int(len(yk))
                else:
                    for li, t in enumerate(memberships):
                        np.add.at(out['counts'][li], (t.argmax(1)[known], values[known]), 1.)
                if out.get('cond') is not None:
                    self._add_cond_stats(out['cond'], memberships, data, values, known)
        columns = self._identity_columns() if identity else []
        if columns:                                            # the identity levels are counted as well
            if out.get('identity') is None:
                out['identity'] = [[] for _ in columns]
            for parts, cells in zip(out['identity'], self._identity_codes(data, columns)):
                keys = cells[known]*out['categories'] + values[known]
                if len(keys):
                    uniq, seen = np.unique(keys, return_counts=True)
                    parts.append((uniq, seen.astype(np.float64)))
                    if len(parts) >= 64:
                        parts[:] = [self._merged_counts(parts)]
        if levels and self.candidates:
            c_view = view if view is not None else self._seen(data)[0]
            leaf = self.candidates[-1]
            if leaf.get('online'):
                # Both partitions see the same stream before the comparison.
                # Use the responsibilities before updating for all counts.
                stats = leaf['statistics']
                delta, owner, posterior = self._routing_update(stats, c_view, weights)
                del posterior
                leaf['statistics'] = {key: value + delta[key] for key, value in stats.items()}
            else:
                owner = self._route_argmax(leaf['statistics'], c_view, weights)
            c_sparse = self._is_sparse_counts(self.candidates[0]['counts'])
            if c_sparse:
                buf = out.get('_buf')
                if buf is None:
                    buf = dict(owners=[[] for _ in out['counts']], vals=[], rows=0, cand=None)
                    out['_buf'] = buf
                cbuf = buf.get('cand')
                if cbuf is None or len(cbuf['owners']) != len(self.candidates):
                    cbuf = dict(owners=[[] for _ in self.candidates], vals=[])
                    buf['cand'] = cbuf
                yk = values[known].astype(np.int32, copy=False)
                cbuf['vals'].append(yk)
            for i in range(len(self.candidates) - 1, -1, -1):
                item = self.candidates[i]
                if i < len(self.candidates) - 1:
                    owner = self.candidates[i + 1]['parent'][owner]
                if i == 0 and item.get('online') and item.get('parents') is not None:
                    # An exchange replaces the last level, so the common
                    # parent is one level further up than for a new level.
                    parent_level = -2 if item.get('replace') else -1
                    if getattr(self, 'projection', None) is not None:
                        upper = owners[parent_level]
                    else:
                        upper = memberships[parent_level].argmax(1)
                    self._observe_parents(item, upper[known], owner[known])
                if c_sparse:
                    out['_buf']['cand']['owners'][i].append(owner[known].astype(np.int32, copy=False))
                else:
                    np.add.at(item['counts'], (owner[known], values[known]), 1.)
                item['total'] += int(known.sum())
                part = self._hard_statistics(owner, item['k'], data)
                item['table'] = {key: value+part[key] for key, value in item['table'].items()}
                if item.get('cond') is not None:
                    self._add_cond_stats(item['cond'], None, data, values, known, t_override=owner)
        if use_sparse and out.get('_buf') is not None and out['_buf']['rows'] >= 131_072:
            self._flush_outcome_counts()

    def _log_reading(self, s, data, weights):
        """Log-likelihood of every row under ``s``: the same reading the route uses."""
        prior = np.log(np.maximum(s['C'], 1e-300)/s['C'].sum())
        return _logsumexp(self._log_density(s, data, weights)+prior, axis=1)

    def _review(self, data, weights, values=None, reading=None, build_head=False, sym_ctx=None):
        """Unite the most redundant pair of concepts when the held-out rows do not read worse.

        With an outcome to read, the review may instead promote the working level to the next finer
        candidate (from the initial path or from online morphogenetic splitting) when the held-out
        rows read the outcome better by more than their paired standard error.
        """
        if values is not None and getattr(self, 'outcome', None) is not None:
            # A density-only merge cannot overrule the predictive decision.
            return self._outcome_review(data, values, reading=reading, build_head=build_head, sym_ctx=sym_ctx)
        if any(item.get('online') for item in self.candidates or ()):
            return False
        k = len(self.statistics['C'])
        if k < 3:
            return False
        masses = np.asarray(self.statistics['C'], np.float64).copy()
        i, j = self._best_merge_pair(self.statistics)
        merged = {}
        for key, value in self.statistics.items():
            union = value.copy()
            union[i] = union[i]+union[j]
            merged[key] = np.delete(union, j, axis=0)
        rdata = self._seen(data)[0]
        before = self._log_reading(self.statistics, rdata, weights)
        after = self._log_reading(merged, rdata, weights)
        if not self._paired_accepts(after-before, tolerance=-.1):  # a union must not lose more than a tenth of its SE
            return False
        self.statistics = merged
        if self.cross is not None:
            union = self.cross.copy()
            union[i] = union[i]+union[j]
            self.cross = np.delete(union, j, axis=0)
        last = self.levels[-1]
        last['statistics'] = merged
        for key, value in last['table'].items():
            union = value.copy()
            union[i] = union[i]+union[j]
            last['table'][key] = np.delete(union, j, axis=0)
        if last.get('parents') is not None:                    # the parents of a union: the mass-weighted mix
            parents = np.asarray(last['parents'], np.float64).copy()
            total = max(float(masses[i])+float(masses[j]), 1e-12)
            parents[:, i] = (masses[i]*parents[:, i]+masses[j]*parents[:, j])/total
            last['parents'] = np.delete(parents, j, axis=1)
        mass = merged['C']
        last['mass'] = mass/max(float(mass.sum()), 1e-12)
        last['concepts'] = int(len(mass))
        if getattr(self, 'outcome', None) is not None:         # the outcome counts follow the union
            self._flush_outcome_counts()
            self.outcome['counts'][-1] = self._count_merge_pair(self.outcome['counts'][-1], i, j)
            cond = self.outcome.get('cond')
            if cond is not None and cond['level'] == len(self.levels) - 1 and cond['k'] == k:
                for key in ('C', 'Ux', 'Uy', 'Mxx', 'Mxy'):
                    union = cond[key].copy()
                    union[i] = union[i] + union[j]
                    cond[key] = np.delete(union, j, axis=0)
                if cond.get('prior_map') is not None:
                    cond['prior_map'] = np.delete(np.asarray(cond['prior_map'], dtype=np.int64), j, axis=0)
                cond['k'] = int(len(mass))
            if self.candidates:
                first = self.candidates[0]
                parent = np.asarray(first['parent'], np.int64).copy()
                parent[parent == j] = i
                parent[parent > j] -= 1
                first['parent'] = parent
                nest = np.asarray(first['parents'], np.float64).copy()
                nest[i] = nest[i] + nest[j]
                first['parents'] = np.delete(nest, j, axis=0)
        return True

    def _online_max_concepts(self):
        """Effective working-level concept ceiling derived from hardware RAM budget (or explicit max_concepts)."""
        req = int(self.max_concepts)
        budget = self._memory_budget_bytes()
        out = getattr(self, 'outcome', None)
        if out is not None and int(out.get('categories', 0)) > 256:
            prob_budget = max(192_000_000, int(0.24 * budget))
            mem_cap = max(64, int(prob_budget // max(4 * int(out['categories']), 1)))
            return min(req, mem_cap) if req > 0 else mem_cap
        if req > 0:
            return req
        return max(1024, int(budget // 131_072))

    def _exchange_pairs(self, protected, limit):
        """Find disjoint, low-cost sibling unions without a K x K search.

        For each numeric coordinate, adjacent means within a family give a
        shortlist. Score them with the same reader cost as ordinary merges.
        Merge only within a dominant family, retaining the mass of every parent.
        """
        stats = self.statistics
        k = len(stats['C'])
        free = np.ones(k, dtype=bool)
        free[protected] = False
        ids = np.flatnonzero(free)
        if limit <= 0 or len(ids) < 2:
            return []
        edges = self.levels[-1].get('parents')
        family = np.zeros(k, dtype=int) if edges is None else edges.argmax(0)
        mu = stats['U'] / np.maximum(stats['Cm'], 1e-12)
        radius = self._radius(stats)
        # Keep only the best neighbour of each leaf, even for wide tables.
        costs = np.full(k, np.inf)
        neighbours = np.full(k, -1, dtype=int)
        for column in mu.T:
            order = ids[np.lexsort((column[ids], family[ids]))]
            same = family[order[:-1]] == family[order[1:]]
            left, right = order[:-1][same], order[1:][same]
            if not len(left):
                break
            loss = self._pair_costs(stats, left, right, radius)
            for i, j in ((left, right), (right, left)):
                better = loss < costs[i]
                costs[i[better]] = loss[better]
                neighbours[i[better]] = j[better]
        # A geometric neighbour may predict a completely different outcome.
        # Rank the shortlist by the extra empirical log loss of pooling its
        # two distributions (mass-weighted Jensen-Shannon divergence).
        counts = self.outcome['counts'][-1]
        sparse = self._is_sparse_counts(counts)

        def burden(row):
            a = np.asarray(row.data if sparse else row, dtype=np.float64)
            a = a[a > 0.]
            return float(a @ np.log(a.sum() / a)) if len(a) else 0.

        shortlist = []
        for i in np.flatnonzero(neighbours >= 0):
            j = neighbours[i]
            if j < i and neighbours[j] == i:
                continue
            a, b = counts[i], counts[j]
            loss = max(0., burden(a + b) - burden(a) - burden(b))
            shortlist.append((loss, costs[i], i, j))
        pairs = []
        for _, _, i, j in sorted(shortlist):
            if not free[i] or not free[j]:
                continue
            pairs.append((int(i), int(j)))
            free[i] = free[j] = False
            if len(pairs) == limit:
                break
        return pairs

    @staticmethod
    def _split_signal(x, y, categories):
        """Between-outcome scatter above its expectation under label permutation.

        For n rows and q distinct outcomes, chance grouping alone explains
        (q-1)/(n-1) of the scatter. In particular, unique outcomes cannot
        justify a separate leaf. No dense vocabulary dimension is required.
        """
        valid = (y >= 0) & (y < categories)
        n = int(valid.sum())
        if n < 2:
            return 0.
        _, group, counts = np.unique(y[valid], return_inverse=True, return_counts=True)
        q = len(counts)
        if q == 1 or q == n:
            return 0.
        z = np.asarray(x[valid], dtype=np.float64)
        z -= z.mean(0)
        total = np.einsum('ij,ij->', z, z)
        if total <= 0.:
            return 0.
        sums = np.zeros((q, z.shape[1]))
        np.add.at(sums, group, z)
        between = np.einsum('ij,ij->i', sums, sums) @ (1. / counts)
        return max(0., between / total - (q - 1) / (n - 1))

    def _propose_online_split(self, buf_data, buf_values, weights, is_view=False):
        """Propose a nested finer candidate level by splitting concepts with remaining predictive structure.

        Each selected concept is split along its local target-predictive discriminant axis
        (top left singular vector of within-concept cross-covariance with the target basis, or
        top principal component when unsupervised), refined by local 2-component Gaussian EM with
        empirical-Bayes shrinkage toward the parent's full-stream mean and variance, and nested
        inside the current working level with exact parent pointers. Unsplit concepts retain
        their full accumulated counts, table sums, and conditional cross-moments so promotion
        never loses prior evidence.
        """
        out = getattr(self, 'outcome', None)
        if out is None or not getattr(self, 'levels', None):
            return []
        self._flush_outcome_counts()
        k_cur = int(len(self.statistics['C']))
        k_cap = self._online_max_concepts()
        is_large_vocab = int(out.get('categories', 0)) > 256
        if k_cap < k_cur or not len(buf_data[0]):
            return []
        view = buf_data if is_view else self._seen(buf_data)[0]
        if view[0].shape[1] < 1:
            return []
        # Cache-tiled argmax uses ~15 MB instead of 3.0 GB of dense float64 softmax on 65k x 2k buffers.
        z_buf = self._route_argmax(self.statistics, view, weights)
        n_buf = np.bincount(z_buf, minlength=k_cur)
        c_stream = np.asarray(self.statistics['C'], dtype=np.float64)
        min_stream = max(2 * int(self.rows_per_concept), 512 if is_large_vocab else 64)
        eligible = (c_stream >= min_stream) & (n_buf >= 24)
        if not eligible.any():
            return []
        # Prefer repeatable differences between outcomes over raw entropy:
        # a frequent but unpredictable outcome can have very high entropy.
        counts_last = out['counts'][-1] if out.get('counts') else None
        vals = None if buf_values is None else np.asarray(buf_values, dtype=np.int64)
        n_cats = int(out['categories'])
        burdens = np.zeros(k_cur, dtype=np.float64)
        by_leaf = np.argsort(z_buf, kind='stable')
        offsets = np.r_[0, n_buf.cumsum()]
        if vals is not None:
            for c_id in np.flatnonzero(eligible):
                idx = by_leaf[offsets[c_id]:offsets[c_id + 1]]
                burdens[c_id] = c_stream[c_id] * self._split_signal(view[0][idx], vals[idx], n_cats)
        else:
            cm = np.maximum(self.statistics['Cm'], 1e-12)
            mu = self.statistics['U'] / cm
            var = np.maximum(self.statistics['Q'] / cm - mu * mu, 0.)
            burdens[eligible] = c_stream[eligible] * var[eligible].sum(1)
        order = np.argsort(burdens)[::-1]
        # At saturation propose a local exchange, not a second copy of
        # almost the entire working level. Reserve two donors per exchange.
        room = k_cap - k_cur
        swaps = min(int(np.sqrt(k_cur)), (k_cur - 1) // 2)
        max_add = min(int(eligible.sum()), max(4, int(round(0.85 * k_cur))), room + swaps)
        chosen = [int(c_id) for c_id in order[:max_add] if burdens[c_id] > 0.]
        # Evidence is local. Requiring a fraction of *all* leaves here makes a
        # split impossible as K grows with a fixed-size buffer. The held-out
        # paired comparison below still has to justify every new level.
        if not chosen:
            return []
        pairs = []
        cond = out.get('cond')
        if len(chosen) > room:
            chosen = chosen[:room + (k_cur - room) // 3]
            # Do not replace the only level holding the moments if the
            # proposed width exceeds their separate memory allowance.
            if (cond is None or int(cond['level']) != len(self.levels) - 1
                    or k_cap <= self._cond_max_concepts(cond['d'], cond['L'])):
                pairs = self._exchange_pairs(chosen, len(chosen) - room)
            chosen = chosen[:room + len(pairs)]
            if not chosen:
                return []
        basis = cond.get('basis') if cond is not None else None
        # Full-stream parent means & variances in routing space for Bayesian shrinkage of children.
        cm_par = np.maximum(np.asarray(self.statistics['Cm'], dtype=np.float64), 1e-12)
        mu_par = np.asarray(self.statistics['U'], dtype=np.float64) / cm_par
        var_par = np.maximum(np.asarray(self.statistics['Q'], dtype=np.float64) / cm_par - mu_par * mu_par,
                             self.resolution)

        keys = list(self.statistics.keys())
        new_parts = {key: np.asarray(self.statistics[key], dtype=np.float64).copy() for key in keys}
        extra_parts = {key: [] for key in keys}
        parent_extra = []
        split_ids = set()
        m_shrink = 256.0
        for c_id in chosen:
            idx = by_leaf[offsets[c_id]:offsets[c_id + 1]]
            if len(idx) < 24:
                continue
            sub_view = self._rows(view, idx)
            zc = np.asarray(sub_view[0], dtype=np.float64)
            zm = zc.mean(0)
            z_cent = zc - zm
            v_dir = None
            if basis is not None and vals is not None:
                yc_id = vals[idx]
                ok = (yc_id >= 0) & (yc_id < n_cats)
                if int(ok.sum()) >= 16:
                    z_ok = z_cent[ok]
                    y_ok = basis[yc_id[ok]].astype(np.float64, copy=False)
                    y_ok = y_ok - y_ok.mean(0)
                    a_mat = z_ok.T @ y_ok
                    m_mat = a_mat @ a_mat.T
                    vec = np.ones(zc.shape[1], dtype=np.float64)
                    vec /= max(float(np.linalg.norm(vec)), 1e-12)
                    for _ in range(8):
                        nxt = m_mat @ vec
                        nv = float(np.linalg.norm(nxt))
                        if nv <= 1e-12:
                            break
                        vec = nxt / nv
                    if float(np.linalg.norm(m_mat @ vec)) > 1e-12:
                        v_dir = vec
            if v_dir is None:
                cov_z = z_cent.T @ z_cent
                vec = np.ones(zc.shape[1], dtype=np.float64)
                vec /= max(float(np.linalg.norm(vec)), 1e-12)
                for _ in range(8):
                    nxt = cov_z @ vec
                    nv = float(np.linalg.norm(nxt))
                    if nv <= 1e-12:
                        break
                    vec = nxt / nv
                v_dir = vec
            proj = z_cent @ v_dir
            med = float(np.median(proj))
            right = proj > med
            if int(right.sum()) < 8 or int((~right).sum()) < 8:
                continue
            t2 = np.zeros((len(idx), 2), dtype=np.float64)
            t2[~right, 0] = 1.0
            t2[right, 1] = 1.0
            s2 = self._statistics(t2, sub_view)
            for _ in range(3):
                t2 = self._route(s2, sub_view, weights)[0]
                s2 = self._statistics(t2, sub_view)
            if float(s2['C'][0]) < 6.0 or float(s2['C'][1]) < 6.0:
                continue
            # Conserve total parent variance via the Law of Total Variance along the 1-D split axis:
            # child variances tighten only by the between-child mean displacement (floored at 0.85 * p_var),
            # preventing 32-D log-determinant spikes that would otherwise hijack unrelated neighbor concepts.
            p_mu = mu_par[c_id]
            p_var = var_par[c_id]
            alpha = np.array([float(proj[~right].mean()), float(proj[right].mean())], dtype=np.float64)
            s2_reg = {key: np.asarray(val, dtype=np.float64).copy() for key, val in s2.items()}
            cm2 = np.maximum(s2_reg['Cm'], 1e-12)
            mu2_hat = s2_reg['U'] / cm2
            c_tot2 = max(float(s2_reg['C'].sum()), 1e-12)
            pi_ch = s2_reg['C'] / c_tot2
            mu_children = np.empty_like(mu2_hat)
            for j_ch in range(2):
                nj = float(s2_reg['C'][j_ch])
                w_emp = nj / (nj + m_shrink)
                mu_axis = p_mu + alpha[j_ch] * v_dir
                mu_children[j_ch] = w_emp * mu2_hat[j_ch] + (1.0 - w_emp) * mu_axis
            between_var = (pi_ch[0] * (mu_children[0] - p_mu) ** 2
                           + pi_ch[1] * (mu_children[1] - p_mu) ** 2)
            var_child = np.maximum(p_var - between_var, 0.85 * p_var)
            # Guarantee peak child density <= peak parent density in any dimension r:
            # -0.5 * sum(log(var_child / p_var)) <= -log(max(pi_ch)) prevents neighbor hijacking.
            log_ratio = np.log(var_child / p_var)
            ld_shift = float(-0.5 * np.sum(log_ratio))
            ld_budget = float(max(0.0, -np.log(max(float(pi_ch.max()), 0.5))))
            if ld_shift > ld_budget and ld_shift > 1e-12:
                var_child = p_var * np.exp((ld_budget / ld_shift) * log_ratio)
            for j_ch in range(2):
                mu_j = mu_children[j_ch]
                s2_reg['U'][j_ch] = cm2[j_ch] * mu_j
                s2_reg['Q'][j_ch] = cm2[j_ch] * (mu_j * mu_j + var_child)
            scale_f = float(c_stream[c_id]) / c_tot2
            for key in keys:
                scaled = s2_reg[key] * scale_f
                new_parts[key][c_id] = scaled[0]
                extra_parts[key].append(scaled[1:2])
            parent_extra.append(c_id)
            split_ids.add(c_id)
        if not parent_extra:
            return []
        # Fill free slots first. For each additional successful split, pool
        # two siblings in one slot and give the other to the second child.
        pairs = pairs[:max(0, len(parent_extra) - room)]
        replace = bool(pairs)
        k_new = k_cur + len(parent_extra) - len(pairs)
        slots = list(range(k_cur, k_new)) + [j for i, j in pairs]
        parent_map = np.arange(k_new, dtype=np.int64)
        parent_map[slots] = parent_extra
        new_stats = {}
        for key in keys:
            arr = np.empty((k_new,) + self.statistics[key].shape[1:], dtype=np.float64)
            arr[:k_cur] = new_parts[key]
            for i, j in pairs:
                arr[i] += arr[j]
            arr[slots] = np.concatenate(extra_parts[key], axis=0)
            new_stats[key] = arr
        if replace:
            previous = self.levels[-1].get('parents')
            nest = None if previous is None else previous[:, parent_map]
            if nest is not None:
                for i, j in pairs:
                    mass = c_stream[i] + c_stream[j]
                    if mass > 0.:
                        nest[:, i] = (c_stream[i] * previous[:, i] + c_stream[j] * previous[:, j]) / mass
        else:
            nest = np.zeros((k_cur, k_new), dtype=np.float64)
            nest[parent_map, np.arange(k_new)] = 1.0

        def inherit(old, dest):
            # Neither child has observations assigned before the split.
            dest[:k_cur] = old
            dest[list(split_ids)] = 0.
            for i, j in pairs:
                dest[i] += dest[j]
                dest[j] = 0.
            return dest

        cand_table = {key: inherit(val, np.zeros((k_new,) + val.shape[1:]))
                      for key, val in self.levels[-1]['table'].items()}
        if counts_last is not None and self._is_sparse_counts(counts_last):
            from scipy import sparse
            dest = np.arange(k_cur)
            for i, j in pairs:
                dest[j] = i
            kept = np.ones(k_cur, dtype=np.float32)
            kept[list(split_ids)] = 0.
            pool = sparse.csr_matrix((kept, (dest, np.arange(k_cur))), shape=(k_new, k_cur))
            pool.eliminate_zeros()
            cand_counts = pool @ counts_last
            cand_counts.sort_indices()
        else:
            cand_counts = self._empty_counts(k_new, n_cats)
            if counts_last is not None:
                inherit(counts_last, cand_counts)
        cand_cond = None
        replacing_cond = replace and cond is not None and int(cond['level']) == len(self.levels) - 1
        if cond is not None and (replacing_cond or (
                k_new <= self._cond_max_concepts(cond['d'], cond['L']) and k_new > int(cond['k']))):
            cand_cond = self._init_cond_stats(cond['basis'], label=cond.get('label'),
                                              level=len(self.levels) - int(replace), k=k_new)
            if (cand_cond is not None and int(cond['level']) == len(self.levels) - 1
                    and int(cond['k']) == k_cur and int(cand_cond['d']) == int(cond['d'])):
                for key in ('C', 'Ux', 'Uy', 'Mxx', 'Mxy'):
                    inherit(cond[key], cand_cond[key])
            elif replacing_cond:
                return []
        return [dict(k=k_new, statistics=new_stats, parents=nest, parent=parent_map,
                     table=cand_table, counts=cand_counts, replace=replace, unions=pairs,
                     total=0, checks=0, online=True, cond=cand_cond)]

    TARGET_CANDIDATES = 5                                       # finer levels of the path kept for the review

    def _plan_candidates(self, steps, working, base, weights):
        """Finer levels of the same path, spaced for statistical power and nested inside each other."""
        finer = [step for step in steps if step['restart'] == working['restart']
                 and step['k'] > working['k'] and np.isfinite(step['score'])]
        finer.sort(key=lambda step: step['k'])
        picked, last_k = [], int(working['k'])
        for step in finer:
            min_step = 1 if last_k <= 12 else max(2, int(round(0.25 * last_k)))
            if int(step['k']) >= last_k + min_step:
                picked.append(step)
                last_k = int(step['k'])
                if len(picked) >= self.TARGET_CANDIDATES:
                    break
        root = self._project(base)
        chain, previous = [], self._route(self.statistics, root, weights)[0]
        for step in picked:
            membership = self._route(step['statistics'], root, weights)[0]
            parent = (membership.T @ previous).argmax(1)
            nest = np.zeros((previous.shape[1], membership.shape[1]))
            nest[parent, np.arange(membership.shape[1])] = 1.
            chain.append(dict(k=int(membership.shape[1]), statistics=step['statistics'], parents=nest,
                              parent=parent.astype(np.int64), table=self._statistics(membership, base),
                              counts=self._empty_counts(membership.shape[1], self.outcome['categories']),
                              total=0, checks=0))
            previous = membership
        return chain

    def _materialize_live_subset(self, lv_stats, parents, prior, act_last, kf, sem_basis=None):
        """Exact hierarchical (and optional semantic-tilted) float32 probability rows for ``act_last`` concepts only."""
        n_lv = len(lv_stats)
        act_levels = [None] * n_lv
        act_levels[-1] = np.asarray(act_last, dtype=np.int64)
        for l in range(n_lv - 1, 0, -1):
            p_mat = parents[l] if l < len(parents) else None
            if p_mat is None:
                act_levels[l - 1] = np.arange(lv_stats[l - 1][0].shape[0], dtype=np.int64)
            else:
                sub_p = np.asarray(p_mat)[:, act_levels[l]]
                act_levels[l - 1] = np.flatnonzero(sub_p.max(axis=1) > 1e-9)
        p_sub = None
        base_last = None
        for l, (c_raw, mass, distinct) in enumerate(lv_stats):
            idx = act_levels[l]
            w = kf * distinct[idx]
            if l > 0 and l < len(parents) and parents[l] is not None:
                p_slice = np.asarray(parents[l])[np.ix_(act_levels[l - 1], idx)]
                base = self._apply_parents(p_slice, p_sub, np.float32)
            else:
                base = np.broadcast_to(prior, (len(idx), prior.size))
            if l == n_lv - 1 and sem_basis is not None:
                c_act = lv_stats[-1][0][idx]
                m_act = lv_stats[-1][1][idx]
                d_act = lv_stats[-1][2][idx]
                if base.ndim == 1 or not base.flags.writeable:
                    out_sem = np.broadcast_to(base, (len(idx), prior.size)).astype(np.float32, copy=True)
                else:
                    out_sem = base
                del base, p_sub
                if float(m_act.sum()) > 0.:
                    k_a = len(idx)
                    tsum = np.asarray(c_act @ sem_basis, dtype=np.float32)
                    tsum /= np.maximum(m_act[:, None], np.float32(1e-12))
                    for s0 in range(0, k_a, 128):
                        s1 = min(s0 + 128, k_a)
                        sc = tsum[s0:s1] @ sem_basis.T
                        np.clip(sc, np.float32(-30.), np.float32(30.), out=sc)
                        np.exp(sc, out=sc)
                        sc *= out_sem[s0:s1]
                        sc /= np.maximum(sc.sum(-1, keepdims=True), np.float32(1e-30))
                        w_ch = kf * d_act[s0:s1]
                        sc *= w_ch[:, None]
                        self._add_counts_into(c_act[s0:s1], sc, np.float32)
                        sc /= (m_act[s0:s1] + w_ch)[:, None]
                        out_sem[s0:s1] = sc
                    return out_sem, None
                out_sem *= w[:, None]
                self._add_counts_into(c_act, out_sem, np.float32)
                out_sem /= (m_act + w)[:, None]
                return out_sem, None
            if base.ndim == 1 or not base.flags.writeable:
                p_new = np.broadcast_to(base, (len(idx), prior.size)).astype(np.float32, copy=True)
            else:
                p_new = base
            del base, p_sub
            p_new *= w[:, None]
            c_slice = c_raw[idx]
            self._add_counts_into(c_slice, p_new, np.float32)
            p_new /= (mass[idx] + w)[:, None]
            p_sub = p_new
        return p_sub, base_last

    def _live_head_rows(self, act_ids, head):
        """Return (len(act_ids), V) float32 probability rows for a lazy live head with a <=256-row cache."""
        act_list = [int(c) for c in act_ids]
        if len(act_list) > 256:
            rows_p, _ = self._materialize_live_subset(
                head['lv_stats'], head['parents'], head['prior'],
                np.asarray(act_list, dtype=np.int64), np.float32(head['kappa']),
                sem_basis=head.get('sem_basis'),
            )
            return rows_p
        cache = head.setdefault('cache', {})
        missing = [c for c in act_list if c not in cache]
        if missing:
            if len(cache) + len(missing) > 256:
                cache.clear()
                missing = act_list
            rows_p, _ = self._materialize_live_subset(
                head['lv_stats'], head['parents'], head['prior'],
                np.asarray(missing, dtype=np.int64), np.float32(head['kappa']),
                sem_basis=head.get('sem_basis'),
            )
            for idx_m, c_id in enumerate(missing):
                cache[c_id] = rows_p[idx_m]
        return np.stack([cache[c] for c in act_list], axis=0)

    @staticmethod
    def _reading_weights(t, power):
        """Temper the concept posterior for categorical prediction only."""
        if power == 1.:
            return t
        w = np.power(t, power)
        w /= w.sum(axis=1, keepdims=True)
        return w

    def _calibrate_graph(self, layers, prior, batches, grid):
        """Fit parent shrinkage and posterior temperature together on the same events.

        A diffuse posterior already pools evidence across leaves. Choosing the
        prior strength for hard assignments first would smooth those rows twice.
        Only the observed outcome columns enter this normalized count law.
        """
        powers = (1., .5, .25) if self.projection is not None else (1.,)
        operators = [self._parent_operator(p) for p in self._head_parents()] if len(layers) > 1 else []
        k = layers[-1][0].shape[0]
        size = sum(c.shape[0] for c, _, _ in layers)
        budget = min(128 << 20, self._memory_budget_bytes() // 16)
        batch = max(1, min(2048, budget // (8 * (size + (4 + len(powers)) * k))))
        scores = []
        prior = np.asarray(prior).ravel()
        for weights, targets in batches:
            for start in range(0, len(targets), batch):
                sl = slice(start, start + batch)
                cols, inv = np.unique(targets[sl], return_inverse=True)
                evidence = [(self._count_slice_cols(c, cols), m.ravel(), np.maximum(d.ravel(), 1))
                            for c, m, d in layers]
                reading = [self._reading_weights(weights[sl], power) for power in powers]
                values = np.empty((len(powers), len(grid), len(inv)))
                for a, kappa in enumerate(grid):
                    p = prior[cols]
                    for depth, (counts, mass, distinct) in enumerate(evidence):
                        if depth:
                            p = self._apply_parents(operators[depth - 1], p, np.float64)
                        w = kappa * distinct[:, None]
                        p = (counts + w * p) / (mass[:, None] + w)
                    selected = p[:, inv]
                    for b, t in enumerate(reading):
                        values[b, a] = np.einsum('ij,ji->i', t, selected)
                scores.append(np.log(np.maximum(values, 1e-300)))
        ll = np.concatenate(scores, axis=2)
        ix = ll.mean(2).argmax(1)
        best = ll[np.arange(len(powers)), ix]
        b = int(best.mean(1).argmax())
        if b and not self._paired_accepts(best[b] - best[0]):
            b = 0
        return float(grid[ix[b]]), powers[b]

    @staticmethod
    def _live_weights(t):
        """Sparse approximation per observation, independent of other rows in its batch."""
        w = np.array(t, dtype=np.float32, copy=True)
        w[w <= np.minimum(1e-5, w.max(axis=1, keepdims=True) * 0.5)] = 0.
        w /= w.sum(axis=1, keepdims=True, dtype=np.float64)
        return w

    def _live_reading(self, head):
        """Reconstruct the live graph law once, in vocabulary tiles when needed."""
        parts = [dict(counts=c, mass=m[:, None], distinct=d[:, None]) for c, m, d in head['lv_stats']]
        table = dict(parts[-1], shallow=parts[:-1], prior=head['prior'], kappa=head['kappa'])
        basis = head.get('sem_basis')
        if basis is not None:
            table.update(embeddings=basis, target_sum=table['counts'] @ basis)
        return self._prepare_reading(table)

    def _live_mixture(self, w, head):
        """Accumulate the leaf mixture without retaining all active K by V rows."""
        # With multiple parents a small group of leaves may reach almost
        # every ancestor. Bound the full ancestry by vocabulary tiles too.
        levels = head.get('lv_stats')
        if levels and self._tile_width(dict(counts=levels[-1][0])):
            from scipy import sparse
            reading = self._live_reading(head)
            weights = sparse.csr_matrix(w) if np.count_nonzero(w) < w.size // 4 else w
            out = np.empty((len(w), reading.shape[1]), np.float32)
            for cols in reading.tiles():
                out[:, cols[0]:cols[-1] + 1] = weights @ self._reading_columns(reading, cols)
            return out
        active = np.flatnonzero(w.any(axis=0))
        out = np.zeros((len(w), len(head['prior'])), dtype=np.float32)
        for start in range(0, len(active), 256):
            ids = active[start:start + 256]
            out += w[:, ids] @ self._live_head_rows(ids, head)
        return out

    @staticmethod
    def _review_indices(indices, large):
        """Keep calibration and judgment disjoint, including with missing outcomes."""
        n = len(indices)
        size = min(2048 if large else 512, max(8, n // 2))
        fit = indices[np.linspace(0, n - 1, size, dtype=np.int64)]
        return fit, np.setdiff1d(indices, fit, assume_unique=True)

    def _graph_batches(self, data, values, indices):
        """Only need routed leaves and observed columns for the graph calibration."""
        weights = self._weights(0.)
        for start in range(0, len(indices), 512):
            rows = indices[start:start + 512]
            view = self._seen(self._rows_at(data, rows))[0]
            yield self._route(self.statistics, view, weights)[0], values[rows]

    def _outcome_live_nll(self, data, values, grid=(2., 8.), build_head=True, *, review_sample=False,
                          persp_cache=None, sym_ctx=None):
        """Fit graph pooling on a broad sample, then score one fixed subset.

        Counts only require the observed categories. The semantic and local
        normalizers require the entire vocabulary and stay bounded to 512
        events. A review supplies its preselected calibration rows directly.
        """
        self._live_head = None
        out = getattr(self, 'outcome', None)
        if out is None or values is None:
            return None
        self._flush_outcome_counts()
        counts = list(out.get('counts') or [])
        parts = out.get('identity')
        if not counts and not parts:
            return None
        values = np.asarray(values, np.int64)
        known = (values >= 0) & (values < out['categories'])
        if int(known.sum()) < 8:
            return None
        is_large = int(out['categories']) > 256
        idx = np.flatnonzero(known)
        graph_batches = None
        if is_large and len(idx) > 512:
            if review_sample or len(idx) > 1024:
                if not review_sample:
                    idx, _ = self._review_indices(idx, large=True)
                graph_batches = self._graph_batches(data, values, idx)
            idx = idx[np.linspace(0, len(idx) - 1, 512, dtype=np.int64)]
        y = values[idx]
        data = self._rows_at(data, idx)
        sym_ctx = self._slice_sym_ctx(sym_ctx, idx)
        if counts:
            prior = self._count_col_sums(counts[0]) + 1.
        else:
            prior = np.ones(out['categories'])
        prior = (prior / prior.sum()).astype(np.float32)
        memberships = self._memberships_data(data) if counts else []
        parents = [level.get('parents') for level in (getattr(self, 'levels', None) or ())]
        columns = self._identity_columns()
        codes = self._identity_codes(data, columns) if parts else None
        identity = (self._identity_head([list(part) for part in parts], columns, out['categories'], prior, [])
                    if parts and parts[0] else None)
        cond = out.get('cond')
        sem_basis = (np.asarray(cond['basis'], np.float32)
                     if (cond is not None and cond.get('basis') is not None and is_large)
                     else None)
        lv_stats = []
        if counts:
            for c_raw in counts:
                mass64, distinct64 = self._count_mass_distinct(c_raw)
                mass = mass64.astype(np.float32)
                distinct = np.maximum(distinct64, 1).astype(np.float32)
                lv_stats.append((c_raw, mass, distinct))
        eval_grid = KAPPA_GRID if is_large else grid
        best = None
        best_kappa = float(eval_grid[0])
        eval_p = None
        sem_won = False

        if counts:
            if graph_batches is None:
                graph_batches = [(memberships[-1], y)]
            best_kappa, power = self._calibrate_graph(lv_stats, prior, graph_batches, eval_grid)
            m_work_sub = self._reading_weights(memberships[-1], power)
            # Apply the same row-wise pruning and normalization to every
            # full-vocabulary score and to live prediction.
            tw = self._live_weights(m_work_sub)
            for basis in ([None, sem_basis] if sem_basis is not None else [None]):
                candidate = self._live_mixture(tw, dict(lv_stats=lv_stats, parents=parents, prior=prior,
                                                        kappa=best_kappa, sem_basis=basis))
                prob = candidate[np.arange(len(y)), y]
                score = float(-np.log(np.maximum(prob.astype(np.float64), 1e-300)).mean())
                if eval_p is None or score < best:
                    best, eval_p, sem_won = score, candidate, basis is not None
                del candidate
        elif identity is not None:
            for kappa in eval_grid:
                q = self._identity_prob(identity, codes, y, kappa)
                held = float(-np.log(np.maximum(q, 1e-300)).mean())
                if best is None or held < best:
                    best = held
                    best_kappa = float(kappa)
        else:
            return None

        best_cond = None
        best_theta = None
        eval_is_log = False
        tol_p = 1.0 if is_large else 1.2
        if eval_p is not None and cond is not None and float(cond['C'].sum()) >= 512 and cond['level'] < len(memberships):
            use_fine = cond['level'] < len(memberships) - 1
            mu_work = self._working_mu_x(cond.get('label'), basis_proj=cond.get('B')) if use_fine else None
            lam_grid, betas, tol = self._conditional_grid(cond, is_large)
            if is_large and len(lam_grid) > 2:
                prev_lam = getattr(self, '_last_live_lam', None)
                if prev_lam in lam_grid:
                    if not review_sample:
                        lam_grid = (prev_lam,)
                    else:
                        li = lam_grid.index(prev_lam)
                        lo_i = max(0, li - 1) if li == len(lam_grid) - 1 else li
                        lam_grid = lam_grid[lo_i:lo_i + 2]
            if is_large and len(betas) > 3:
                prev_beta = getattr(self, '_last_live_beta', None)
                if prev_beta in betas:
                    bi = betas.index(prev_beta)
                    if not review_sample:
                        lo_b = max(0, min(bi - 1, len(betas) - 2))
                        betas = betas[lo_b:lo_b + 2]
                    else:
                        lo_b = max(0, min(bi - 1, len(betas) - 3))
                        betas = betas[lo_b:lo_b + 3]
            tol_p = tol
            m_cond = self._ancestor_weights(m_work_sub, cond['level'])
            transport = m_cond is not None
            m_work = m_work_sub if transport else memberships[-1]
            if not transport:
                m_cond = memberships[cond['level']]
            self._log_base_inplace(eval_p)
            eval_is_log = True
            baseline = eval_p[np.arange(len(y)), y].astype(np.float64)
            basis_t = np.ascontiguousarray(cond['basis'].T, dtype=np.float32)
            for lam in lam_grid:
                solved = self._solve_conditional(cond, lam, mu_work=mu_work)
                if solved is None:
                    continue
                theta = self._conditional_theta(solved, data, m_cond, t_work=m_work)
                lls = self._conditional_grid_ll(eval_p, theta, y, basis_t, betas)
                for b in betas:
                    cand_nll = float(-lls[float(b)].mean())
                    if cand_nll < best:
                        best = cand_nll
                        best_cond = dict(solved, beta=float(b), transport=transport)
                        best_theta = theta
                        best_ll = lls[float(b)]
                del solved
            if best_cond is not None and not self._paired_accepts(best_ll - baseline, tolerance=tol):
                best_cond = None
                best_theta = None
                best = -float(baseline.mean())
            if best_cond is not None:
                self._last_live_lam = best_cond.get('lam')
                self._last_live_beta = best_cond.get('beta')
                innov_c = persp_cache.setdefault('_innov', {}) if persp_cache is not None else None
                if is_large and len(y) > 256:
                    sub_r = np.linspace(0, len(y) - 1, 256, dtype=np.int64)
                    loss = self._refine_reading(None, dict(prior=prior), best_theta[sub_r], y[sub_r],
                                                best_cond, self._rows_at(data, sub_r), tol,
                                                log_base=eval_p[sub_r], innov_cache=innov_c)
                else:
                    loss = self._refine_reading(None, dict(prior=prior), best_theta, y, best_cond, data,
                                                tol, log_base=eval_p, innov_cache=innov_c)
                if loss is not None:
                    best = loss
        best_persp = None
        if eval_p is not None and out.get('perspectives') and getattr(self, 'perspectives', None):
            if not eval_is_log:
                self._log_base_inplace(eval_p)
                eval_is_log = True
            th_in = best_theta
            if best_cond is not None and best_theta is not None and best_cond.get('innovation') is not None:
                th_in = (best_theta, innovation.coordinates(data[0], best_cond['innovation']))
            p_head, p_loss = self._calibrate_perspectives(
                None, dict(prior=prior), th_in, y, best_cond, data, tol_p,
                log_base=eval_p, persp_states=out.get('perspectives'),
                max_rows=(256 if is_large else 512), persp_cache=persp_cache, max_steps=1,
            )
            if p_head is not None and p_loss is not None:
                best_persp = p_head
                best = p_loss
        best_disc = None
        if eval_p is not None and out.get('disc') is not None:
            if not eval_is_log:
                self._log_base_inplace(eval_p)
                eval_is_log = True
            th_d_in = best_theta
            if best_cond is not None and best_theta is not None and best_cond.get('innovation') is not None:
                th_d_in = (best_theta, innovation.coordinates(data[0], best_cond['innovation']))
            d_head, d_loss = self._calibrate_discriminative(
                None, dict(prior=prior), th_d_in, y, best_cond, best_persp, data, tol_p,
                out.get('disc'), sym_ctx=sym_ctx, log_base=eval_p,
                max_rows=(256 if is_large else 512), max_steps=1,
            )
            if d_head is not None and d_loss is not None:
                best_disc = d_head
                best = d_loss
        if build_head and counts:
            self._live_head = dict(
                categories=[f't{v}' for v in range(out['categories'])],
                lazy=True,
                routing_power=power,
                lv_stats=lv_stats,
                parents=parents,
                prior=prior,
                kappa=best_kappa,
                sem_basis=(sem_basis if sem_won else None),
                conditional=best_cond,
                perspectives=best_persp,
                discriminative=best_disc,
                cache={},
            )
        return best

    def _outcome_review(self, data, values, reading=None, build_head=False, sym_ctx=None):
        """Promote the working level to the next finer candidate when it reads the outcome significantly better."""
        out = getattr(self, 'outcome', None)
        if out is None or not self.candidates or values is None:
            return False
        cand = self.candidates[0]
        if cand.get('online') and int(out['categories']) > 256:
            min_total = min(200_000, max(10_000, 150 * int(cand['k'])))
            if int(cand.get('total', 0)) < min_total:
                return False
        self._flush_outcome_counts()
        values = np.asarray(values, np.int64)
        known = (values >= 0) & (values < out['categories'])
        if int(known.sum()) < 10 or not out.get('counts'):
            return False
        if not cand.get('replace') and cand['parents'].shape[0] != len(self.statistics['C']):
            self.candidates = []
            return False
        # Stage the exact graph that would be installed, including compaction,
        # ancestry and operator inheritance. Copy metadata only, never the
        # accumulated moments, sparse counts or vocabulary.
        trial = copy(self)
        trial.levels = [dict(level) for level in self.levels]
        trial.outcome = dict(out, counts=list(out['counts']))
        if out.get('cond') is not None:
            trial.outcome['cond'] = dict(out['cond'])
        self._measured_parents(cand)
        proposal = dict(cand)
        if cand.get('cond') is not None:
            proposal['cond'] = dict(cand['cond'])
        trial.candidates = [proposal, *self.candidates[1:]]
        trial._install_candidate()

        # Compare normalized predictions of the same events, after all
        # conditional corrections. Reuse the selected reading for progress.
        indices = np.flatnonzero(known)
        large = int(out['categories']) > 256
        fit, judge = self._review_indices(indices, large)
        calibration = self._rows_at(data, fit)
        sym_base = sym_ctx
        disc_cur = out.get('disc')
        if disc_cur is not None and sym_base is not None and sym_base.get('lags') is not None and (
            disc_cur.horizons or getattr(disc_cur, 'state_layers', 0) > 0
        ):
            sym_clean = dict(sym_base)
            sym_clean.pop('traces', None)
            sym_clean.pop('state_h', None)
            sym_base = self._materialize_sym_traces(disc_cur.export_reading(), sym_clean)
            sym_base['_traces_e_id'] = (id(disc_cur.E), int(disc_cur.rows_seen))
        sym_fit = self._slice_sym_ctx(sym_base, fit)
        sym_judge = self._slice_sym_ctx(sym_base, judge)
        reuse = large and len(fit) >= 512

        p_cache = {}

        def evaluate(graph):
            live = graph._outcome_live_nll(calibration, values[fit], review_sample=True,
                                           persp_cache=p_cache, sym_ctx=sym_fit)
            head = graph._live_head
            if not (reuse and build_head):
                graph._live_head = None
            probability = graph._live_reading(head)
            scores = graph._reading_logp(head, probability, values[judge],
                                         lambda sl: self._rows_at(data, judge[sl]),
                                         sym_ctx=sym_judge)
            return live, scores

        base, current = evaluate(self)
        score, finer = evaluate(trial)
        accept = self._paired_accepts(finer - current)
        if reading is not None and reuse:
            reading['nll'] = score if accept else base
        if not accept:
            cand['checks'] = int(cand.get('checks', 0)) + 1
            limit = 5 if cand.get('online') else 2
            if cand['checks'] >= limit:
                self.candidates = []
                if cand.get('online'):
                    stalls = int(getattr(self, '_growth_stalled', 0) or 0) + 1
                    self._growth_stalled = stalls
                    cooldown = min(200_000, max(int(getattr(self, 'chunk_rows', 100_000)), 50_000) * (1 << min(stalls - 1, 1)))
                    self._growth_next_row = int(getattr(self, 'rows', 0) or 0) + cooldown
            return False

        self.levels, self.statistics, self.cross = trial.levels, trial.statistics, trial.cross
        self.outcome, self.candidates, self._live_head = trial.outcome, trial.candidates, trial._live_head
        if self.outcome.get('disc') is not None and 'disc_level' in self.outcome:
            self.outcome['disc'].concept_level = int(self.outcome['disc_level'])
        self._growth_stalled = 0
        self._growth_next_row = 0
        return True

    def _inherit_operators(self, candidate, old_cond):
        """Transport the conditional prior along the same paths as the category prior."""
        replace = bool(candidate.get('replace'))
        level = int(old_cond['level'])
        lam = (150. if old_cond.get('B') is not None else 400.) if self.outcome['categories'] > 256 else 10.
        solved = self._solve_conditional(old_cond, lam)
        if solved is None:
            return
        prior = solved['W']
        if replace and level == len(self.levels) - 1:
            # At equal depth the old leaves are being removed. Pool donors
            # by their observed mass, and use the original leaf for both children.
            for i, j in candidate['unions']:
                a, b = old_cond['C'][[i, j]]
                if a + b > 0.:
                    prior[i] = (a * prior[i] + b * prior[j]) / (a + b)
            mapping = np.asarray(candidate['parent'], dtype=np.int64)
        else:
            ancestors = self.levels[level + 1:len(self.levels) - int(replace)]
            for node in [*ancestors, candidate]:
                edges = node.get('parents')
                if edges is None:
                    return
                flat = prior.reshape(len(prior), -1)
                flat = self._apply_parents(self._parent_operator(edges), flat, np.float32)
                prior = flat.reshape(-1, *prior.shape[1:])
            mapping = np.arange(len(prior))
        candidate['cond'].update(prior_W=prior, prior_map=mapping)

    def _install_candidate(self):
        out = self.outcome
        cand = self.candidates[0]
        replace = bool(cand.get('replace'))
        old_cond = out.get('cond')
        cand_cond = cand.get('cond')
        if cand_cond is not None and old_cond is not None and float(old_cond['C'].sum()) > 1e-6:
            self._inherit_operators(cand, old_cond)

        disc_obj = out.get('disc')
        disc_lv = (int(out['disc_level']) if 'disc_level' in out
                   else int(getattr(disc_obj, 'concept_level', 0 if (disc_obj is not None and disc_obj.k_concepts > 0) else -1)))
        if replace:
            self.levels.pop()
            out['counts'].pop()
            if disc_lv >= len(self.levels):
                out['disc_level'] = disc_lv = -1
        elif len(self.levels) >= self._effective_max_levels() and len(self.levels) > 2:
            protected = {0, len(self.levels) - 1}
            if old_cond is not None and cand_cond is None:
                protected.add(int(old_cond['level']))
            if 0 <= disc_lv < len(self.levels):
                protected.add(disc_lv)
            droppable = [i for i in range(1, len(self.levels) - 1) if i not in protected]
            if droppable:
                ks = [max(int(len(lv['mass'])), 1) for lv in self.levels]
                drop_idx = min(droppable, key=lambda i: float(np.log(ks[i + 1] / ks[i - 1])))
                p_drop = self.levels[drop_idx].get('parents')
                p_next = self.levels[drop_idx + 1].get('parents')
                if p_drop is not None and p_next is not None:
                    self.levels[drop_idx + 1]['parents'] = (
                        np.asarray(p_drop, dtype=np.float64) @ np.asarray(p_next, dtype=np.float64))
                del self.levels[drop_idx]
                del out['counts'][drop_idx]
                if old_cond is not None and cand_cond is None and drop_idx < int(old_cond['level']):
                    old_cond['level'] = int(old_cond['level']) - 1
                if disc_lv >= 0 and drop_idx < disc_lv:
                    disc_lv -= 1
                    out['disc_level'] = disc_lv

        if not replace and getattr(self, 'projection', None) is not None and self.levels:
            # Archived projected ancestor layers only need C and U (float32) for inspection/export.
            prev_tbl = self.levels[-1].get('table')
            if isinstance(prev_tbl, dict) and 'C' in prev_tbl and 'U' in prev_tbl:
                self.levels[-1]['table'] = dict(
                    C=np.asarray(prev_tbl['C'], dtype=np.float64),
                    U=np.asarray(prev_tbl['U'], dtype=np.float32),
                )
        self.statistics = cand['statistics']
        mass_vec = np.asarray(self.statistics['C'], dtype=np.float64)
        new_level = dict(
            depth=len(self.levels) + 1,
            concepts=int(cand['k']),
            pair_criterion=0.0,
            score=0.0,
            mass=mass_vec / max(float(mass_vec.sum()), 1e-12),
            parents=None if cand['parents'] is None else np.asarray(cand['parents'], dtype=np.float64),
            statistics=self.statistics,
            table=cand['table'],
        )
        self.levels.append(new_level)
        out['counts'].append(cand['counts'])
        if cand_cond is not None:
            cand_cond['level'] = len(self.levels) - 1
            out['cond'] = cand_cond
        # Delayed geometric compaction: keep the immediate parent intact for freshly split leaves,
        # and compact an older intermediate ancestor once its established child is well-populated.
        # Exact matrix product p_gp @ p_ch preserves column stochasticity for both hard and measured parents.
        if not replace and bool(cand.get('online')) and len(self.levels) >= 5:
            gp_idx = len(self.levels) - 3
            cond_now = out.get('cond')
            cond_lv = int(cond_now['level']) if cond_now is not None else -1
            if gp_idx >= 1 and gp_idx != cond_lv and gp_idx != disc_lv:
                k_above = max(int(len(self.levels[gp_idx - 1]['mass'])), 1)
                k_gp = max(int(len(self.levels[gp_idx]['mass'])), 1)
                k_child = max(int(len(self.levels[gp_idx + 1]['mass'])), 1)
                p_gp = self.levels[gp_idx].get('parents')
                p_ch = self.levels[gp_idx + 1].get('parents')
                if (p_gp is not None and p_ch is not None
                        and k_gp < int(round(1.75 * k_above)) and k_child <= int(round(2.6 * k_above))):
                    self.levels[gp_idx + 1]['parents'] = (
                        np.asarray(p_gp, dtype=np.float64) @ np.asarray(p_ch, dtype=np.float64))
                    del self.levels[gp_idx]
                    del out['counts'][gp_idx]
                    if cond_now is not None and gp_idx < int(cond_now['level']):
                        cond_now['level'] = int(cond_now['level']) - 1
                    if disc_lv >= 0 and gp_idx < disc_lv:
                        disc_lv -= 1
                        out['disc_level'] = disc_lv
        for idx_lv, lv in enumerate(self.levels):
            lv['depth'] = idx_lv + 1
        self.cross = None
        self.candidates = self.candidates[1:]
        return True

    def _finish(self, read, counted=False, start=0, sums=None, checkpoint=None, checkpoint_rows=0):
        """Every row of the table is added to the concepts of the working level, as it recognizes them."""
        total, cross, done = sums, None, int(start)
        saved = done
        items = read() if counted else read(start)
        for item in items:
            frame, counts = item if counted else (item, None)
            done += len(frame)
            self._tell('finish', rows=done, total=self.rows, concepts=len(self.statistics['C']))
            data = self._seen(self.encoder.transform(frame))[0]
            t = self._route(self.statistics, data, self.train_weights)[0]
            if counts is not None:
                t = t * counts[:, None]
            part = self._statistics(t, data)
            total = part if total is None else {key: total[key]+part[key] for key in part}
            if self.cross is not None:
                products = self._cross(t, data)
                cross = products if cross is None else cross+products
            if checkpoint is not None and checkpoint_rows and done - saved >= checkpoint_rows:
                saved = done
                checkpoint('finish', dict(phase='finish', rows=self.rows, done=done, total=total))
        self.statistics = total
        if self.cross is not None:
            self.cross = cross
        self.levels[-1]['statistics'] = self.statistics

    @staticmethod
    def _ladder(start, stop, slots):
        """Positions of the intermediate levels: equally spaced in the log of the concepts."""
        if slots < 1 or start < 1 or stop <= start:
            return []
        ratio = (float(stop)/float(start))**(1./(slots+1))
        return [start*ratio**(j+1) for j in range(slots)]

    def _learn(self, base, progress=None, specific=None, target=None):
        n = len(base[0])
        identity = (getattr(self, 'outcome', None) or {}).get('identity')   # levels counted before the graph
        self.candidates, self.outcome = [], None            # finer levels and their counts, when the outcome is read
        self.kappa, self.distinct = self.kappa0, self.distinct0  # the search runs on the model's own settings
        root = self._project(base)
        self._roots(root)
        features = root[0].shape[1]+len(self.encoder.categorical)-len(self.labels)
        weights = self.train_weights = self._weights(float(max(features, 1)))   # targets weigh as much as all features
        rng = np.random.default_rng(self.seed)
        judged = np.sort(rng.choice(n, min(n, self.judged_rows), replace=False))

        # Level 1: the general concepts of the whole table, on the scale of the root.
        general = self._path(root, weights, judged, rng, progress, specific=specific)
        single = min(general, key=lambda step: step['k'])
        first = self._most_general(general)
        if first['pair_criterion'] <= 1e-9:
            first = single                                       # nothing is more alike than the average pair
        particular, local = [], root
        if first['k'] > 1:
            # The same search again on the table as the general concepts give it: centred and scaled
            # by the concept of each row, recognized from what is observed when the model is used.
            # What is distinct only inside a general concept becomes visible, and what is the same
            # in several general concepts becomes one concept.
            local = self._context(first['statistics'], root, self._weights(0.))
            # Behaviours shared by several general concepts are few by nature: the search starts from few.
            particular = self._path(local, weights, judged, rng, restarts=1, start=self.shared_start)
        # Working level: the most general step that reads unseen rows as well as the best one.
        every = general+particular
        best = max(every, key=lambda step: step['score'])
        # Ties are ties: rounding must not make a finer level look better than a general one.
        # Most general: fewest nodes in the graph. A level seen through the general concepts needs them too.
        nodes = lambda step: step['k']+(first['k'] if step['data'] is not root else 0)
        working = min((step for step in every if step['score'] >= best['score']-best['error']-1e-9),
                      key=lambda step: (nodes(step), -step['score']))
        local_work = any(step is working for step in particular)
        data, pool = (local, particular) if local_work else (root, general)
        # Levels between the general concepts and the working level: spaced by genuine ~2x resolution
        # steps so small samples never cram redundant layers and online morphogenesis grows both layers
        # and concepts organically as more rows arrive.
        init_slots = min(self._effective_max_levels() - 2,
                         max(0, int(np.floor(np.log2(max(working['k'], 2) / max(first['k'], 1)))) - 1))
        positions = self._ladder(first['k'], working['k'], init_slots)
        levels, current = [], None
        if local_work or first['k'] < working['k']:
            levels, current = [first], first
        while current is not None and len(levels) < init_slots + 1:
            # Candidates are the steps of the generalization that produced the working level.
            finer = current['k'] if current['data'] is data else 1
            between = [step for step in pool if step['restart'] == working['restart']
                       and finer < step['k'] < working['k']]
            if not between or not positions:
                break
            aim = positions[min(len(levels)-1, len(positions)-1)]
            following = min(between, key=lambda step: (abs(float(np.log(max(step['k'], 1)/aim))), step['k']))
            levels.append(following)
            current = following
        self.statistics = self._em(working['statistics'], data, weights, 20)
        levels = [level for level in levels if level['data'] is not data or level['k'] < len(self.statistics['C'])]
        # The working level is chosen by judgment, so its size says nothing against the level above:
        # what counts is whether the pairs that share one of its concepts are more alike than they
        # were in the level above. If they are not (a tie), the level above is not a separate level;
        # without a target nothing else justifies the working level, and the level above takes its place.
        while levels:
            final = self._hard(self._route(self.statistics, data, weights)[0])
            against = self._context(levels[-1]['statistics'], levels[-1]['data'], weights, hard=True)
            if self.pair_criterion(self._statistics(final, against), within=True) > TIE:
                break
            if not self.labels:
                working = levels.pop()
                data = working['data']
                self.statistics = self._em(working['statistics'], data, weights, 20)
            elif len(levels) > 1:
                levels.pop()
            elif data is not root:                               # level 1 again, seen through itself
                working, data = first, root
                self.statistics = self._em(working['statistics'], data, weights, 20)
                levels.pop()
            else:
                break
        levels.append(working)
        self.cross, self.cov = None, np.zeros(0, int)
        if data is root:
            self._together(data, weights, judged)
        chosen = levels[-1]
        self.path = [dict(k=step['k'], score=step['score'], restart=step['restart']) for step in general if np.isfinite(step['score'])]
        self.selection = dict(best_k=best['k'], best_score=best['score'], standard_error=best['error'],
                              chosen_k=chosen['k'], chosen_score=chosen['score'])
        # The graph: levels, the dense matrices between consecutive levels, edges inside the last level.
        self.above = first['statistics'] if data is not root else None      # the working level reads rows through level 1
        routed = [self._route(level['statistics'], level['data'], weights)[0] for level in levels[:-1]]
        last = self._route(self.statistics, data, weights)[0]
        routed.append(last)
        self.levels, above = [], root
        for place, (level, membership) in enumerate(zip(levels, routed)):
            mass = membership.sum(0)
            statistics = self.statistics if place == len(levels)-1 else level['statistics']
            parents = None
            if place:                                            # P(concept of the level above | concept): columns sum to one
                parents = (routed[place-1].T@membership)/np.maximum(mass, 1e-12)
            criterion = self.pair_criterion(self._statistics(self._hard(membership), above))
            above = self._context(statistics, level['data'], weights, hard=True)
            # ``table``: the same concepts summed over the rows as they are in the table, whatever
            # level they are seen through: what a person reads when inspecting the concept.
            self.levels.append(dict(depth=place+1, concepts=int(membership.shape[1]), pair_criterion=criterion,
                                    score=level['score'], mass=mass/n, parents=parents, statistics=statistics,
                                    table=self._statistics(membership, base)))
        first_edge, second_edge, weight = self._edges(last)
        self.edges = [(int(i), int(j), float(w/n)) for i, j, w in zip(first_edge, second_edge, weight)]
        self._judge_reading(data, weights, judged)
        self.final_score = float(self._score(self.statistics, data, weights, judged).mean())
        if target is not None:                                  # the outcome is counted as the corpus is read
            t_vals, t_cats = target[0], int(target[1])
            t_basis = target[2] if len(target) > 2 else None
            t_label = target[3] if len(target) > 3 else None
            self.outcome = dict(categories=t_cats,
                                counts=[self._empty_counts(int(len(level['mass'])), t_cats)
                                        for level in self.levels], total=[0]*len(self.levels),
                                identity=identity, cond=None)       # the identity counts survive the graph
            if data is root and t_cats <= 256:                  # finer levels of the same path, to promote later
                self.candidates = self._plan_candidates(general, working, base, weights)
            if t_basis is not None:
                cond = self._init_cond_stats(t_basis, label=t_label)
                self.outcome['cond'] = cond
                if cond is not None and t_cats <= 512:
                    self.outcome['innovation'] = innovation.allocate(
                        cond.get('B'), t_cats, self._memory_budget_bytes())
            if getattr(self, 'perspectives', None):
                self.outcome['perspectives'] = perspectives.init_counts(self.perspectives, t_cats)
            if t_vals is not None:                              # the rows the graph learns on count once
                self._add_outcome(base, t_vals, identity=False)
        return self

    def _judge_reading(self, data, weights, judged):
        """The weight of the level above in the reading, chosen by the judgment once the concepts are found.

        The concepts are searched with kappa pseudo-members; then the reading weighs the level above by
        kappa times the values a concept has (categorical_reading), with the kappa that reads the judged
        rows best. The same rule, chosen the same way, reads the text (acan/lm/concept_lm.py).
        """
        self.distinct = True
        scores = []
        for value in KAPPA_GRID:
            self.kappa = value
            scores.append(float(self._score(self.statistics, data, weights, judged).mean()))
        self.kappa = KAPPA_GRID[int(np.argmax(scores))]

    # ---- use -------------------------------------------------------------------
    @property
    def concepts(self):
        return len(self.statistics['C'])

    def _seen(self, data):
        """Rows as the working level sees them, and the centre the level above gives to each."""
        rdata = self._project(data)
        if self.above is None:
            return rdata, np.zeros_like(rdata[0])
        centre = self._above(self.above, rdata, self._weights(0.))[1]
        return self._context(self.above, rdata, self._weights(0.)), centre

    def concept_coordinates(self, frame, values, mass):
        """Compile a finite training dictionary as (general responsibilities, residuals).

        Each row of frame is an observed profile, values its numeric view to
        reconstruct and mass its training frequency. Compile once, never
        re-estimate the centres on a prediction batch. No order or labels
        participate in the transformation.
        """
        values = np.asarray(values, np.float32)
        mass = np.asarray(mass, np.float64)
        if (values.ndim != 2 or len(values) != len(frame) or mass.shape != (len(frame),)
                or not np.isfinite(values).all() or not np.isfinite(mass).all()
                or (mass < 0).any() or mass.sum() <= 0):
            raise ValueError("Servono profili finiti e masse non negative con somma positiva.")
        data = self.encoder.transform(frame)
        general = self._graph_levels()
        if general:
            q = self._route(general[0], self._project(data), self._weights(0.))[0]
        else:
            q = self.assignments(frame)
        q = q.astype(np.float32)
        mu = ((q.T * mass) @ values) / np.maximum((mass @ q)[:, None], 1e-12)
        return q, (values - q @ mu).astype(np.float32)

    def assignments(self, frame, observed_only=True):
        data = self._seen(self.encoder.transform(frame))[0]
        weights = self._weights(0.) if observed_only else self.train_weights
        return self._route(self.statistics, data, weights)[0]

    def _graph_levels(self):
        """The statistics of the levels that can be routed, from the general to the working one.

        A level is routable when it kept the full statistics of its concepts; the working level
        always has them. A checkpoint of an older version stored only counts and sums for the
        levels above, and the reading falls back to the working level alone.
        """
        levels = list(getattr(self, 'levels', None) or ())
        if len(levels) < 2:
            return []
        out = []
        for li, level in enumerate(levels):
            stats = self.statistics if li == len(levels) - 1 else (level.get('statistics') or {})
            if not all(key in stats for key in ('C', 'Cm', 'U', 'Q')):
                return []
            out.append(stats)
        return out

    def _level_memberships(self, frame, root=None):
        """Responsibility of every level of the graph for the rows of ``frame``, general first."""
        return self._memberships_data(self.encoder.transform(frame) if root is None else root)

    def _above_membership(self, data, weights):
        """Responsibilities of the level just above the working one, on the working level's data."""
        levels = list(getattr(self, 'levels', None) or ())
        stats = (levels[-2].get('statistics') or {}) if len(levels) >= 2 else {}
        if not stats or not all(key in stats for key in ('C', 'Cm', 'U', 'Q')):
            return None
        if self.above is not None and len(levels) < 3:      # level 1 lives on the root, not on this data
            return None
        return self._route(stats, data, weights)[0]

    def finish_outcome(self, label, categories, validation, hierarchical=True, embeddings=None):
        """Build the head that reads a categorical outcome from the counts collected while reading.

        The counts are ``self.outcome``: one matrix for every level of the graph and the nested
        levels of the categorical columns, counted inside every row (``_add_outcome``). ``validation``
        are ``(frame, values)`` pairs of rows that took no part in the counts: they choose the
        smoothing, the prior of the reading (the graph above, or the frequency of the table),
        the within-concept conditional operator and the weight of the identity reading. ``embeddings``
        is the target basis of the codec, when there is one: the sum of the target vectors of a level
        is the counts times the basis. A table read in memory, a table read a chunk at a time and the
        text come through here.
        """
        self._flush_outcome_counts()
        out = getattr(self, 'outcome', None)
        if not out or not out.get('counts') or not len(out['counts']):
            return None
        parts = out.get('identity') if hierarchical else None
        vectors = basis = None
        if embeddings is not None:                            # the profile of the followers in the target basis
            basis = np.asarray(embeddings, np.float64)
            last_c = out['counts'][-1]
            vectors = [np.asarray(last_c @ basis.astype(np.float32 if self._is_sparse_counts(last_c) else np.float64),
                                  np.float64)]
        head = self._fit_outcome_head(label, categories, out['counts'], parts, vectors, basis, validation,
                                      cond=out.get('cond'), persp_states=out.get('perspectives'),
                                      disc_model=out.get('disc'))
        if head is None:
            return None
        self.observed_targets = getattr(self, 'observed_targets', None) or {}
        self.observed_targets[label] = head
        getattr(self, 'category_regions', {}).pop(label, None)
        return head

    def _level_evidence(self, head, weights, cols, coefficients=None):
        """Conditional log evidence on the DAG. Never expand a node into paths.

        During calibration return one feature per level. For prediction fold
        the weighted increments down the edges before multiplying by the leaf
        responsibilities. Both forms use exactly the same parent mixture.
        """
        dt = np.float32 if len(head['prior']) > 256 else np.float64
        parts = [*head.get('shallow', ()), head]
        edges = [self._parent_operator(p) for p in self._head_parents()] if len(parts) > 1 else []
        prior = np.asarray(head['prior'], dt)[cols]
        combined = None
        features = []
        for i, part in enumerate(parts):
            counts = self._count_slice_cols(part['counts'], cols, dt)
            strength = dt(head['kappa']) * np.maximum(np.asarray(part['distinct'], dt), 1)
            posterior = counts + strength * prior
            posterior /= np.asarray(part['mass'], dt) + strength
            floor = np.finfo(dt).tiny
            ratio = np.log(np.maximum(posterior, floor)) - np.log(np.maximum(prior, floor))
            if coefficients is None:
                shares = self._ancestor_weights(weights, i) if i < len(edges) else weights
                features.append(shares.astype(dt, copy=False) @ ratio)
            else:
                increment = dt(coefficients[i]) * ratio
                combined = increment if combined is None else combined + increment
            if i < len(edges):
                prior = self._apply_parents(edges[i], posterior, dt)
                if combined is not None:
                    combined = self._apply_parents(edges[i], combined, dt)
        if coefficients is None:
            return np.stack(features, axis=2)
        if weights is None:
            return combined
        return weights.astype(dt, copy=False) @ combined

    def _apply_level_evidence(self, head, predictive, logits):
        """Only the leaf responsibilities change between draws of a fitted head."""
        rows, v = logits.shape
        width = self._evidence_width(head, rows)
        coefficients = head['evidence']
        if rows == 1:
            dt = np.float32 if v > 256 else np.float64
            size = predictive.shape[1] * v * np.dtype(dt).itemsize
            if size <= min(16 << 20, self._memory_budget_bytes() // 64):
                # New counts create a new head. Publish only a complete table.
                key, table = head.get('_level_table', (None, None))
                if key != tuple(coefficients):
                    table = np.empty((predictive.shape[1], v), dt)
                    for start in range(0, v, width):
                        stop = min(start + width, v)
                        table[:, start:stop] = self._level_evidence(
                            head, None, np.arange(start, stop), coefficients)
                    head['_level_table'] = (tuple(coefficients), table)
                logits += predictive.astype(dt, copy=False) @ table
                return
        for start in range(0, v, width):
            stop = min(start + width, v)
            logits[:, start:stop] += self._level_evidence(head, predictive, np.arange(start, stop), coefficients)

    def _evidence_width(self, head, rows):
        parts = [*head.get('shallow', ()), head]
        largest = max(p['counts'].shape[0] for p in parts)
        budget = min(32 << 20, self._memory_budget_bytes() // 16)
        return max(1, min(4096, budget // (64 * (largest + rows))))

    def _calibrate_evidence(self, head, held, symbols):
        """One joint regularized Fisher step, checked on separate rows.

        Fit a correction to the already calibrated reading. Zero is exactly
        that reading. Each half scores only the step estimated on the other.
        """
        if head.get('identity') is not None:
            return
        depth = 1 + len(head.get('shallow', ()))
        disc = head.get('discriminative')
        horizons = (len(disc.get('horizons') or ()) + len(disc.get('sal_horizons') or ())) if (
            disc and disc.get('k_lags') and all(s is not None for s in symbols)) else 0
        size = depth + horizons
        total = sum(len(y) for _, y, _ in held)
        n = min(1024 if horizons else 512, total)
        if n < 4 * (size + 1):
            return
        v = len(head['prior'])
        # Budget limits workspace, not the number of examples judging the DAG.
        budget = min(96 << 20, self._memory_budget_bytes() // 12)
        block = max(1, budget // (8 * v * (size + 8)))
        pos = np.linspace(0, total - 1, n, dtype=np.int64)
        cond = head.get('conditional')
        metric = discriminative.RoleMetric(disc['E'], head['prior']) if horizons else None

        def batches():
            offset = 0
            for (shares, targets, data), sym in zip(held, symbols):
                first, stop = np.searchsorted(pos, [offset, offset + len(targets)])
                if first < stop:
                    sym = self._materialize_sym_traces(disc, sym, require_traces=bool(horizons))
                for start in range(first, stop, block):
                    sl = slice(start, min(start + block, stop))
                    idx = pos[sl] - offset
                    x = self._rows_at(data, idx)
                    if cond and cond.get('beta', 0.) > 0.:
                        weights, theta = self._conditional_route(x, head)
                    else:
                        weights = self._reading_weights(shares[-1][idx], head.get('routing_power', 1.))
                        theta = None
                    context = self._slice_sym_ctx(sym, idx)
                    base = self._apply_reading(
                        self._mix_reading(weights, head['probability']), theta, cond,
                        head.get('perspectives'), x, head['prior'], disc_head=disc, sym_ctx=context)
                    queries = metric.project(context['traces']) if metric else None
                    features = np.empty((len(idx), v, size), np.float32 if v > 256 else np.float64)
                    width = self._evidence_width(head, len(idx))
                    for a in range(0, v, width):
                        b = min(v, a + width)
                        features[:, a:b, :depth] = self._level_evidence(head, weights, np.arange(a, b))
                        if metric:
                            features[:, a:b, depth:] = metric.features(queries, disc['E'], slice(a, b))
                    features -= np.einsum('ij,ijk->ik', base, features)[:, None, :]
                    yield sl, base, features, targets[idx].astype(np.int64)
                offset += len(targets)

        observed = np.empty((n, size), np.float64)
        info = np.zeros((2, size, size))
        for sl, base, features, y in batches():
            observed[sl] = features[np.arange(len(y)), y]
            for i, (p, row) in enumerate(zip(base, features), sl.start):
                info[i % 2] += row.T @ (p[:, None] * row)
        del features, base

        def step(fisher, score, group):
            alpha = np.zeros(size)
            alpha[group] = np.linalg.solve(fisher[group, group] + np.eye(len(score[group])), score[group])
            return alpha / max(1., np.abs(alpha).max())

        # Compare complementary groups on the same held rows and base reading.
        # Joint estimation includes cross-covariance, so a redundant direction
        # cannot simply count the same evidence a second time.
        groups = [slice(0, depth)]
        if horizons:
            groups.extend([slice(depth, size), slice(0, size)])
        alpha = np.array([[step(info[i], observed[i::2].sum(axis=0), g) for i in (0, 1)] for g in groups])
        gains = np.empty((len(groups), n))
        for sl, base, features, _ in batches():
            other = 1 - np.arange(sl.start, sl.stop) % 2
            for j, fitted in enumerate(alpha):
                coeff = fitted[other]
                delta = np.einsum('ijk,ik->ij', features, coeff)
                top = delta.max(axis=1)
                gains[j, sl] = np.einsum('ij,ij->i', observed[sl], coeff) - top - np.log(
                    (base * np.exp(delta - top[:, None])).sum(axis=1))
        best, selected = 0., None
        for group, gain in zip(groups, gains):
            score = 2. * gain.sum() - (group.stop - group.start) * np.log(n)
            if score > best and all(self._paired_accepts(gain[i::2]) for i in (0, 1)):
                best, selected = score, group
        if selected is not None:
            result = step(info.sum(axis=0), observed.sum(axis=0), selected)
            if selected.start == 0:
                head['evidence'] = result[:depth].tolist()
            if selected.stop > depth:
                disc['role_weights'] = result[depth:].tolist()
                disc['_role_metric'] = metric

    def _fit_outcome_head(self, label, categories, counts, identity_parts, vectors, basis, validation, chosen=None,
                          cond=None, persp_states=None, disc_model=None):
        """The one head that reads a categorical outcome from its counts, conditional operator, perspectives, and discriminative EF.

        ``counts``: one matrix of counts per level of the graph, the general first and the working
        level last; ``identity_parts``: the counts of the nested levels of the categorical columns;
        ``vectors`` and ``basis``: the sum of the target vectors per concept and the target basis, when
        the semantic profile takes part in the reading; ``validation``: the rows that took no part in
        the counts. ``chosen`` keeps the settings already chosen, to rebuild the reading with them.
        ``cond``: additive within-concept cross-moments ``(C, Ux, Uy, Mxx, Mxy)`` when accumulated.
        """
        categories = list(categories)
        c_dtype = np.float32 if len(categories) > 256 else np.float64
        counts = [part if self._is_sparse_counts(part) else np.asarray(part, c_dtype) for part in counts]
        frequency = self._count_col_sums(counts[0]) + 1.0
        prior = frequency / frequency.sum()
        shallow = len(counts) > 1
        m_last, d_last = self._count_mass_distinct(counts[-1])
        head = dict(categories=categories, kappa=1., prior=prior, counts=counts[-1],
                    mass=m_last[:, None], distinct=d_last[:, None])
        if vectors is not None:
            head.update(target_sum=vectors[-1], embeddings=basis, semantic_weight=1.)
        if shallow:
            sh = []
            for part in counts[:-1]:
                mp, dp = self._count_mass_distinct(part)
                sh.append(dict(counts=part, mass=mp[:, None], distinct=dp[:, None]))
            head['shallow'] = sh
        columns = self._identity_columns(label) if identity_parts and any(len(part) for part in identity_parts) else []
        held, held_syms, cells = [], [], []
        for item in validation or ():
            if len(item) == 3:
                rows, values, sym_item = item
            else:
                rows, values = item
                sym_item = None
            targets = np.asarray(values)
            if targets.ndim != 1 or len(targets) != len(rows) or not np.issubdtype(targets.dtype, np.integer):
                raise ValueError("Serve una categoria codificata per ogni riga.")
            if len(targets) and (targets.min() < 0 or targets.max() >= len(categories)):
                raise ValueError("Categoria fuori dal dizionario.")
            if not len(rows):
                continue
            row_data = self.encoder.transform(rows)
            shares = (self._memberships_data(row_data) if (shallow or cond is not None)
                      else [self._route(self.statistics, self._seen(row_data)[0], self._weights(0.))[0]])
            held.append((shares, targets, row_data))
            held_syms.append(sym_item)
            if columns:
                cells.append((self._identity_cells(rows, columns), targets))
        grid, weights = KAPPA_GRID, ((0., .25, .5, .75, 1.) if vectors is not None else (1.,))
        follows = shallow and bool(self._graph_levels())          # the reading may lean on the graph above
        user_chosen = chosen is not None
        power = 1.
        cached_reading = {}
        if chosen is None:
            def score(graph):
                head['graph'] = graph
                key = (bool(graph), float(head.get('semantic_weight', 1.)))
                if self._tile_width(head):
                    reading = cached_reading.get(key)
                    if reading is None:
                        reading = self._prepare_reading(head)
                        cached_reading[key] = reading
                    loss = 0.
                    for shares, targets, _ in held:
                        for start in range(0, len(targets), 256):
                            sl = slice(start, start + 256)
                            columns = self._reading_columns(reading, targets[sl])
                            p = np.einsum('ij,ji->i', self._reading_weights(shares[-1][sl], power), columns)
                            loss -= float(np.log(np.maximum(p, 1e-300)).sum())
                    return loss
                return sum(float(-np.log(np.maximum(np.einsum('ij,ji->i', self._reading_weights(shares[-1], power),
                                                               self._head_read(head, targets)), 1e-300)).sum())
                           for shares, targets, _ in held)

            n = sum(len(targets) for _, targets, _ in held)
            chosen = dict(kappa=1., graph=shallow, semantic_weight=weights[0])
            if n:
                head['semantic_weight'] = 0.0
                layers = [(c, *self._count_mass_distinct(c)) for c in counts]
                best_k, power = self._calibrate_graph(
                    layers, prior, [(shares[-1], targets) for shares, targets, _ in held], grid)
                best_w = 0.0
                best_true_loss = None
                if len(weights) > 1:
                    head['kappa'] = best_k
                    w_scores = []
                    for weight in weights:
                        head['semantic_weight'] = weight
                        w_scores.append(score(shallow))
                    w_idx = int(np.argmin(w_scores))
                    best_w = weights[w_idx]
                    if shallow:
                        best_true_loss = w_scores[w_idx]
                chosen = dict(kappa=best_k, graph=shallow, semantic_weight=best_w)
                if follows:                                   # the frequency of the table, instead of the graph
                    head['kappa'], head['semantic_weight'] = chosen['kappa'], chosen['semantic_weight']
                    s_true = best_true_loss if best_true_loss is not None else score(True)
                    chosen['graph'] = bool(s_true <= score(False))
        head['kappa'] = float(chosen.get('kappa') or 1.)
        head['semantic_weight'] = float(chosen.get('semantic_weight', 1.))
        if shallow:
            head['graph'] = bool(chosen.get('graph', True))
        win_key = (bool(head.get('graph', True)), float(head['semantic_weight']))
        head['probability'] = cached_reading.get(win_key) or self._prepare_reading(head)
        head['routing_power'] = power = chosen.get('routing_power', power)
        is_large = len(categories) > 256
        tol_p = 1.0 if is_large else 1.2
        cal_theta = None
        cal_predictive = None
        cal_y_all = None
        cal_x_all = None
        if cond is not None and float(cond['C'].sum()) > 1e-6:
            mu_work = (self._working_mu_x(cond.get('label'), basis_proj=cond.get('B'))
                       if int(cond['level']) < len(self.levels) - 1 else None)
            if user_chosen:
                c_beta = float(chosen.get('cond_beta', 0.) or 0.)
                c_lam = chosen.get('cond_lam')
                if c_beta > 0. and c_lam is not None:
                    solved = self._solve_conditional(cond, float(c_lam), mu_work=mu_work)
                    if solved is not None:
                        solved['beta'] = c_beta
                        solved['powers'] = chosen.get('powers')
                        solved['transport'] = chosen.get('transport', False)
                        head['conditional'] = solved
            elif held and cond['level'] < len(held[0][0]) and held[0][0][cond['level']].shape[1] == cond['k']:
                t_work = np.concatenate([shares[-1] for shares, _, _ in held], axis=0)
                t_cond = np.concatenate([shares[cond['level']] for shares, _, _ in held], axis=0)
                y_all = np.concatenate([targets for _, targets, _ in held], axis=0)
                x_all = tuple(np.concatenate([rd[idx] for _, _, rd in held], axis=0) for idx in range(3))
                lam_grid, beta_grid, tol = self._conditional_grid(cond, is_large)
                tol_p = tol
                predictive = self._reading_weights(t_work, power)
                cal_predictive, cal_y_all, cal_x_all = predictive, y_all, x_all
                # For large vocabularies (V > 256), compute log_base ONCE on <= 512 evenly spaced
                # calibration rows and reuse it across conditional, refinement, perspectives and disc.
                cal_sub = None
                cal_log_base = None
                if is_large and len(y_all) > 512:
                    cal_sub = np.linspace(0, len(y_all) - 1, 512, dtype=np.int64)
                    t_work_c = t_work[cal_sub]
                    t_cond_c = t_cond[cal_sub]
                    y_c = y_all[cal_sub]
                    x_c = self._rows_at(x_all, cal_sub)
                    pred_c = predictive[cal_sub]
                else:
                    t_work_c, t_cond_c, y_c, x_c, pred_c = t_work, t_cond, y_all, x_all, predictive
                if is_large and isinstance(head.get('probability'), _TiledReading):
                    w32 = np.array(pred_c, dtype=np.float32, copy=True)
                    w32[w32 < np.finfo(np.float32).tiny] = 0.
                    cal_log_base = self._mix_reading(w32, head['probability'])
                    r_idx = np.arange(len(y_c))
                    rare = cal_log_base[r_idx, y_c] < np.finfo(np.float32).tiny
                    self._log_base_inplace(cal_log_base)
                    if rare.any():
                        ex_p = np.einsum('ij,ji->i', pred_c[rare],
                                         self._reading_columns(head['probability'], y_c[rare]))
                        cal_log_base[r_idx[rare], y_c[rare]] = np.log(np.maximum(ex_p, 1e-300))
                # The identity path at the working level must also use the
                # calibrated posterior. A zero-edge path is still a path.
                ancestor = self._ancestor_weights(pred_c, cond['level'])
                if ancestor is not None:
                    t_cond_c, t_work_c = ancestor, pred_c
                # Keep the low-dimensional predictions, never all rows x V
                # logits or a stack of fitted operators. Re-solve only the winner.
                directions = {}
                for lam in lam_grid:
                    solved = self._solve_conditional(cond, lam, mu_work=mu_work)
                    if solved is not None:
                        directions[lam] = self._conditional_theta(solved, x_c, t_cond_c, t_work=t_work_c)
                    del solved
                if directions:
                    winner = self._calibrate_conditional(pred_c, head['probability'], directions,
                                                         y_c, cond['basis'], beta_grid, tol,
                                                         log_base=cal_log_base)
                    if winner is not None:
                        lam, beta = winner
                        solved = self._solve_conditional(cond, lam, mu_work=mu_work)
                        solved.update(beta=beta, transport=ancestor is not None)
                        self._refine_reading(pred_c, head, directions[lam], y_c, solved, x_c, tol,
                                             log_base=cal_log_base)
                        head['conditional'] = solved
                        cal_theta = directions[lam]
                        if solved.get('innovation') is not None:
                            cal_theta = (cal_theta, innovation.coordinates(x_c[0], solved['innovation']))
                cal_predictive, cal_y_all, cal_x_all = pred_c, y_c, x_c
        else:
            cal_sub = None
            cal_log_base = None
        if not user_chosen and held and persp_states and getattr(self, 'perspectives', None):
            if cal_predictive is None:
                t_work = np.concatenate([shares[-1] for shares, _, _ in held], axis=0)
                cal_predictive = self._reading_weights(t_work, power)
                cal_y_all = np.concatenate([targets for _, targets, _ in held], axis=0)
                cal_x_all = tuple(np.concatenate([rd[idx] for _, _, rd in held], axis=0) for idx in range(3))
            p_head, _ = self._calibrate_perspectives(
                cal_predictive, head, cal_theta, cal_y_all, head.get('conditional'),
                cal_x_all, tol_p, log_base=cal_log_base, persp_states=persp_states, max_rows=512,
            )
            if p_head is not None:
                head['perspectives'] = p_head
        if not user_chosen and held and disc_model is not None:
            if cal_predictive is None:
                t_work = np.concatenate([shares[-1] for shares, _, _ in held], axis=0)
                cal_predictive = self._reading_weights(t_work, power)
                cal_y_all = np.concatenate([targets for _, targets, _ in held], axis=0)
                cal_x_all = tuple(np.concatenate([rd[idx] for _, _, rd in held], axis=0) for idx in range(3))
            cal_sym = None
            if held_syms and all(s is not None for s in held_syms):
                if len(held_syms) == 1:
                    cal_sym = held_syms[0]
                else:
                    cal_sym = dict(
                        lags=(np.vstack([s['lags'] for s in held_syms])
                              if held_syms[0].get('lags') is not None else None),
                        doc_starts=(np.concatenate([s['doc_starts'] for s in held_syms])
                                    if held_syms[0].get('doc_starts') is not None else None),
                        salience=held_syms[0].get('salience'),
                    )
                if cal_sub is not None:
                    cal_sym = self._slice_sym_ctx(cal_sym, cal_sub)
            d_head, _ = self._calibrate_discriminative(
                cal_predictive, head, cal_theta, cal_y_all, head.get('conditional'),
                head.get('perspectives'), cal_x_all, tol_p, disc_model,
                sym_ctx=cal_sym, log_base=cal_log_base,
                max_rows=(512 if is_large else len(cal_y_all)), max_steps=6,
            )
            if d_head is not None:
                head['discriminative'] = d_head
        if columns:
            against = [np.einsum('ij,ji->i', self._reading_weights(shares[-1], power), self._head_read(head, targets))
                       for shares, targets, _ in held]
            pick = None if chosen.get('identity_kappa') is None else (chosen['identity_kappa'], chosen['identity_weight'])
            head['identity'] = self._identity_head([list(part) for part in identity_parts], columns,
                                                   len(categories), prior, cells, against=against, chosen=pick)
        if user_chosen:
            if chosen.get('evidence') is not None:
                head['evidence'] = chosen['evidence']
        elif held:
            dh_cur = head.get('discriminative')
            if not (dh_cur is not None and int(dh_cur.get('state_layers', 0) or 0) > 0 and float(dh_cur.get('s_disc', 0.0)) > 0.0):
                self._calibrate_evidence(head, held, held_syms)
        return head

    def fit_observed_target(self, label, categories, chunks, validation, hierarchical=False, embeddings=None,
                            progress=None, every_rows=0, total=None, precomputed=None):
        """Fit a new categorical column after fitting the geometry on its observed predictors.

        Batches give predictor rows and integer indices into categories. The same memberships read
        and update the target. Validation chooses its smoothing without changing the geometry.
        With ``hierarchical`` the target is read along the graph (§5.2): every level keeps its own
        counts and smooths toward the reading of its parents, so a deep concept inherits what the
        general concepts remember instead of the frequency of the whole table. With ``embeddings``
        — the ``L^2(pi)``-orthonormal target basis of the encoder (categories x L) — the working
        head also accumulates the sum of the target vectors of its rows: its reading then leans on
        the projected follower profile ``1 + <mean vector, E_y[v]>`` as the base measure of the
        categorical reading, which speaks of every category and not only of those counted.
        """
        if label in self.encoder.numeric or label in self.encoder.categorical:
            raise ValueError("La colonna da aggiungere deve essere esterna ai predittori addestrati.")
        categories = list(categories)
        if not categories or len(set(categories)) != len(categories):
            raise ValueError("Serve un dizionario di categorie distinte.")
        stats = self._graph_levels() if hierarchical and len(getattr(self, 'levels', None) or ()) > 1 else []
        widths = [len(level['C']) for level in stats]
        counts = [np.zeros((width, len(categories))) for width in widths] if widths \
            else [np.zeros((self.concepts, len(categories)))]
        basis = None if embeddings is None else np.asarray(embeddings, np.float64)
        if basis is not None and basis.shape != (len(categories), basis.shape[1]):
            raise ValueError("La base semantica deve avere una riga per categoria.")
        vectors = [np.zeros((len(part), basis.shape[1])) for part in counts] if basis is not None else None
        counted = None
        if precomputed is not None:                            # counted during the read: no second pass
            counted = precomputed
            counts = [np.asarray(part, np.float64) for part in precomputed['counts']]
            vectors = None
            basis = None

        def encode(rows, targets):
            targets = np.asarray(targets)
            if targets.ndim != 1 or len(targets) != len(rows) or not np.issubdtype(targets.dtype, np.integer):
                raise ValueError("Serve una categoria codificata per ogni riga.")
            if np.any((targets < 0) | (targets >= len(categories))):
                raise ValueError("Categoria fuori dal dizionario.")
            shares = self._level_memberships(rows) if widths else [self.assignments(rows)]
            return shares, targets

        identity_columns = self._identity_columns(label) if hierarchical else []
        identity_parts = [[] for _ in identity_columns]
        held = [encode(rows, targets) for rows, targets in validation] if progress is not None else []
        done, reported = 0, 0
        for rows, targets in (chunks if counted is None else ()):
            if not len(rows):
                continue
            shares, targets = encode(rows, targets)
            if identity_columns:
                cells = self._identity_cells(rows, identity_columns)
                for part, cell in zip(identity_parts, cells):
                    keys = cell * len(categories) + targets
                    keys = keys[cell >= 0]
                    if len(keys):
                        uniq, seen = np.unique(keys, return_counts=True)
                        part.append((uniq, seen.astype(np.float64)))
                        if len(part) >= 64:                   # consolidate: memory stays bounded while reading
                            part[:] = [self._merged_counts(part)]
            order = np.argsort(targets, kind='stable')
            values, starts = np.unique(targets[order], return_index=True)
            for part, t in zip(counts, shares):
                part[:, values] += np.add.reduceat(t[order], starts, axis=0).T
            if vectors is not None:
                for part, t in zip(vectors, shares):
                    part += t.T @ basis[targets]
            done += len(targets)
            if progress is not None and held and every_rows and done-reported >= int(every_rows):
                reported = done
                reading = dict(categories=categories, kappa=1., prior=(counts[0].sum(0)+1)/max(float(counts[0].sum()+len(categories)), 1.),
                               counts=counts[-1], mass=counts[-1].sum(1, keepdims=True),
                               distinct=(counts[-1] > 1e-9).sum(1, keepdims=True))
                if vectors is not None:
                    reading.update(target_sum=vectors[-1], embeddings=basis, semantic_weight=1.)
                if widths and len(widths) > 1:
                    reading['shallow'] = [dict(counts=part, mass=part.sum(1, keepdims=True),
                                               distinct=(part > 1e-9).sum(1, keepdims=True)) for part in counts[:-1]]
                    reading['graph'] = True
                probability = self._head_read(reading)
                losses = []
                for shares_held, targets_held in held:
                    q = self._head_read(reading, targets_held)
                    p = np.einsum('ij,ji->i', shares_held[-1], q)
                    losses.append(-np.log(np.maximum(p, 1e-300)))
                nll = float(np.concatenate(losses).mean())
                reading['probability'] = probability
                progress(dict(phase='head', rows=done, total=total, live_nll=nll, concepts=int(counts[-1].shape[0]),
                              reading=reading))
        if counts[-1].sum() == 0:
            raise ValueError("Servono righe di training per il target.")
        if not any(len(rows) for rows, _ in validation):
            raise ValueError("Servono righe di validazione per il giudizio.")
        if counted is not None and counted.get('identity'):
            identity_parts = [list(part) for part in counted['identity']]
        head = self._fit_outcome_head(label, categories, counts,
                                      identity_parts if identity_columns else None, vectors, basis, validation)
        self.observed_targets = getattr(self, 'observed_targets', None) or {}
        self.observed_targets[label] = head
        getattr(self, 'category_regions', {}).pop(label, None)
        return self

    def select_target_kappa(self, label, chunks, grid=KAPPA_GRID, tolerance=1.):
        """Re-choose the smoothing of an observed target on held-out rows as the counts grow.

        The counts of a stream grow by orders of magnitude: a smoothing chosen on the first block
        is too heavy once the counts are many and too light when they are few. Every candidate
        (a kappa, and with a graph the two priors: the mixture of the parents or the frequency of
        the table) reads the held-out rows, which never took part in the counts; the reading in
        use is kept unless another one reads the rows better by more than its paired standard
        error, row by row.
        """
        head = getattr(self, 'observed_targets', {}).get(label)
        if head is None or 'counts' not in head:
            return self
        shares, targets = [], []
        for frame, values in chunks:
            values = np.asarray(values, np.int64)
            if not len(frame) or len(values) != len(frame):
                continue
            memberships = self._level_memberships(frame) if head.get('shallow') else [self.assignments(frame)]
            shares.append(self._reading_weights(memberships[-1], head.get('routing_power', 1.)))
            targets.append(values)
        if not targets:
            return self
        t, y = np.concatenate(shares), np.concatenate(targets)
        current = (float(head['kappa']), bool(head.get('graph', True)))
        candidates = {(float(value), current[1]) for value in grid}
        if head.get('shallow'):
            candidates |= {(float(value), not current[1]) for value in grid}
        candidates.add(current)
        scores = {}
        for kappa, graph in candidates:
            head['kappa'], head['graph'] = kappa, graph
            p = np.einsum('ij,ji->i', t, self._head_read(head, y, graph=graph))
            scores[(kappa, graph)] = np.log(np.maximum(p, 1e-300))
        head['kappa'], head['graph'] = current
        if head.get('target_sum') is not None and head.get('embeddings') is not None:
            # how much the projected follower profile of the concept enters its base measure
            weight = float(head.get('semantic_weight', 1.))
            readings = {}
            for value in (0., .25, .5, .75, 1.):
                head['semantic_weight'] = value
                q = self._head_read(head, y, graph=current[1])
                readings[value] = np.log(np.maximum(np.einsum('ij,ji->i', t, q), 1e-300))
            winner = max(readings, key=lambda value: float(readings[value].mean()))
            if winner != weight and self._paired_accepts(readings[winner] - readings[weight], tolerance):
                head['semantic_weight'] = winner
            else:
                head['semantic_weight'] = weight
        best = max(candidates, key=lambda candidate: float(scores[candidate].mean()))
        if best != current and self._paired_accepts(scores[best] - scores[current], tolerance):
            head['kappa'], head['graph'] = best
        head['probability'] = self._prepare_reading(head)
        return self

    def refine_category(self, label):
        """Extend a categorical target with CP regions observed in additional table columns.

        A missing region inherits the ordinary prediction. The label never participates in routing.
        The caller proposes cuts and judges their categorical sums on separate rows.
        """
        from acan.core.conditional import ConditionalReading

        fitted_head = label in getattr(self, 'observed_targets', {})
        if not fitted_head and (label not in self.labels or label not in self.encoder.categorical):
            raise ValueError("Il raffinamento richiede un target categorico addestrato.")
        if not hasattr(self, 'category_regions'):
            self.category_regions = {}
        self.category_regions.pop(label, None)
        base, categories = self.predict_proba(pd.DataFrame(index=[0]), label)
        reading = ConditionalReading(len(categories))
        reading.prior = base[0] / base[0].sum()
        self.category_regions[label] = reading
        return reading

    def fit_category_pair(self, label, parent, child, build, judgment):
        """Judge a categorical child inside each parent on separate labeled tabular rows."""
        from copy import copy
        from .category_pairs import PairColumns

        for name in (parent, child):
            if name not in self.encoder.categorical or name in self.labels or name == label:
                raise ValueError("Servono due predittori categorici già appresi.")
        if parent == child:
            raise ValueError("I due predittori devono essere distinti.")
        feature = PairColumns(parent, child, self.encoder)
        base = copy(self)
        base.category_regions = dict(getattr(self, 'category_regions', {}))
        if label in base.category_regions:
            reading = copy(base.category_regions[label])
            reading.levels = [(f, table, k) for f, table, k in reading.levels
                              if not isinstance(f, PairColumns) or f.names != feature.names]
            base.category_regions[label] = reading
        else:
            reading = base.refine_category(label)
        _, categories = base.predict_proba(build.iloc[:1], label)
        dictionary = {value:i for i,value in enumerate(categories)}
        def parts(frame):
            values = frame[label] if label in getattr(self, 'observed_targets', {}) else frame[label].astype('string')
            ids = values.map(dictionary)
            eligible = ids.notna()
            return (*feature.parts(frame.loc[eligible]), ids[eligible].to_numpy(dtype=int)), eligible
        train, _ = parts(build)
        valid, keep = parts(judgment)
        if not len(train[-1]) or not len(valid[-1]):
            raise ValueError("Servono esempi di training e giudizio con target noto.")
        table, report = reading.subconcepts(train, valid, train)
        prob, _ = base.predict_proba(judgment.loc[keep], label)
        keys = feature.keys(judgment.loc[keep])
        _, choice = reading.propose(table, keys, valid[-1], prob[np.arange(len(keys)), valid[-1]])
        if choice:
            reading.levels.append((feature, table, choice[1]))
        self.category_regions = {**getattr(self, 'category_regions', {}), label: reading}
        return {**report, 'applied': choice is not None}

    def _conditional_route(self, data, head):
        """Share the exact same responsibilities between prediction and held-out scoring."""
        cond = head['conditional']
        if cond.get('transport'):
            # One recognition of the context. The same posterior drives
            # the counts, the local centring and the ancestor operators.
            t = self._route(self.statistics, self._seen(data)[0], self._weights(0.))[0]
            predictive = self._reading_weights(t, head.get('routing_power', 1.))
            t_cond = self._ancestor_weights(predictive, cond['level'], cond.setdefault('_edges', {}))
            t_work = predictive
        else:
            # Local operators and earlier checkpoints retain their own responsibilities.
            memberships = self._memberships_data(data)
            t_work = memberships[-1]
            predictive = self._reading_weights(t_work, head.get('routing_power', 1.))
            t_cond = memberships[cond['level']] if cond['level'] < len(memberships) else None
        theta = self._conditional_theta(cond, data, t_cond, t_work=t_work) if t_cond is not None else None
        if theta is not None and cond.get('innovation') is not None:
            theta = (theta, innovation.coordinates(data[0], cond['innovation']))
        return predictive, theta

    def observed_logp(self, frame, label, indices, sym_ctx=None):
        """Log probability of observed category indices on numeric rows, with bounded temporaries.

        A validation block can reuse each vocabulary tile over many contexts.
        Accumulate a single partition per context, including all categories.
        """
        head = getattr(self, 'observed_targets', {}).get(label)
        probability = head.get('probability') if head else None
        has_persp = bool(head and head.get('perspectives') and getattr(self, 'perspectives', None))
        has_disc = bool(head and head.get('discriminative') and float(head['discriminative'].get('s_disc', 0.)) > 0.)
        if ((not isinstance(probability, _TiledReading) and not ((has_persp or has_disc) and probability is not None))
                or hasattr(frame, 'drop') or head.get('identity') is not None
                or getattr(self, 'category_regions', {}).get(label) is not None):
            out = []
            for start in range(0, len(indices), 256):
                sl = slice(start, start + 256)
                p = self.predict_proba(frame[sl], label, sym_ctx=self._slice_sym_ctx(sym_ctx, sl))[0]
                out.append(np.log(np.maximum(p[np.arange(len(p)), indices[sl]], 1e-300)))
            return np.concatenate(out) if out else np.empty(0)
        y = np.asarray(indices, dtype=np.int64)
        if len(frame) != len(y) or (y < 0).any() or (y >= probability.shape[1]).any():
            raise ValueError('Indici di categoria incompatibili con la tabella.')
        return self._reading_logp(head, probability, y, lambda sl: self.encoder.transform(frame[sl]), sym_ctx=sym_ctx)

    def _reading_logp(self, head, probability, y, rows_at, sym_ctx=None):
        """Score the same conditional distribution for graph selection and prediction."""
        cond = head.get('conditional')
        persp_head = head.get('perspectives')
        p_specs_all = getattr(self, 'perspectives', None) or []
        has_persp = bool(persp_head and persp_head.get('items') and p_specs_all)
        p_items = persp_head['items'] if has_persp else ()
        p_specs = [p_specs_all[int(it['index'])] for it in p_items] if has_persp else ()
        disc_head = head.get('discriminative')
        want_disc = bool(disc_head is not None and float(disc_head.get('s_disc', 0.)) > 0.
                         and (int(disc_head.get('k_lags', 0)) == 0
                              or (sym_ctx is not None and sym_ctx.get('lags') is not None)))
        sym_ready = self._materialize_sym_traces(disc_head, sym_ctx) if want_disc else sym_ctx
        need_prior = has_persp or want_disc or bool(cond and cond.get('powers') is not None)
        prior64 = np.asarray(head['prior'], dtype=np.float64).ravel() if need_prior else None
        log_prior = np.log(np.maximum(prior64, 1e-300)) if (has_persp or want_disc) else None
        n, k = len(y), probability.shape[0]
        v_all = int(probability.shape[1])
        tiled = isinstance(probability, _TiledReading)
        width = probability.width if tiled else (min(v_all, 4096) if ((has_persp or want_disc) and v_all > 4096) else v_all)
        evidence = head.get('evidence')
        if evidence is not None:
            width = min(width, self._evidence_width(head, min(n, 2048)))
        budget = min(64 << 20, self._memory_budget_bytes() // 16)
        batch = max(1, min(2048, budget // (8 * k), budget // (16 * width)))
        out = np.empty(n)
        for start in range(0, n, batch):
            stop = min(start + batch, n)
            target = y[start:stop]
            weights = np.empty((stop - start, k))
            directions = []
            persp_idx_parts = [[] for _ in p_items]
            persp_wt_parts = [[] for _ in p_items]
            disc_theta_parts = []
            for i in range(start, stop, 256):
                sl_i = slice(i, min(i + 256, stop))
                data = rows_at(sl_i)
                if cond and cond.get('beta', 0.) > 0.:
                    w, theta = self._conditional_route(data, head)
                    if theta is not None:
                        directions.append(theta)
                else:
                    t = self._route(self.statistics, self._seen(data)[0], self._weights(0.))[0]
                    w = self._reading_weights(t, head.get('routing_power', 1.))
                weights[i - start:i - start + len(w)] = w
                if has_persp:
                    xb = data[0]
                    for pi, (spec, item) in enumerate(zip(p_specs, p_items)):
                        ri, rw = perspectives.route_topk(spec, xb, temp=item['temp'])
                        persp_idx_parts[pi].append(ri)
                        persp_wt_parts[pi].append(rw)
                if want_disc:
                    td = self._disc_theta(disc_head, data, sym_ctx=self._slice_sym_ctx(sym_ready, sl_i))
                    if td is not None:
                        disc_theta_parts.append(td)
            persp_readers = (
                [perspectives.prepare_tile_reader(spec, item, (np.vstack(idx_p), np.vstack(wt_p)))
                 for spec, item, idx_p, wt_p in zip(p_specs, p_items, persp_idx_parts, persp_wt_parts)]
                if has_persp else ()
            )
            residual = cond.get('innovation') if cond else None
            if directions and residual is not None:
                directions, complement = zip(*directions)
                coordinates = np.vstack(complement)
            tilt = np.vstack(directions) if directions else None
            theta_disc = np.vstack(disc_theta_parts) if (want_disc and disc_theta_parts) else None
            has_disc = theta_disc is not None
            role = None
            if has_disc and disc_head.get('role_weights') is not None:
                role = discriminative.role_query(disc_head, prior64, self._slice_sym_ctx(sym_ready, slice(start, stop)))
            need_norm = (tilt is not None) or has_persp or has_disc or evidence is not None
            scores = out[start:stop]
            norm = np.full(len(scores), -np.inf)
            mixture = weights
            if head.get('lazy'):
                from scipy import sparse
                weights = mixture = self._live_weights(weights)
                if np.count_nonzero(weights) < weights.size // 4:
                    mixture = sparse.csr_matrix(weights)
            tile_iter = (
                probability.tiles() if tiled and evidence is None else
                (np.arange(c0, min(c0 + width, v_all), dtype=np.int64) for c0 in range(0, v_all, width))
            )
            for cols in tile_iter:
                tile = self._reading_columns(probability, cols) if (tiled or len(cols) < v_all) else probability
                rows = np.flatnonzero((target >= cols[0]) & (target <= cols[-1]))
                if not need_norm:
                    chosen = tile[:, target[rows] - cols[0]]
                    scores[rows] = np.log(np.maximum(np.einsum('ij,ji->i', weights[rows], chosen), 1e-300))
                    continue
                dt_l = np.float32 if v_all > 256 else np.float64
                logits = np.asarray(mixture.astype(dt_l, copy=False) @ tile.astype(dt_l, copy=False), dtype=dt_l)
                self._log_base_inplace(logits)
                if tilt is not None:
                    basis = np.ascontiguousarray(cond['basis'][cols].T, dtype=dt_l)
                    if cond.get('powers') is not None:
                        self._scale_graph(logits, cond, prior64[cols])
                    logits += dt_l(cond['beta']) * (tilt.astype(dt_l, copy=False) @ basis)
                    if residual is not None:
                        logits += dt_l(residual['strength']) * (
                            coordinates.astype(dt_l, copy=False) @ residual['basis'][cols].astype(dt_l, copy=False).T
                        )
                if has_persp:
                    lp_c = log_prior[cols].astype(dt_l)
                    pr_c = prior64[cols]
                    logits -= lp_c
                    logits *= dt_l(persp_head['s_base'])
                    logits += dt_l(persp_head['s_prior']) * lp_c
                    tile_cols = slice(int(cols[0]), int(cols[-1]) + 1) if len(cols) < v_all else None
                    for item, reader in zip(p_items, persp_readers):
                        logits += dt_l(item['alpha']) * perspectives.read_tile_log_ratio(
                            reader, tile_cols, lp_c, pr_c, dtype=dt_l
                        )
                if has_disc:
                    lp_c = log_prior[cols].astype(dt_l)
                    logits -= lp_c
                    logits *= dt_l(disc_head['s_graph'])
                    logits += dt_l(disc_head['s_prior']) * lp_c
                    e_tile = np.ascontiguousarray(disc_head['E'][cols].T, dtype=dt_l)
                    b_tile = disc_head['b'][cols].astype(dt_l, copy=False)
                    d_lg = theta_disc.astype(dt_l, copy=False) @ e_tile
                    d_lg += b_tile[None, :]
                    d_lg -= lp_c[None, :]
                    logits += dt_l(disc_head['s_disc']) * d_lg
                    if role is not None:
                        logits += discriminative.role_score(disc_head, role, cols)
                if evidence is not None:
                    logits += self._level_evidence(head, weights, cols, evidence)
                scores[rows] = logits[rows, target[rows] - cols[0]].astype(np.float64)
                top = logits.max(axis=1)
                logits -= top[:, None]
                np.exp(logits, out=logits)
                norm = np.logaddexp(norm, top.astype(np.float64) + np.log(logits.sum(axis=1, dtype=np.float64)))
            if need_norm:
                scores -= norm
        return np.maximum(out, np.log(1e-300))

    def predict_proba(self, frame, label, sym_ctx=None):
        head = getattr(self, 'observed_targets', {}).get(label)
        if head is None and label not in getattr(self.encoder, 'categorical', ()):
            head = getattr(self, '_live_head', None)
        observed = frame.drop(columns=[*self.labels, label], errors='ignore') if hasattr(frame, 'drop') else frame
        data = self.encoder.transform(observed)
        cond = head.get('conditional') if head is not None else None
        persp_head = head.get('perspectives') if head is not None else None
        disc_head = head.get('discriminative') if head is not None else None
        def _mix_head_prob(t_mat, head_obj):
            if '_fixed_mix' in head_obj:
                try:
                    return head_obj['_fixed_mix'](t_mat).astype(np.float64, copy=False)
                except OSError:
                    head_obj.pop('_fixed_mix')
            if head_obj.get('lazy'):
                w = self._live_weights(t_mat)
                return self._live_mixture(w, head_obj).astype(np.float64, copy=False)
            return self._mix_reading(t_mat, head_obj['probability'])

        if cond is not None and float(cond.get('beta', 0.)) > 0.:
            identity = head.get('identity')
            predictive, theta = self._conditional_route(data, head)
            probability = _mix_head_prob(predictive, head)
            probability = self._apply_reading(probability, theta, cond, persp_head, data, prior=head.get('prior'),
                                              disc_head=disc_head, sym_ctx=sym_ctx)
            categories = head['categories']
        else:
            t = self._route(self.statistics, self._seen(data)[0], self._weights(0.))[0]
            if head is None:
                _, _, log_p = self._parameters(self.statistics)
                probability = t @ np.exp(log_p[:, self.encoder.block(label)])
                categories = self.encoder.categories[label]
                identity = getattr(self, 'identity_targets', {}).get(label)
            else:
                identity = head.get('identity')
                predictive = self._reading_weights(t, head.get('routing_power', 1.))
                probability = _mix_head_prob(predictive, head)
                if persp_head is not None or disc_head is not None:
                    probability = self._apply_reading(probability, None, None, persp_head, data, prior=head.get('prior'),
                                                      disc_head=disc_head, sym_ctx=sym_ctx)
                categories = head['categories']
        if head is not None and head.get('evidence') is not None:
            logits = np.log(np.maximum(probability, 1e-300))
            self._apply_level_evidence(head, predictive, logits)
            probability = _softmax(logits)[0]
        if identity is not None:                                # the same reading along the identity levels, for every table
            cells = self._identity_cells(observed, identity['columns'])
            read = self._identity_read(identity, cells, float(identity['kappa']))
            weight = float(identity.get('weight', 1.))
            probability = weight*read + (1. - weight)*probability
        reading = getattr(self, 'category_regions', {}).get(label)
        if reading is not None:
            probability = reading.apply(observed, probability)
        return probability, categories

    def predict(self, frame, label):
        if label in self.encoder.numeric:
            frame = frame.drop(columns=[c for c in self.labels if c in frame])
            data, centre = self._seen(self.encoder.transform(frame))
            t = self._route(self.statistics, data, self._weights(0.))[0]
            j = self.encoder.numeric.index(label)
            g, _, _ = self._parameters(self.statistics)
            return (centre[:, j]+t@g[:, j])*self.encoder.std[j]+self.encoder.mean[j]
        probability, classes = self.predict_proba(frame, label)
        return np.asarray(classes)[probability.argmax(1)]

    def explained_variance(self, frame):
        """eta^2 per attribute (numeric) or explained Gini impurity (categorical); CP = sqrt(mean)."""
        data = self.encoder.transform(frame)
        s = self._statistics(self._route(self.statistics, self._seen(data)[0], self.train_weights)[0], data)
        f = s['C']/s['C'].sum()
        cm = np.maximum(s['Cm'], 1e-12)
        g = s['U']/cm
        fm = s['Cm']/np.maximum(s['Cm'].sum(0), 1e-12)
        mu = (fm*g).sum(0)
        total = np.maximum(s['Q'].sum(0)/np.maximum(s['Cm'].sum(0), 1e-12)-mu*mu, 1e-12)
        result = {c: float((fm[:, j]*(g[:, j]-mu[j])**2).sum()/total[j]) for j, c in enumerate(self.encoder.numeric)}
        for c in self.encoder.categorical:
            block = self.encoder.block(c)
            counts = s['N'][:, block]
            size = np.maximum(counts.sum(1, keepdims=True), 1e-12)
            p, root = counts/size, counts.sum(0)/max(counts.sum(), 1e-12)
            impurity = 1-(root*root).sum()
            weight = size[:, 0]/size.sum()
            result[c] = float((weight[:, None]*(p-root)**2).sum()/impurity) if impurity > 1e-12 else 0.
        result['CP'] = float(np.sqrt(np.mean([result[c] for c in self.encoder.numeric+self.encoder.categorical])))
        return result

ConceptMixture = ConceptModel                                   # earlier name
