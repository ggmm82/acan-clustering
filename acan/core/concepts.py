"""The concept graph on tables (profile ``concept-graph-v1``).

One model, defined in acan/concept_algebra.py and acan/MODEL.md, shared with the
attention layer (acan/lm/concept_attention.py):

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

Every step is linear in the number of attributes.
"""
import numpy as np
import pandas as pd

from acan.concept_algebra import KAPPA_GRID, LOG_2PI, categorical_reading, centre_variance, natural_em_dict, pair_mass, reader_cost, reader_radius, unbiased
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

    def fit_chunks(self, chunks):
        """The same statistics from a table read a chunk at a time: sums are enough."""
        count = total = square = None
        for frame in chunks:
            if count is None:
                self.numeric = [c for c in frame if pd.api.types.is_numeric_dtype(frame[c])]
                self.categorical = [c for c in frame if c not in self.numeric]
                count, total, square = (np.zeros(len(self.numeric)) for _ in range(3))
                seen = {c: set() for c in self.categorical}
            values = frame[self.numeric].apply(pd.to_numeric, errors='coerce').to_numpy(float) if self.numeric else np.zeros((len(frame), 0))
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
        x = np.full((n, len(self.numeric)), np.nan)
        for j, c in enumerate(self.numeric):
            if c in frame:
                x[:, j] = (pd.to_numeric(frame[c], errors='coerce').to_numpy(float)-self.mean[j])/self.std[j]
        mask = ~np.isnan(x)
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


class ConceptModel:
    max_levels = 8                                              # capacity limit, not a requested depth
    resolution = 0.
    novelty = .05                                               # share of the worst-read rows proposed as a new concept
    birth_rows = 32                                             # rows a birth needs at least
    split_rows = 48                                             # rows a concept needs in the block to propose a split
    merge_cosine = 0.988                                        # two centres this aligned are proposed for union
    growth_candidates = 2                                       # unions tried per block
    growth_splits = 8                                           # divisions accepted per block
    growth_cuts = 4                                             # cuts on a key name tried per concept
    growth_trials = 24                                          # divisions judged per block
    calibration_rows = 6144                                     # held-out rows that judge a proposed structure
    calibration_pool = 16384                                    # held-out rows a cut on one name is judged on

    def __init__(self, max_concepts=1024, rows_per_concept=4, kappa=1., seed=0,
                 judged_rows=2000, merge_fraction=.05, em_steps=3, restarts=1, restart_rows=5000,
                 covariance=True, covariance_attributes=128, shared_start=128, bins=None, refine_rows=20000, chunk_rows=100000, workers=1,
                 distinct=False, growth_every=0):
        self.shared_start = shared_start
        self.growth_every = max(0, int(growth_every))           # rows between two structure proposals (0: every block)
        self.bins, self.refine_rows = bins, refine_rows          # concepts of a block of the scan; rows the levels are refined on
        self.chunk_rows = chunk_rows                             # rows read at a time from a large table
        self.workers = workers                                   # processes that read the chunks of a large table
        self.report = None                                       # called with what is happening while learning, if set
        self.distinct = distinct                                 # the reading weighs the level above by the values a concept has
        self.covariance, self.covariance_attributes = covariance, covariance_attributes
        self.cross, self.cov = None, np.zeros(0, int)            # cross products of the working level, if adopted
        self.max_concepts, self.rows_per_concept = max_concepts, rows_per_concept
        self.kappa, self.seed, self.judged_rows = kappa, seed, judged_rows
        self.merge_fraction, self.em_steps = merge_fraction, em_steps
        self.restarts, self.restart_rows = restarts, restart_rows
        self.key_groups = []                                     # columns whose values together name a symbol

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
        return _softmax(self._log_density(s, data, weights)+prior)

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
        read = [name in self.labels for name in self.encoder.numeric]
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
    def _pair_costs(self, s, first, second):
        """Reader's loss for each listed pair. A row reads the concepts it belongs to: reads received = mass."""
        own = self._radius(s)
        together = self._radius({key: value[first]+value[second] for key, value in s.items()})
        return reader_cost(s['C'][first], own[first], s['C'][second], own[second], together)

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
    def _weights(self, target_weight):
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
            terms, read = [], [name in self.labels for name in encoder.numeric]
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
        k = int(min(start or self.max_concepts, max(n//self.rows_per_concept, 1)))
        path = []
        # The blocks depend on the order of the rows: a small table is read in a few orders.
        for restart in range(1 if specific is not None else restarts or (self.restarts if n <= self.restart_rows else 1)):
            s = specific if specific is not None else scan(self, data, self._block(k, n), rng.permutation(n))
            s = self._em(s, data, weights, 10)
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
                s = self._generalize(s, data, weights, max(int(len(s['C'])*self.merge_fraction), 1))
                s = self._em(s, data, weights, self.em_steps)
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
            return self.fit_chunks(lambda: (frame[start:start+step] for start in range(0, len(frame), step)),
                                   labels, encoder, progress)
        self.labels = list(labels)
        self.encoder = encoder or Encoder().fit(frame)
        self.rows = len(frame)
        return self._learn(self.encoder.transform(frame), progress)

    def partial_fit(self, frame, labels=(), step=.5, calibration=None, judged=None, targets=None):
        """One online natural-EM step on a new block, keeping the concepts learned so far.

        ``step`` is the rate of the natural-EM update ``S' = (1-step) S + step batch``; ``None``
        keeps the stream's exact additive form ``S' = S + batch`` (the harmonic rate of §5.1 of
        MODEL.md): every row read keeps an equal weight and nothing is forgotten, so centres and
        variances describe all the rows seen since ``fit``. A fixed rate makes the statistics an
        exponential average of the last few blocks, which cannot sharpen with more text.

        With ``calibration``, rows that took no part in any estimate, the structure may also grow:
        a concept for the rows the working level reads worst (birth), a split of a concept whose
        block rows disagree (heterogeneity) and the union of two collinear concepts. Each proposal
        is kept only when the paired out-of-sample log-likelihood of the calibration rows gains
        more than its paired standard error, the rule that selects the levels in ``fit``.
        Statistics stay additive and conservative: a split divides the accumulated sums exactly
        (the two children add back to the parent) and a union adds them, so nothing learned is lost.
        ``judged`` — the label of an observed target and its values for the calibration rows —
        makes the proposals judged on the log-likelihood of those values instead of the
        unsupervised reading of the features; ``targets``, when given, are the values of the
        same target column for the rows of the block, from which each new concept starts its
        counts.
        """
        if getattr(self, 'statistics', None) is None or getattr(self, 'encoder', None) is None:
            return self.fit(frame, labels)
        data = self._seen(self.encoder.transform(frame))[0]
        weights = self._weights(0.)
        prior = np.log(np.maximum(self.statistics['C'], 1e-300)/self.statistics['C'].sum())
        t, reading = _softmax(self._log_density(self.statistics, data, weights)+prior)
        batch = self._statistics(t, data)
        if step is None:                                         # exact additive sums: nothing is forgotten
            statistics = {key: value + batch[key] for key, value in self.statistics.items()}
        else:
            statistics = natural_em_dict(self.statistics, batch, max(0., min(1., float(step))))
        self.rows = int(getattr(self, 'rows', 0)) + len(frame)
        grown = getattr(self, '_growth_rows', None)
        if (calibration is not None and len(calibration)
                and (not self.growth_every or grown is None or self.rows - grown >= self.growth_every)):
            self._growth_rows = self.rows
            statistics = self._grow(statistics, data, t, reading, calibration, weights, judged=judged, block_targets=targets)
        self._set_statistics(statistics)
        return self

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
    def _split_statistics(s, ci, fraction, shift):
        """Divide concept ci into the parent keeping ``fraction`` and a new child, sums conserved.

        The numeric sums (U, Q) move by the centre shift of the new child; every other table
        (attribute mass, counts, variances, priors) is divided by the same fraction, so the two
        children add back to the parent exactly.
        """
        c_p = float(s['C'][ci])
        c_a = c_p * fraction
        c_b = c_p - c_a
        u_p = s['U'][ci].copy()
        q_p = s['Q'][ci].copy()
        u_a = c_a * (u_p / max(c_p, 1e-12) + shift)
        u_b = u_p - u_a
        q_a = np.maximum(q_p * fraction, u_a * u_a / max(c_a, 1e-12))
        q_b = np.maximum(q_p - q_a, u_b * u_b / max(c_b, 1e-12))
        out, child = {}, {}
        for key, value in s.items():
            if key == 'C':
                row_a, row_b = c_a, c_b
            elif key == 'U':
                row_a, row_b = u_a, u_b
            elif key == 'Q':
                row_a, row_b = q_a, q_b
            else:
                row_a = value[ci] * fraction
                row_b = value[ci] - row_a
            whole = np.array(value, dtype=np.float64, copy=True)
            whole[ci] = row_a
            out[key] = whole
            child[key] = np.asarray([row_b], dtype=np.float64)
        return {key: np.concatenate([out[key], child[key]]) for key in out}

    @staticmethod
    def _merge_statistics(s, keep, drop):
        """Union of two concepts: the sums of ``drop`` are added to ``keep`` and the row removed."""
        out = {}
        for key, value in s.items():
            whole = np.array(value, dtype=np.float64, copy=True)
            whole[keep] = whole[keep] + whole[drop]
            out[key] = np.delete(whole, drop, axis=0)
        return out

    def _head_rows(self):
        return [head for head in getattr(self, 'observed_targets', {}).values() if 'counts' in head]

    def _head_parents(self):
        """The parent matrices of the levels above the working one, from the general down."""
        return [np.asarray(level.get('parents'), np.float64)
                for level in (getattr(self, 'levels', None) or ())[1:]]

    def _head_read(self, head, columns=None, graph=None, parents=None):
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
        if columns is None:
            pick = lambda values: values
            prior = np.asarray(head['prior'], np.float64)
        else:
            columns = np.asarray(columns, np.int64)
            pick = lambda values: values[:, columns]
            prior = np.asarray(head['prior'], np.float64)[columns]
        shallow = head.get('shallow') or []
        graph = bool(head.get('graph', True)) if graph is None else bool(graph)
        if shallow and graph:
            parents = self._head_parents() if parents is None else parents
            for i, part in enumerate(shallow):
                reading = categorical_reading(pick(part['counts']), part['mass'], part['distinct'],
                                              prior, kappa, np)
                prior = parents[i].T @ reading
        semantic, embeddings = head.get('target_sum'), head.get('embeddings')
        if semantic is not None and embeddings is not None:
            # The target basis of the encoder (L^2(pi)-orthonormal, centred) reads the followers of a
            # concept as a distribution over all its categories: 1 + <mean target vector, E_y[v]> is
            # the projection of the concept's follower profile on that basis. It is the base measure
            # of the categorical reading, so the counts refine a distribution that already speaks of
            # every category and not only of the ones they saw.
            basis = np.asarray(embeddings, np.float64) if columns is None else np.asarray(embeddings, np.float64)[columns]
            weight = float(head.get('semantic_weight', 1.))
            if weight > 0:
                # exponential family in the target basis: strictly positive and normalised, no
                # category is zeroed; the weight is the temperature chosen on validation
                score = np.clip(weight * (semantic / np.maximum(head['mass'], 1e-12)) @ basis.T, -30., 30.)
                prior = prior * np.exp(score)
                prior = prior / np.maximum(prior.sum(-1, keepdims=True), 1e-300)
        return categorical_reading(pick(head['counts']), head['mass'], head['distinct'], prior, kappa, np)

    @staticmethod
    @staticmethod
    def _head_candidate(head, operation, first=None, second=None, fraction=None, extra=None):
        """A copy of an observed head after a growth operation, without changing the model.

        ``extra`` carries the counts of the target among the block's rows that each new or divided
        concept claims (a histogram over the categories): a division adds the histogram of its own
        rows to its share of the parent's counts, a birth starts from the histogram of the rows it
        was born for. So a candidate is judged with the evidence it really brings, and two
        children of a key cut read their own next symbols instead of the parent's.
        """
        child = dict(head)
        counts = np.array(head['counts'], dtype=np.float64, copy=True)
        semantic = None
        if head.get('target_sum') is not None and head.get('embeddings') is not None:
            semantic = np.array(head['target_sum'], dtype=np.float64, copy=True)
        if operation == 'split':
            born = counts[first] * (1. - fraction)
            counts[first] = counts[first] * fraction
            if extra is not None and extra[0] is not None:
                counts[first] = counts[first] + extra[0]
            if extra is not None and extra[1] is not None:
                born = born + extra[1]
            counts = np.vstack([counts, born[None]])
            if semantic is not None:
                profile = np.asarray(head['embeddings'], np.float64)
                child_sem = semantic[first] * (1. - fraction)
                semantic[first] = semantic[first] * fraction
                if extra is not None and extra[0] is not None:
                    semantic[first] = semantic[first] + np.asarray(extra[0], np.float64) @ profile
                if extra is not None and extra[1] is not None:
                    child_sem = child_sem + np.asarray(extra[1], np.float64) @ profile
                semantic = np.vstack([semantic, child_sem[None]])
        elif operation == 'append':
            new = np.zeros((1, counts.shape[1]))
            if extra is not None:
                new = new + np.asarray(extra, np.float64)[None, :]
            counts = np.vstack([counts, new])
            if semantic is not None:
                fresh = np.zeros((1, semantic.shape[1]))
                if extra is not None:
                    fresh = fresh + np.asarray(extra, np.float64)[None, :] @ np.asarray(head['embeddings'], np.float64)
                semantic = np.vstack([semantic, fresh])
        elif operation == 'merge':
            counts[first] = counts[first] + counts[second]
            counts = np.delete(counts, second, axis=0)
            if semantic is not None:
                semantic[first] = semantic[first] + semantic[second]
                semantic = np.delete(semantic, second, axis=0)
        child['counts'] = counts
        if semantic is not None:
            child['target_sum'] = semantic
        child['mass'] = counts.sum(1, keepdims=True)
        child['distinct'] = (counts > 1e-9).sum(1, keepdims=True)
        return child

    def _head_score(self, statistics, data, weights, head, targets, rows, parents=None):
        """Log-probability of the target of each of ``rows``, from a structure and an observed head."""
        part = tuple(block[rows] for block in data[:3])
        t = self._route(statistics, part, weights)[0]
        reading = self._head_read(head, targets, parents=parents)
        return np.log(np.maximum(np.einsum('ij,ji->i', t, reading), 1e-300))

    def _candidate_parents(self, operation, first=None, second=None, column=None, masses=None):
        """The parents of every level above the working one after an operation, without acting it."""
        parents = self._head_parents()
        if not parents:
            return None
        last = self._parents_after(operation, first, second=second, column=column, masses=masses)
        if last is None:
            return None
        return list(parents[:-1]) + [last]

    def _head_refresh(self, index):
        """Re-read the head rows whose followers changed, keeping the same kappa."""
        index = np.asarray(index, np.int64)
        for head in self._head_rows():
            if head.get('shallow'):
                head['mass'] = head['counts'].sum(1, keepdims=True)
                head['distinct'] = (head['counts'] > 1e-9).sum(1, keepdims=True)
                head['probability'] = self._head_read(head)
                continue
            counts = head['counts'][index]
            head['mass'][index] = counts.sum(1, keepdims=True)
            head['distinct'][index] = (counts > 1e-9).sum(1, keepdims=True)
            head['probability'] = self._head_read(head)

    def _head_append(self, count=1):
        """A new concept starts without followers: its reading is the prior until counts arrive."""
        for head in self._head_rows():
            zeros = np.zeros((count, head['counts'].shape[1]))
            reading = categorical_reading(zeros, np.zeros((count, 1)), np.zeros((count, 1)),
                                          head['prior'], head['kappa'], np)
            head['counts'] = np.vstack([head['counts'], zeros])
            head['mass'] = np.vstack([head['mass'], np.zeros((count, 1))])
            head['distinct'] = np.vstack([head['distinct'], np.zeros((count, 1))])
            if head.get('target_sum') is not None:
                head['target_sum'] = np.vstack([head['target_sum'], np.zeros((count, head['target_sum'].shape[1]))])
            head['probability'] = np.vstack([head['probability'], reading])
            if head.get('shallow'):
                head['probability'][-count:] = self._head_read(head)[-count:]

    def _head_split(self, ci, fraction):
        """The child takes the same share of the accumulated followers the split gave it of the rows."""
        for head in self._head_rows():
            counts = np.array(head['counts'], dtype=np.float64, copy=True)
            child = counts[ci] * (1. - fraction)
            counts[ci] = counts[ci] * fraction
            head['counts'] = np.vstack([counts, child[None]])
            head['mass'] = np.vstack([head['mass'], np.zeros((1, 1))])
            head['distinct'] = np.vstack([head['distinct'], np.zeros((1, 1))])
            if head.get('target_sum') is not None:
                profile = np.array(head['target_sum'], dtype=np.float64, copy=True)
                head['target_sum'] = np.vstack([profile, (profile[ci] * (1. - fraction))[None]])
                head['target_sum'][ci] = profile[ci] * fraction
            head['probability'] = np.vstack([head['probability'], np.zeros((1, head['probability'].shape[1]))])
            self._head_refresh([ci, len(counts)])

    def _head_merge(self, keep, drop):
        for head in self._head_rows():
            head['counts'] = np.array(head['counts'], dtype=np.float64, copy=True)
            head['counts'][keep] += head['counts'][drop]
            head['counts'] = np.delete(head['counts'], drop, axis=0)
            if head.get('target_sum') is not None:
                head['target_sum'] = np.array(head['target_sum'], dtype=np.float64, copy=True)
                head['target_sum'][keep] += head['target_sum'][drop]
                head['target_sum'] = np.delete(head['target_sum'], drop, axis=0)
            head['mass'] = np.delete(head['mass'], drop, axis=0)
            head['distinct'] = np.delete(head['distinct'], drop, axis=0)
            head['probability'] = np.delete(head['probability'], drop, axis=0)
            self._head_refresh([keep - int(drop < keep)])

    def _parents_grow(self, operation, first, second=None, column=None, masses=None):
        """Keep the parent matrix of the working level in step with its concepts.

        It is ``levels[-1]['parents']`` (distribution of the members of a concept over the
        concepts of the level above, columns summing to one): a division copies the column to
        the child, a union mixes the two columns by their masses, a birth puts the distribution
        of its own rows over the concepts above. The graph keeps its edges and the reading along
        the graph its parents.
        """
        parents = self._parents_after(operation, first, second=second, column=column, masses=masses)
        if parents is not None:
            self.levels[-1]['parents'] = parents

    def _parents_after(self, operation, first, second=None, column=None, masses=None):
        """The parent matrix of the working level after an operation, without changing the model."""
        levels = getattr(self, 'levels', None) or []
        if len(levels) < 2 or levels[-1].get('parents') is None:
            return None
        parents = np.array(levels[-1]['parents'], dtype=np.float64, copy=True)
        if operation == 'append':
            if column is None:
                column = np.full(parents.shape[0], 1. / max(parents.shape[0], 1))
            column = np.asarray(column, np.float64).reshape(-1, 1)
            parents = np.concatenate([parents, column], axis=1)
        elif operation == 'split':
            parents = np.insert(parents, parents.shape[1], parents[:, first], axis=1)
        elif operation == 'merge':
            keep, drop = first, second
            masses = self.statistics['C'] if masses is None else masses
            total = float(masses[keep] + masses[drop])
            if total > 1e-12:
                parents[:, keep] = (masses[keep]*parents[:, keep] + masses[drop]*parents[:, drop]) / total
            parents = np.delete(parents, drop, axis=1)
        return parents

    def _group_ids(self, onehot):
        """The name each row carries in every group of key columns: which symbol came last, which pair.

        The key columns of a group are the digits of the symbol, high radix: their bucket values
        together name it exactly, with no loss (three columns of 32 values hold 32768 symbols).
        The composite index is the mixed radix number of those values, so two rows share it when
        and only when they name the same symbol. ``-1`` where a column is missing.
        """
        ids = []
        for group in getattr(self, 'key_groups', None) or ():
            value, present = None, np.ones(onehot.shape[0], bool)
            for name in group:
                if name not in self.encoder.categorical:
                    continue
                block = self.encoder.block(name)
                if block.stop > onehot.shape[1]:
                    continue
                observed = onehot[:, block]
                code = observed.argmax(1) if observed.shape[1] else np.zeros(len(observed), int)
                value = code if value is None else value*max(observed.shape[1], 1)+code
                present = present & (observed.sum(1) > 0)
            if value is not None:
                ids.append(np.where(present, value, -1))
        return ids

    def _value_cuts(self, here, onehot, groups):
        """Rows of a concept divided along the names its key columns carry: one symbol, one pair.

        The keys name the previous symbols exactly (``_group_ids``). A cut separates the rows of one
        frequent name from the others: a region of the table becomes a concept for that lexical
        context, which then keeps its own counts of the next symbol. Only cuts that leave at least
        eight rows on each side are proposed, the most frequent names of every group first, at most
        ``growth_cuts`` per concept. Each proposal carries the group and the name, so the cut can be
        judged on the held-out rows of that very name.
        """
        cuts = []
        if not len(here):
            return cuts
        ranked = []
        for index, value_all in enumerate(groups):
            names = value_all[here]
            names = names[names >= 0]
            tokens, frequency = np.unique(names, return_counts=True)
            ranked.append([(int(value), index) for value in tokens[np.argsort(-frequency)]])
        turn = 0
        while any(turn < len(item) for item in ranked):
            for item in ranked:                                  # one name per group, most frequent first
                if turn >= len(item):
                    continue
                value, index = item[turn]
                inside = groups[index][here] == value
                left, right = here[inside], here[~inside]
                if len(left) < 8 or len(right) < 8:
                    continue
                cuts.append((left, right, index, value))
                if len(cuts) >= self.growth_cuts:
                    return cuts
            turn += 1
        return cuts

    def _grow(self, statistics, data, weight, reading, calibration, weights, judged=None, block_targets=None):
        """Propose births, splits and unions to the working level, judged on calibration rows.

        The calibration rows took no part in any estimate, so a proposal is kept when their paired
        log-likelihood gains more than its paired standard error; a union, which buys parsimony,
        is kept when it loses no more than a tenth of that standard error. Births are proposed on
        the rows the working level reads worst, splits on the concepts whose block rows disagree
        most with their own variance, unions on the most aligned centres. With ``judged`` — the
        label of an observed target and its values for the calibration rows — the proposals are
        judged on the log-likelihood of what the model is for, those target values, splits rank
        the concepts that read their own targets worst, and every candidate carries its own head
        and parents so the comparison is exact. A concept is first cut along the names its key
        columns carry (``_value_cuts``), judged on the held-out rows of that very name: this is how a
        region becomes a lexical context; only when none of those cuts earns its standard error
        does it fall back to the geometric median.
        """
        cal = self._seen(self.encoder.transform(calibration))[0]
        rows = np.arange(len(cal[0]))
        if not len(rows):
            return statistics
        if len(rows) > self.calibration_rows:
            rows = rows[np.unique(np.linspace(0, len(rows) - 1, self.calibration_rows).round().astype(int))]
        head, targets, values_all = None, None, None
        if judged is not None:
            candidate = getattr(self, 'observed_targets', {}).get(judged[0])
            values = np.asarray(judged[1], np.int64)
            if candidate is not None and 'counts' in candidate and len(values) == len(cal[0]):
                head, values_all, targets = candidate, values, values[rows]
        cal_groups = self._group_ids(cal[2]) if head is not None else []
        block_values = None
        if head is not None and block_targets is not None:
            block_values = np.asarray(block_targets, np.int64).reshape(-1)
            if len(block_values) != len(data[0]):
                block_values = None
        def block_counts(part):
            """Counts of the target among those block rows (empty when the block brought none)."""
            if block_values is None:
                return None
            return np.bincount(block_values[part], minlength=head['counts'].shape[1]).astype(np.float64)
        base = None if head is not None else self._score(statistics, cal, weights, rows)
        target_base = None if head is None else self._head_score(statistics, cal, weights, head, targets, rows)
        x, mask, onehot, hard = data[0], data[1], data[2], weight.argmax(1)

        # 1. Birth: the rows read worst ask for a concept of their own.
        novel = np.argsort(reading)[:max(self.birth_rows, int(round(self.novelty*len(x))))]
        if len(novel) >= self.birth_rows and len(statistics['C']) < self.max_concepts:
            born = self._statistics(np.ones((len(novel), 1)), tuple(part[novel] for part in data))
            # The newborn starts with the mass of an average concept, not with the few rows that
            # proposed it: every sum is scaled alike, so centres, variances and scales are its own,
            # while the routing prior lets it compete with the concepts already in place.
            factor = float(statistics['C'].mean()) / max(float(born['C'][0]), 1e-12)
            born = {key: value*factor for key, value in born.items()}
            cand = {key: np.concatenate([value, born[key]]) for key, value in statistics.items()}
            above = self._above_membership(data, weights)
            column = None if above is None else above[novel].mean(0)
            if head is None:
                gain = self._score(cand, cal, weights, rows) - base
            else:
                cand_head = self._head_candidate(head, 'append', extra=block_counts(novel))
                cand_parents = self._candidate_parents('append', column=column)
                score = self._head_score(cand, cal, weights, cand_head, targets, rows, parents=cand_parents)
                gain = score - target_base
            if self._paired_accepts(gain):
                statistics = cand
                if head is None:
                    base = self._score(statistics, cal, weights, rows)
                else:
                    target_base = score
                self._parents_grow('append', None, column=column)
                self._head_append(1)

        groups = self._group_ids(onehot)

        # 1b. Birth by name: when the rows of one symbol name are spread over several concepts, no
        # single concept holds enough of them for a cut, yet the name asks for a concept of its own.
        # The rows the block gives that name are the concept, with the laws of a birth; it is accepted
        # only if the held-out rows that carry that name read better from it by more than their paired
        # standard error, and only when there are enough of them to say so.
        tried, accepted = 0, 0
        named = []
        for index, value_all in enumerate(groups):
            names = value_all[value_all >= 0]
            tokens, frequency = np.unique(names, return_counts=True)
            named.append([(int(value), index) for value in tokens[np.argsort(-frequency)]])
        turn = 0
        grown = False
        while (any(turn < len(item) for item in named) and accepted < self.growth_splits
               and tried < self.growth_trials and len(statistics['C']) < self.max_concepts):
            for item in named:                                    # one name per group, most frequent first
                if (turn >= len(item) or accepted >= self.growth_splits or tried >= self.growth_trials
                        or len(statistics['C']) >= self.max_concepts):
                    continue
                value, index = item[turn]
                rows_of = np.flatnonzero(groups[index] == value)
                if len(rows_of) < self.birth_rows:
                    continue
                focus = None
                if head is not None:
                    focus = np.flatnonzero(cal_groups[index] == value) if index < len(cal_groups) else np.zeros(0, int)
                    if len(focus) < 8:                            # too few held-out rows of that name: no evidence
                        continue
                tried += 1
                born = self._statistics(np.ones((len(rows_of), 1)), self._rows(data, rows_of))
                factor = float(statistics['C'].mean()) / max(float(born['C'][0]), 1e-12)
                born = {key: value_*factor for key, value_ in born.items()}
                cand = {key: np.concatenate([value_, born[key]]) for key, value_ in statistics.items()}
                above = self._above_membership(data, weights)
                column = None if above is None else above[rows_of].mean(0)
                if head is None:
                    gain = self._score(cand, cal, weights, rows) - base
                else:
                    cand_head = self._head_candidate(head, 'append', extra=block_counts(rows_of))
                    cand_parents = self._candidate_parents('append', column=column)
                    before = self._head_score(statistics, cal, weights, head, values_all[focus], focus)
                    score = self._head_score(cand, cal, weights, cand_head, values_all[focus], focus,
                                             parents=cand_parents)
                    gain = score - before
                if not self._paired_accepts(gain):
                    continue
                statistics = cand
                self._parents_grow('append', None, column=column)
                self._head_append(1)
                accepted += 1
                grown = True
                if head is None:
                    base = self._score(statistics, cal, weights, rows)
            turn += 1
        if grown and head is not None:
            target_base = self._head_score(statistics, cal, weights, head, targets, rows)

        def split_attempt(ci, left, right, focus=None):
            nonlocal statistics, base, target_base
            if len(left) < 8 or len(right) < 8:
                return False
            fraction = len(left)/float(len(left)+len(right))
            share = np.maximum(mask[left].sum(0), 1e-12)
            shift = (x[left]*mask[left]).sum(0)/share - statistics['U'][ci]/max(float(statistics['C'][ci]), 1e-12)
            cand = self._split_statistics(statistics, ci, fraction, shift)
            if head is None:
                gain = self._score(cand, cal, weights, rows) - base
            else:
                cand_head = self._head_candidate(head, 'split', ci, fraction=fraction,
                                                  extra=(block_counts(left), block_counts(right)))
                cand_parents = self._candidate_parents('split', ci)
                if focus is None:
                    score = self._head_score(cand, cal, weights, cand_head, targets, rows, parents=cand_parents)
                    gain = score - target_base
                else:                                            # judged where the cut changes the reading
                    before = self._head_score(statistics, cal, weights, head, values_all[focus], focus)
                    score = self._head_score(cand, cal, weights, cand_head, values_all[focus], focus, parents=cand_parents)
                    gain = score - before
            if not self._paired_accepts(gain):
                return False
            statistics = cand
            self._parents_grow('split', ci)
            self._head_split(ci, fraction)
            if head is None:
                base = self._score(statistics, cal, weights, rows)
            elif focus is None:
                target_base = score
            else:
                target_base = self._head_score(statistics, cal, weights, head, targets, rows)
            return True

        # 2. Split: the concepts whose block rows disagree most with their own variance (or, with a
        # judged target, the concepts that read their own targets worst).
        counts = np.bincount(hard, minlength=len(statistics['C']))
        priority = np.full(len(counts), -np.inf)
        if len(statistics['C']) < self.max_concepts:
            if head is None:
                centre, variance = self._parameters(statistics)[:2]
                members, seen = {}, mask.sum(1) > 0
                for row in np.flatnonzero(seen):
                    members.setdefault(int(hard[row]), []).append(row)
                for ci, here in members.items():
                    if len(here) < self.split_rows:
                        continue
                    here = np.asarray(here)
                    priority[ci] = float(np.median(((x[here]-centre[ci])**2/variance[ci]*mask[here]).sum(1)/mask[here].sum(1)))
            else:
                t_cal = self._route(statistics, tuple(block[rows] for block in cal[:3]), weights)[0]
                worth = np.log(np.maximum(self._head_read(head, targets), 1e-300))
                mass = np.maximum(t_cal.sum(0), 1e-12)
                reading = np.einsum('nk,kn->k', t_cal, worth) / mass
                for ci in np.flatnonzero(counts >= self.split_rows):
                    priority[ci] = -float(reading[ci])
        for ci in np.argsort(-priority):
            if accepted >= self.growth_splits or tried >= self.growth_trials or not np.isfinite(priority[ci]):
                break
            if counts[ci] < self.split_rows or len(statistics['C']) >= self.max_concepts:
                continue
            here = np.flatnonzero(hard == ci)
            cut = False
            for left, right, group, value in self._value_cuts(here, onehot, groups):
                if len(statistics['C']) >= self.max_concepts or tried >= self.growth_trials:
                    break
                tried += 1
                focus = None
                if head is not None:
                    focus = np.flatnonzero(cal_groups[group] == value) if group < len(cal_groups) else np.zeros(0, int)
                    if len(focus) < 8:                           # no held-out rows of that name: no evidence
                        continue
                if split_attempt(ci, left, right, focus=focus):
                    accepted += 1
                    cut = True
                    break
            if cut:
                continue
            weight_mask = mask[here]
            centre = np.maximum(weight_mask.sum(0), 1e-12)
            mean = (x[here]*weight_mask).sum(0)/centre
            spread = (((x[here]-mean)**2)*weight_mask).sum(0)/centre
            axis = int(np.argmax(spread))
            median = float(np.median(x[here, axis]))
            left, right = here[x[here, axis] <= median], here[x[here, axis] > median]
            tried += 1
            if split_attempt(ci, left, right):
                accepted += 1

        # 3. Union: two collinear centres are one concept described twice.
        top = np.argsort(-statistics['C'])[:32]
        centres = statistics['U'][top] / np.maximum(statistics['Cm'][top], 1e-12)
        norm = centres / np.maximum(np.linalg.norm(centres, axis=1, keepdims=True), 1e-9)
        cosine = norm @ norm.T
        upper = np.triu_indices(len(top), 1)
        pairs = sorted(((float(cosine[a, b]), int(top[a]), int(top[b])) for a, b in zip(*upper)
                        if cosine[a, b] > self.merge_cosine), reverse=True)
        for _, keep, drop in pairs[:self.growth_candidates]:
            cand = self._merge_statistics(statistics, keep, drop)
            if head is None:
                gain = self._score(cand, cal, weights, rows) - base
            else:
                cand_head = self._head_candidate(head, 'merge', keep, drop)
                cand_parents = self._candidate_parents('merge', keep, drop, masses=statistics['C'])
                score = self._head_score(cand, cal, weights, cand_head, targets, rows, parents=cand_parents)
                gain = score - target_base
            if self._paired_accepts(gain, tolerance=-.1):
                self._parents_grow('merge', keep, drop, masses=statistics['C'])
                statistics = cand
                if head is None:
                    base = self._score(statistics, cal, weights, rows)
                else:
                    target_base = score
                self._head_merge(keep, drop)
                break                                            # indices moved: the next block proposes again
        return statistics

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
                   checkpoint_rows=0):
        """Learn from a table too large to hold: ``read(skip)`` gives its rows as an iterator of frames.

        Four passes, each linear in the rows and with one chunk in memory:
        1. the scale of every attribute and ``refine_rows`` rows drawn at random (smallest keys);
        2. the scan: every row enters a block once, and the blocks are generalized (acan/core/scan.py);
        3. the levels are found on the rows drawn, starting from the concepts of the scan;
        4. every row is added to the concepts of the working level: the sums are over the whole table.
        ``read(skip)`` starts from the first chunk boundary at or after ``skip`` rows, so a pass goes
        on from where it stopped. ``checkpoint(phase, state)`` receives, at the end of every pass and
        during the last one every ``checkpoint_rows`` rows, what is needed to go on from there (the
        encoder, the rows drawn, the blocks of the scan, the sums of the pass that adds the rows);
        ``resume`` is the last such state: the passes it names are not run again.
        """
        def chunks(skip=0):
            try:
                return read(skip)
            except TypeError:
                return read()

        self.category_regions = {}
        self.observed_targets = {}
        self.labels = list(labels)
        rng = np.random.default_rng(self.seed)
        resume = dict(resume or {})
        passed = resume.get('phase')
        total = getattr(self, '_total', None)
        self.rows = int(resume.get('rows') or 0)
        drawn_rows = int(resume.get('drawn_rows') or 0)
        if encoder is not None:
            self.encoder = encoder
        if passed not in ('sample', 'scan', 'learn', 'finish'):
            base = None if getattr(self, 'encoder', None) is not None else Encoder()
            count = bar = square = None
            seen, drawn, keys = {}, None, None
            self.rows = 0
            for frame in chunks(0):                            # the scale and the draw, one read of the table
                self.rows += len(frame)
                if base is not None:
                    if count is None:
                        base.numeric = [c for c in frame if pd.api.types.is_numeric_dtype(frame[c])]
                        base.categorical = [c for c in frame if c not in base.numeric]
                        count, bar, square = (np.zeros(len(base.numeric)) for _ in range(3))
                        seen = {c: set() for c in base.categorical}
                    values = frame[base.numeric].apply(pd.to_numeric, errors='coerce').to_numpy(float) if base.numeric else np.zeros((len(frame), 0))
                    present = ~np.isnan(values)
                    values = np.where(present, values, 0.)
                    count, bar, square = count+present.sum(0), bar+values.sum(0), square+(values*values).sum(0)
                    for c in base.categorical:
                        seen[c].update(frame[c].dropna().astype(str).unique())
                key = rng.random(len(frame))
                joined = frame if drawn is None else (pd.concat((drawn, frame)) if hasattr(drawn, 'iloc') else np.concatenate((drawn, frame)))
                drawn, keys = joined, (key if keys is None else np.concatenate((keys, key)))
                if len(keys) > self.refine_rows:
                    keep = np.sort(np.argpartition(keys, self.refine_rows)[:self.refine_rows])
                    drawn = drawn.iloc[keep] if hasattr(drawn, 'iloc') else drawn[keep]
                    keys = keys[keep]
                self._tell('scale', rows=self.rows, total=total)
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
            sample = self.encoder.transform(drawn)
            drawn_rows = len(drawn)
            self._roots(sample)
            if checkpoint is not None:
                checkpoint('sample', dict(phase='sample', rows=self.rows, drawn_rows=drawn_rows,
                                          sample=sample, encoder=self.encoder))
        else:
            sample = resume.get('sample')
            if sample is None:
                raise ValueError('Stato da riprendere senza le righe sorteggiate.')
            self._roots(sample)
        k = int(min(self.max_concepts, max(self.rows//self.rows_per_concept, 1)))
        bins = self._block(k, self.rows)
        if passed not in ('scan', 'learn', 'finish'):
            blocks = Scan(self, bins)
            for frame in chunks(0):
                blocks.push(self.encoder.transform(frame))
                self._tell('scan', rows=blocks.rows, total=self.rows, concepts=blocks.concepts())
            if checkpoint is not None:
                checkpoint('scan', dict(phase='scan', rows=self.rows, drawn_rows=drawn_rows,
                                        sample=sample, encoder=self.encoder, blocks=blocks.save()))
        elif passed == 'scan':
            blocks = Scan(self, bins).load(resume.get('blocks') or {})
            for frame in chunks(blocks.rows):                    # the rows not yet scanned
                blocks.push(self.encoder.transform(frame))
                self._tell('scan', rows=blocks.rows, total=self.rows, concepts=blocks.concepts())
        else:
            blocks = Scan(self, bins).load(resume.get('blocks') or {})
        if passed not in ('learn', 'finish'):
            self._learn(sample, progress, specific=blocks.result())
            if checkpoint is not None:
                checkpoint('learn', dict(phase='learn', rows=self.rows, drawn_rows=drawn_rows))
        if self.rows > drawn_rows:
            self._finish(chunks, start=int(resume.get('done') or 0) if passed == 'finish' else 0,
                         sums=resume.get('total') if passed == 'finish' else None,
                         checkpoint=checkpoint, checkpoint_rows=checkpoint_rows)
        return self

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

    def _learn(self, base, progress=None, specific=None):
        n = len(base[0])
        self._roots(base)
        features = len(self.encoder.numeric)+len(self.encoder.categorical)-len(self.labels)
        weights = self.train_weights = self._weights(float(max(features, 1)))   # targets weigh as much as all features
        rng = np.random.default_rng(self.seed)
        judged = np.sort(rng.choice(n, min(n, self.judged_rows), replace=False))
        root = base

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
        # Levels between the general concepts and the working level: each is the cut that
        # maximizes the pair criterion against the level above.
        # Seen through the general concepts a level may well have fewer concepts than they are:
        # the behaviours that several general concepts share are counted once.
        levels, current = [], None
        if local_work or first['k'] < working['k']:
            levels, current = [first], first
        while current is not None and len(levels) < self.max_levels-1:
            # Candidates are the steps of the generalization that produced the working level:
            # along one generalization the pair criterion has a single interior maximum.
            finer = current['k'] if current['data'] is data else 1
            between = [step for step in pool if step['restart'] == working['restart']
                       and finer < step['k'] < working['k']]
            if not between:
                break
            # Measured on partitions: every row counts in its concept, and takes its scale from its
            # concept of the current level. A candidate equal to the current level measures zero.
            against = self._context(current['statistics'], current['data'], weights, hard=True)
            for step in between:
                membership = self._hard(self._route(step['statistics'], data, weights)[0])
                step['pair_criterion'] = self.pair_criterion(self._statistics(membership, against))
            following = self._most_general(between)
            # What a level adds is measured in units of what the general concepts add:
            # within the tolerance of ties, there is no further level.
            if following['pair_criterion'] <= TIE*max(first['pair_criterion'], 0)+1e-9:
                break
            # The pair criterion cannot stop by itself: a level is kept only if, as a description
            # of the table, it reads unseen rows better than the level above.
            for step in (current, following):
                if 'structure' not in step:
                    step['structure'] = self._score(step['statistics'], step['data'], weights, judged, structure=True)
            gain = following['structure']-current['structure']
            if gain.mean() <= gain.std()/np.sqrt(len(gain))+1e-9:
                break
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
        if self.above is None:
            return data, np.zeros_like(data[0])
        centre = self._above(self.above, data, self._weights(0.))[1]
        return self._context(self.above, data, self._weights(0.)), centre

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
        root = self.encoder.transform(frame) if root is None else root
        weights = self._weights(0.)
        levels = self._graph_levels()
        if not levels:
            return [self._route(self.statistics, self._seen(root)[0], weights)[0]]
        local = None if getattr(self, 'above', None) is None else self._context(self.above, root, weights)
        return [self._route(stats, root if li == 0 or local is None else local, weights)[0]
                for li, stats in enumerate(levels)]

    def _above_membership(self, data, weights):
        """Responsibilities of the level just above the working one, on the working level's data."""
        levels = list(getattr(self, 'levels', None) or ())
        stats = (levels[-2].get('statistics') or {}) if len(levels) >= 2 else {}
        if not stats or not all(key in stats for key in ('C', 'Cm', 'U', 'Q')):
            return None
        if self.above is not None and len(levels) < 3:      # level 1 lives on the root, not on this data
            return None
        return self._route(stats, data, weights)[0]

    def fit_observed_target(self, label, categories, chunks, validation, hierarchical=False, embeddings=None):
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

        def encode(rows, targets):
            targets = np.asarray(targets)
            if targets.ndim != 1 or len(targets) != len(rows) or not np.issubdtype(targets.dtype, np.integer):
                raise ValueError("Serve una categoria codificata per ogni riga.")
            if np.any((targets < 0) | (targets >= len(categories))):
                raise ValueError("Categoria fuori dal dizionario.")
            shares = self._level_memberships(rows) if widths else [self.assignments(rows)]
            return shares, targets

        for rows, targets in chunks:
            if not len(rows):
                continue
            shares, targets = encode(rows, targets)
            order = np.argsort(targets, kind='stable')
            values, starts = np.unique(targets[order], return_index=True)
            for part, t in zip(counts, shares):
                part[:, values] += np.add.reduceat(t[order], starts, axis=0).T
            if vectors is not None:
                for part, t in zip(vectors, shares):
                    part += t.T @ basis[targets]
        if counts[-1].sum() == 0:
            raise ValueError("Servono righe di training per il target.")
        frequency = counts[0].sum(0) + 1
        prior = frequency / frequency.sum()
        head = dict(categories=categories, kappa=1., prior=prior,
                    counts=counts[-1], mass=counts[-1].sum(1, keepdims=True),
                    distinct=(counts[-1] > 1e-9).sum(1, keepdims=True))
        if vectors is not None:
            head.update(target_sum=vectors[-1], embeddings=basis, semantic_weight=1.)
        if widths and len(widths) > 1:
            head['shallow'] = [dict(counts=part, mass=part.sum(1, keepdims=True),
                                    distinct=(part > 1e-9).sum(1, keepdims=True)) for part in counts[:-1]]
            head['graph'] = True                    # read along the graph, the recalibration may change it
        grid = KAPPA_GRID
        weights = (0., .25, .5, .75, 1.) if vectors is not None else (1.,)
        scores = np.zeros((len(grid), len(weights)))
        n = 0
        for rows, targets in validation:
            shares, targets = encode(rows, targets)
            n += len(targets)
            for w, weight in enumerate(weights):
                head['semantic_weight'] = weight
                for j, kappa in enumerate(grid):
                    head['kappa'] = kappa
                    q = self._head_read(head, targets)
                    p = np.einsum('ij,ji->i', shares[-1], q)
                    scores[j, w] -= np.log(np.maximum(p, 1e-300)).sum()
        if not n:
            raise ValueError("Servono righe di validazione per il giudizio.")
        j, w = np.unravel_index(int(scores.argmin()), scores.shape)
        kappa, weight = grid[j], weights[w]
        head['kappa'] = kappa
        head['semantic_weight'] = weight
        head['probability'] = self._head_read(head)
        if not hasattr(self, 'observed_targets'):
            self.observed_targets = {}
        self.observed_targets[label] = head
        getattr(self, 'category_regions', {}).pop(label, None)
        return self

    def update_observed_target(self, label, rows, targets):
        """Add rows to an observed categorical target already fitted: the counts are additive.

        The rows are read through the working level exactly as in ``fit_observed_target``; the
        smoothing chosen on validation is kept, so the reading stays the same law.
        """
        head = getattr(self, 'observed_targets', {}).get(label)
        if head is None or 'counts' not in head:
            raise ValueError('Serve prima fit_observed_target sul target.')
        targets = np.asarray(targets)
        if not len(targets) or len(rows) != len(targets):
            return self
        if np.any((targets < 0) | (targets >= len(head['categories']))):
            raise ValueError('Categoria fuori dal dizionario.')
        order = np.argsort(targets, kind='stable')
        values, starts = np.unique(targets[order], return_index=True)
        if head.get('shallow'):
            shares = self._level_memberships(rows)
            for part, t in zip(head['shallow'] + [head], shares):
                part['counts'][:, values] += np.add.reduceat(t[order], starts, axis=0).T
                part['mass'] = part['counts'].sum(1, keepdims=True)
                part['distinct'] = (part['counts'] > 1e-9).sum(1, keepdims=True)
            if head.get('target_sum') is not None and head.get('embeddings') is not None:
                head['target_sum'] = head['target_sum'] + shares[-1].T @ np.asarray(head['embeddings'], np.float64)[targets]
            head['probability'] = self._head_read(head)
            return self
        shares = self.assignments(rows)
        head['counts'][:, values] += np.add.reduceat(shares[order], starts, axis=0).T
        head['mass'] = head['counts'].sum(1, keepdims=True)
        head['distinct'] = (head['counts'] > 1e-9).sum(1, keepdims=True)
        if head.get('target_sum') is not None and head.get('embeddings') is not None:
            head['target_sum'] = head['target_sum'] + shares.T @ np.asarray(head['embeddings'], np.float64)[targets]
        head['probability'] = self._head_read(head)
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
            shares.append(memberships[-1])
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
        head['probability'] = self._head_read(head)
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

    def predict_proba(self, frame, label):
        head = getattr(self, 'observed_targets', {}).get(label)
        observed = frame.drop(columns=[*self.labels, label], errors='ignore')
        t = self.assignments(observed)
        if head is None:
            _, _, log_p = self._parameters(self.statistics)
            probability = t @ np.exp(log_p[:, self.encoder.block(label)])
            categories = self.encoder.categories[label]
        else:
            probability = t @ head['probability']
            categories = head['categories']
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
