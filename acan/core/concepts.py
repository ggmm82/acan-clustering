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

    def __init__(self, max_concepts=1024, rows_per_concept=4, kappa=1., seed=0,
                 judged_rows=2000, merge_fraction=.05, em_steps=3, restarts=1, restart_rows=5000,
                 covariance=True, covariance_attributes=128, shared_start=128, bins=None, refine_rows=20000, chunk_rows=100000, workers=1,
                 distinct=False):
        self.shared_start = shared_start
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
        if not (self.covariance and self.labels and 1 < len(block) <= self.covariance_attributes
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

    def partial_fit(self, frame, labels=(), step=.5):
        """One online natural-EM step on a new block, keeping the concepts learned so far."""
        if getattr(self, 'statistics', None) is None or getattr(self, 'encoder', None) is None:
            return self.fit(frame, labels)
        data = self._seen(self.encoder.transform(frame))[0]
        t = self._route(self.statistics, data, self._weights(0.))[0]
        batch = self._statistics(t, data)
        self.statistics = natural_em_dict(self.statistics, batch, max(0., min(1., float(step))))
        self.rows += len(frame)
        return self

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

    def fit_chunks(self, read, labels=(), encoder=None, progress=None):
        """Learn from a table too large to hold: ``read()`` gives its rows as an iterator of frames.

        Three passes, each linear in the rows and with one chunk in memory:
        1. the scale of every attribute, and ``refine_rows`` rows drawn at random;
        2. the scan: every row enters a block once, and the blocks are generalized (acan/core/scan.py);
        3. the levels are found on the rows drawn, starting from the concepts of the scan, and in a
           last pass every row is added to the concepts of the working level: their sums are over
           the whole table.
        """
        self.category_regions = {}
        self.observed_targets = {}
        self.labels = list(labels)
        rng = np.random.default_rng(self.seed)
        self.encoder = encoder or Encoder().fit_chunks(read())
        drawn, keys, self.rows = None, np.zeros(0), 0
        total = getattr(self, '_total', None)                    # known when the table is held in memory
        join = lambda first, second: pd.concat((first, second)) if hasattr(first, 'iloc') else np.concatenate((first, second))
        take = lambda rows, index: rows.iloc[index] if hasattr(rows, 'iloc') else rows[index]
        for frame in read():                                     # the rows with the smallest random keys: a uniform draw
            self.rows += len(frame)
            key = rng.random(len(frame))
            drawn = frame if drawn is None else join(drawn, frame)
            keys = np.concatenate((keys, key))
            if len(keys) > self.refine_rows:
                keep = np.sort(np.argpartition(keys, self.refine_rows)[:self.refine_rows])
                drawn, keys = take(drawn, keep), keys[keep]
            self._tell('scale', rows=self.rows, total=total)
        sample = self.encoder.transform(drawn)
        self._roots(sample)
        k = int(min(self.max_concepts, max(self.rows//self.rows_per_concept, 1)))
        blocks = Scan(self, self._block(k, self.rows))
        # Chunks are independent: their blocks are added afterwards. The processes are started afresh
        # (spawn), so a script that asks for them must protect its entry point with ``if __name__ == '__main__'``.
        if self.workers > 1:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                waiting = []
                for frame in read():                             # a few chunks in flight, in the order of the table
                    waiting.append(pool.submit(scan_part, (self, blocks.bins, frame)))
                    if len(waiting) >= 2*self.workers:
                        blocks.absorb(waiting.pop(0).result())
                        self._tell('scan', rows=blocks.rows, total=self.rows, concepts=blocks.concepts())
                for part in waiting:
                    blocks.absorb(part.result())
                    self._tell('scan', rows=blocks.rows, total=self.rows, concepts=blocks.concepts())
        else:
            for frame in read():
                blocks.push(self.encoder.transform(frame))
                self._tell('scan', rows=blocks.rows, total=self.rows, concepts=blocks.concepts())
        self._learn(sample, progress, specific=blocks.result())
        if self.rows > len(drawn):
            self._finish(read)
        return self

    def _finish(self, read, counted=False):
        """Every row of the table is added to the concepts of the working level, as it recognizes them."""
        total, cross, done = None, None, 0
        for item in read():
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

    def fit_observed_target(self, label, categories, chunks, validation):
        """Fit a new categorical column after fitting the geometry on its observed predictors.

        Batches give predictor rows and integer indices into categories. The same memberships read
        and update the target. Validation chooses its smoothing without changing the geometry.
        """
        if label in self.encoder.numeric or label in self.encoder.categorical:
            raise ValueError("La colonna da aggiungere deve essere esterna ai predittori addestrati.")
        categories = list(categories)
        if not categories or len(set(categories)) != len(categories):
            raise ValueError("Serve un dizionario di categorie distinte.")
        counts = np.zeros((self.concepts, len(categories)))

        def encode(rows, targets):
            targets = np.asarray(targets)
            if targets.ndim != 1 or len(targets) != len(rows) or not np.issubdtype(targets.dtype, np.integer):
                raise ValueError("Serve una categoria codificata per ogni riga.")
            if np.any((targets < 0) | (targets >= len(categories))):
                raise ValueError("Categoria fuori dal dizionario.")
            return self.assignments(rows), targets

        for rows, targets in chunks:
            if not len(rows):
                continue
            shares, targets = encode(rows, targets)
            order = np.argsort(targets, kind='stable')
            values, starts = np.unique(targets[order], return_index=True)
            counts[:, values] += np.add.reduceat(shares[order], starts, axis=0).T
        if counts.sum() == 0:
            raise ValueError("Servono righe di training per il target.")
        mass = counts.sum(1, keepdims=True)
        distinct = (counts > 1e-9).sum(1, keepdims=True)
        frequency = counts.sum(0) + 1
        prior = frequency / frequency.sum()
        scores = np.zeros(len(KAPPA_GRID))
        n = 0
        for rows, targets in validation:
            shares, targets = encode(rows, targets)
            n += len(targets)
            for j, kappa in enumerate(KAPPA_GRID):
                q = categorical_reading(counts[:, targets], mass, distinct, prior[targets], kappa, np)
                p = np.einsum('ij,ji->i', shares, q)
                scores[j] -= np.log(np.maximum(p, 1e-300)).sum()
        if not n:
            raise ValueError("Servono righe di validazione per il giudizio.")
        kappa = KAPPA_GRID[int(scores.argmin())]
        if not hasattr(self, 'observed_targets'):
            self.observed_targets = {}
        self.observed_targets[label] = dict(
            categories=categories,
            kappa=kappa,
            probability=categorical_reading(counts, mass, distinct, prior, kappa, np),
        )
        getattr(self, 'category_regions', {}).pop(label, None)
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

    # ---- incremental multi-level graph on streaming tables ----------------------
    _WIDE_KAPPAS = KAPPA_GRID + (512.,)
    _INV_SCALES = (0., 1., 2.5, 5.)
    _LEVEL_ETAS = (0., .25, .5, 1.)
    _STREAM_SINGLETON_DISTINCT = 256     # a context richer than this forgets the continuations seen once
    _STREAM_CONCEPT_CEILING = 512        # hard ceiling of concepts per level
    _STREAM_MAX_DEPTH = 8                # deepest residual level of the graph
    _STREAM_GRAPH_FLOOR = 0.20           # least share of the distribution the graph keeps after the chain

    @staticmethod
    def _accum_cat_matrix(t, codes, k, width):
        counts = np.zeros((k, width), np.float32)
        if not len(codes):
            return counts
        order = np.argsort(codes, kind='stable')
        vals, starts = np.unique(codes[order], return_index=True)
        t32 = np.asarray(t, np.float32)
        counts[:, vals] += np.add.reduceat(t32[order], starts, axis=0).T
        return counts

    def _stream_std_xy(self, X, Y_sem=None):
        dx = self._stream_dx
        if Y_sem is None:
            zx = (np.asarray(X, np.float64) - self._stream_mean[:dx]) / self._stream_std[:dx]
            out = np.zeros((len(zx), self._stream_dtot), np.float64)
            out[:, :dx] = zx
            return out
        xy = np.hstack([np.asarray(X, np.float64), np.asarray(Y_sem, np.float64)])
        return (xy - self._stream_mean) / self._stream_std

    def _stream_route_level(self, s, z, weights):
        c = np.maximum(s['C'], 1e-12)
        pr_v = np.maximum(s['PV'] / c[:, None], 1e-9)
        g, v = centre_variance(c[:, None], s['U'], s['Q'], pr_v, self.kappa, np)
        v = np.maximum(v, 1e-3)
        a = 1. / v
        const = (weights[None, :] * (g * g * a + np.log(v) + LOG_2PI)).sum(1)
        logits = -.5 * (((z * z) * weights) @ a.T - 2. * (z * weights) @ (g * a).T + const[None, :])
        logits += np.log(c / c.sum())[None, :]
        return _softmax(logits)[0], g, v

    def _stream_route_cached(self, lv, z):
        """``_stream_route_level`` on the recognition weights with the level constants kept in the plan."""
        plan = self._stream_level_plan(lv)
        route = plan.get('route')
        if route is None:
            s = lv['s']
            c = np.maximum(s['C'], 1e-12)
            pr_v = np.maximum(s['PV'] / c[:, None], 1e-9)
            g, v = centre_variance(c[:, None], s['U'], s['Q'], pr_v, self.kappa, np)
            v = np.maximum(v, 1e-3)
            a = 1. / v
            w = self._stream_w_obs
            const = (w[None, :] * (g * g * a + np.log(v) + LOG_2PI)).sum(1)
            route = dict(
                g=g, v=v, a=np.ascontiguousarray(a), ga=np.ascontiguousarray(g * a),
                const=const, log_prior=np.log(c / c.sum()), w=w,
            )
            plan['route'] = route
        w = route['w']
        logits = -.5 * (((z * z) * w) @ route['a'].T - 2. * (z * w) @ route['ga'].T + route['const'][None, :])
        logits += route['log_prior'][None, :]
        return _softmax(logits)[0], route['g'], route['v']

    def _stream_pair_cp(self, s):
        c = np.maximum(s['C'], 1e-12)
        var = unbiased(np.maximum(s['Q'] / c[:, None] - (s['U'] / c[:, None]) ** 2, 0.), c[:, None], np)
        pr = np.maximum(s['PV'] / c[:, None], 1e-9)
        ratio = np.where(pr > CONSTANT, var / np.maximum(pr, CONSTANT), 1.)
        n = float(c.sum())
        return float((pair_mass(c, np) * (1. - np.minimum(ratio, 2.)).mean(-1)).sum() / max(n * (n - 1.), 1e-12))

    def _stream_within_group_probs(self, y_hat_sem, y_codes, g_codes, scale):
        if scale <= 0. or self._stream_unit_emb is None:
            return self._stream_group_pu[y_codes]
        p_in = np.empty(len(y_codes), np.float64)
        u_emb = self._stream_unit_emb
        for gid in np.unique(g_codes):
            rows = np.flatnonzero(g_codes == gid)
            mem = self._stream_members[int(gid)]
            pu = self._stream_pi[mem]
            pu = pu / max(float(pu.sum()), 1e-30)
            pos = np.searchsorted(mem, y_codes[rows])
            logits = (y_hat_sem[rows] @ u_emb[mem].T) * scale + np.log(np.maximum(pu, 1e-30))[None, :]
            top = logits.max(1, keepdims=True)
            ex = np.exp(logits - top)
            probs = ex / ex.sum(1, keepdims=True)
            p_in[rows] = probs[np.arange(len(rows)), pos]
        return np.maximum(p_in, 1e-300)

    def _stream_level_plan(self, lv):
        """Cached reading constants of one level: masses, distinct counts and smoothing.

        ``Ng``, ``Nv`` and the calibrated dampings only change when the level is updated or calibrated,
        while the readout asks for their row sums on every single symbol.  Keeping them here makes the
        per-symbol cost proportional to the n-gram cells that are actually read instead of rescanning
        the whole level (7.8 million cells of ``Nv`` at ``V = 32.000``) for each generated token.
        """
        plan = lv.get('_plan')
        if plan is not None:
            return plan
        c = np.maximum(lv['s']['C'], 1e-12)
        dx = self._stream_dx
        plan = {'gy_std': np.ascontiguousarray(lv['s']['U'][:, dx:] / c[:, None])}
        Ng, Nv = lv.get('Ng'), lv.get('Nv')
        if Ng is not None:
            mg = Ng.sum(1).astype(np.float64)
            dg = (Ng > 1e-6).sum(1).astype(np.float64)
            wg = float(lv['gk']) * np.maximum(dg, 1.)
            deng = np.maximum(mg + wg, 1e-12)
            plan.update(
                mg=mg, dg=dg, wg=wg, deng=deng, wg_norm=np.ascontiguousarray(wg / deng),
                Ng_norm=np.ascontiguousarray(Ng.astype(np.float64) / deng[:, None]),
            )
        if Nv is not None:
            mv = Nv.sum(1).astype(np.float64)
            dv = (Nv > 1e-6).sum(1).astype(np.float64)
            wv = float(lv['tk']) * np.maximum(dv, 1.)
            denv = np.maximum(mv + wv, 1e-12)
            plan.update(
                mv=mv, dv=dv, wv=wv, denv=denv, wv_norm=np.ascontiguousarray(wv / denv),
                inv_denv=np.ascontiguousarray(1. / denv),
                inv_denv32=np.ascontiguousarray(1. / denv).astype(np.float32),
            )
        lv['_plan'] = plan
        return plan

    @staticmethod
    def _stream_level_plan_drop(lv):
        lv.pop('_plan', None)

    def _stream_level_probs(self, lv, t_obs, y_codes, g_codes, prior_v, prior_g, y_cum_prev):
        dx = self._stream_dx
        plan = self._stream_level_plan(lv)
        y_cum = y_cum_prev + (t_obs @ plan['gy_std']) * self._stream_std[dx:]
        y_sem = y_cum + self._stream_mean[dx:]

        Ng, Nv = lv['Ng'], lv['Nv']
        ug, inv_g = np.unique(g_codes, return_inverse=True)
        ng_hit = (t_obs @ plan['Ng_norm'])[:, ug]
        pg_new = np.maximum(
            ng_hit[np.arange(len(y_codes)), inv_g] + (t_obs @ plan['wg_norm']) * prior_g, 1e-300
        )

        eta = lv['eta']
        if eta > 0.:
            q_in = self._stream_within_group_probs(y_sem, y_codes, g_codes, lv['inv_scale'])
            p_cont = np.maximum(pg_new * q_in, 1e-300)
            p_base = p_cont if eta >= 1. else ((1. - eta) * prior_v + eta * p_cont)
        else:
            p_base = prior_v

        if Nv is not None:
            uy, inv_y = np.unique(y_codes, return_inverse=True)
            nv_hit = Nv[:, uy].T.astype(np.float64)[inv_y]
            pv_new = np.maximum(
                (t_obs * nv_hit) @ plan['inv_denv'] + (t_obs @ plan['wv_norm']) * p_base, 1e-300
            )
        else:
            pv_new = np.maximum(p_base, 1e-300)
        return pv_new, pg_new, y_cum

    def _stream_calibrate_level(self, lv, t_cal, y_cal, g_cal, prior_v, prior_g, y_cum_prev, is_first=False, fast=False):
        dx = self._stream_dx
        plan = self._stream_level_plan(lv)
        y_cum = y_cum_prev + (t_cal @ plan['gy_std']) * self._stream_std[dx:]
        y_sem = y_cum + self._stream_mean[dx:]

        Ng, Nv = lv['Ng'], lv['Nv']
        mg, dg = plan['mg'], plan['dg']
        ug, inv_g = np.unique(g_cal, return_inverse=True)
        hg = t_cal * Ng[:, ug].T.astype(np.float64)[inv_g]

        scales = (lv['inv_scale'],) if (fast or self._stream_unit_emb is None) else self._INV_SCALES
        qin_map = {sc: self._stream_within_group_probs(y_sem, y_cal, g_cal, sc) for sc in scales}
        etas = (1.,) if is_first else ((lv['eta'],) if fast else self._LEVEL_ETAS)
        gks = (lv['gk'],) if fast else self._WIDE_KAPPAS

        best_cfg = (lv['gk'], lv['inv_scale'], 1. if is_first else lv['eta'])
        best_nll = float(-np.log(np.maximum(prior_v, 1e-300)).mean()) + 1e-6
        best_base = prior_v
        best_pg = prior_g

        for gk in gks:
            wg = float(gk) * np.maximum(dg, 1.)
            deng = np.maximum(mg + wg, 1e-12)
            pg = np.maximum(hg @ (1. / deng) + (t_cal @ (wg / deng)) * prior_g, 1e-300)
            for sc, q_in in qin_map.items():
                p_cont = np.maximum(pg * q_in, 1e-300)
                for eta in etas:
                    base = p_cont if eta >= 1. else (prior_v if eta <= 0. else ((1. - eta) * prior_v + eta * p_cont))
                    nll = float(-np.log(np.maximum(base, 1e-300)).mean())
                    if nll < best_nll:
                        best_nll = nll
                        best_cfg = (float(gk), float(sc), float(eta))
                        best_base = base
                        best_pg = pg

        lv['gk'], lv['inv_scale'], lv['eta'] = best_cfg
        best_pv = best_base
        if Nv is not None:
            mv, dv = plan['mv'], plan['dv']
            uy, inv_y = np.unique(y_cal, return_inverse=True)
            hv = t_cal * Nv[:, uy].T.astype(np.float64)[inv_y]
            best_tk = lv['tk']
            best_vnll = float('inf')
            tks = (lv['tk'], 16., 64., 256.) if fast else self._WIDE_KAPPAS
            for tk in tks:
                wv = float(tk) * np.maximum(dv, 1.)
                denv = np.maximum(mv + wv, 1e-12)
                pv = np.maximum(hv @ (1. / denv) + (t_cal @ (wv / denv)) * best_base, 1e-300)
                nll = float(-np.log(pv).mean())
                if nll < best_vnll:
                    best_vnll, best_tk, best_pv = nll, float(tk), pv
            lv['tk'] = best_tk
            best_nll = best_vnll
        self._stream_level_plan_drop(lv)
        return best_nll, best_pv, best_pg, y_cum

    def _stream_discover_level(self, z_tr, pv_tr, y_tr, g_tr, z_cal, y_cal, g_cal, prior_vc, prior_gc, y_cum_c,
                               is_first=False, bins=48, seed=0):
        """ConceptModel generalization path judged by paired 1-SE on lexical-group categorical_reading + semantic target."""
        dx = self._stream_dx
        n_fit = min(len(z_tr), 16384)
        if n_fit < 8:
            return None, None
        rng = np.random.default_rng(seed)
        idx_f = rng.choice(len(z_tr), n_fit, replace=False) if len(z_tr) > n_fit else np.arange(len(z_tr))
        zf, pvf, yf, gf = z_tr[idx_f], pv_tr[idx_f], y_tr[idx_f], g_tr[idx_f]
        n_c = min(len(z_cal), 8192)
        zc, yc, gc = z_cal[:n_c], y_cal[:n_c], g_cal[:n_c]
        pr_v, pr_g, ycc = prior_vc[:n_c], prior_gc[:n_c], y_cum_c[:n_c]

        eff_bins = max(4, min(int(bins), self._stream_max_k // 2, max(n_fit // max(self.rows_per_concept, 4), 4)))
        s = scan_numeric_matrix(zf, pvf, self._stream_rec_mask, bins=eff_bins, max_rows=min(n_fit, 12288), seed=seed)
        if len(s['C']) > self._stream_max_k:
            # Reduce initial concepts down to max_level_concepts by reader_cost
            while len(s['C']) > self._stream_max_k:
                k_cur = len(s['C'])
                n_m = min(k_cur - self._stream_max_k, max(1, (k_cur - self._stream_max_k + 1) // 2))
                cost = huygens_pair_costs(s['C'], s['U'][:, :dx], s['Q'][:, :dx], s['PV'][:, :dx])
                iu, ju = np.triu_indices(k_cur, 1)
                used = np.zeros(k_cur, bool); keep = np.ones(k_cur, bool); cnt = 0
                for p_i in np.argsort(cost[iu, ju]):
                    a, b = int(iu[p_i]), int(ju[p_i])
                    if not used[a] and not used[b]:
                        used[a] = used[b] = True
                        for key in s:
                            s[key][a] += s[key][b]
                        keep[b] = False; cnt += 1
                        if cnt >= n_m:
                            break
                s = {key: val[keep] for key, val in s.items()}

        for _ in range(4):
            t, _, _ = self._stream_route_level(s, zf, self._stream_w_train)
            s = dict(C=t.sum(0), U=t.T @ zf, Q=t.T @ (zf * zf), PV=t.T @ pvf)
            alive = s['C'] > 1e-6
            if not alive.all() and alive.any():
                s = {key: val[alive] for key, val in s.items()}

        path = []
        judged_at = np.inf
        first_k = len(s['C'])
        while True:
            k_now = len(s['C'])
            cp = self._stream_pair_cp(s)
            lp_vec = None
            score = -np.inf
            if k_now <= 48 or k_now <= .85 * judged_at or k_now == 1:
                judged_at = k_now
                t_f, _, _ = self._stream_route_level(s, zf, self._stream_w_train)
                Ng = self._accum_cat_matrix(t_f, gf, k_now, self._stream_n_groups)
                Nv = self._accum_cat_matrix(t_f, yf, k_now, self._stream_vocab)
                tmp_lv = dict(s=s, Ng=Ng, Nv=Nv, gk=4., tk=64., inv_scale=1., eta=1. if is_first else .5)
                t_c, _, _ = self._stream_route_level(s, zc, self._stream_w_obs)
                _, pv_c, _, _ = self._stream_calibrate_level(
                    tmp_lv, t_c, yc, gc, pr_v, pr_g, ycc, is_first=is_first, fast=True
                )
                lp_vec = np.log(np.maximum(pv_c, 1e-300))
                score = float(lp_vec.mean())
                self._tell('levels', concepts=k_now, start=first_k, search=1 if is_first else 2, score=score)
            path.append(dict(k=k_now, statistics={key: val.copy() for key, val in s.items()},
                             pair_criterion=cp, score=score, lp=lp_vec))
            if k_now <= 1:
                break
            n_merge = max(int(k_now * .12), 1)
            cost = huygens_pair_costs(s['C'], s['U'][:, :dx], s['Q'][:, :dx], s['PV'][:, :dx])
            iu, ju = np.triu_indices(k_now, 1)
            used = np.zeros(k_now, bool); keep = np.ones(k_now, bool); merged = 0
            for p_i in np.argsort(cost[iu, ju]):
                a, b = int(iu[p_i]), int(ju[p_i])
                if not used[a] and not used[b]:
                    used[a] = used[b] = True
                    for key in s:
                        s[key][a] += s[key][b]
                    keep[b] = False; merged += 1
                    if merged >= n_merge:
                        break
            s = {key: val[keep] for key, val in s.items()}
            for _ in range(2):
                t, _, _ = self._stream_route_level(s, zf, self._stream_w_train)
                s = dict(C=t.sum(0), U=t.T @ zf, Q=t.T @ (zf * zf), PV=t.T @ pvf)
                alive = s['C'] > 1e-6
                if not alive.all() and alive.any():
                    s = {key: val[alive] for key, val in s.items()}

        scored = [st for st in path if st['lp'] is not None]
        if not scored:
            return None, None
        best = max(scored, key=lambda st: st['score'])

        def within_paired_se(st):
            if st is best:
                return True
            diff = best['lp'] - st['lp']
            se = float(diff.std(ddof=1) / np.sqrt(max(len(diff) - 1, 1)))
            return float(diff.mean()) <= se + 1e-12

        chosen = min((st for st in scored if within_paired_se(st)), key=lambda st: st['k'])
        top_cp = max(st['pair_criterion'] for st in path)
        min_gen_k = max(4, min(16, chosen['k'] // 2))
        general = min((st for st in path if st['pair_criterion'] >= top_cp - TIE * abs(top_cp) and st['k'] >= min_gen_k),
                      key=lambda st: st['k'], default=chosen)
        return general, chosen

    def _stream_sync_unigram(self, y_codes):
        V = self._stream_vocab
        if len(y_codes):
            self._stream_tok_counts += np.bincount(y_codes, minlength=V).astype(np.float64)
        alpha = .5 if V > 64 else 1.
        self._stream_pi = (self._stream_tok_counts + alpha) / max(float(self._stream_tok_counts.sum()) + alpha * V, 1.)
        self._stream_pi_g = np.maximum(
            np.bincount(self._stream_groups, weights=self._stream_pi, minlength=self._stream_n_groups), 1e-30
        )
        self._stream_group_pu = self._stream_pi / self._stream_pi_g[self._stream_groups]
        self._stream_group_log_pu = np.log(np.maximum(self._stream_group_pu, 1e-30))

    def _stream_update_discrete_tables(self, discrete_keys, y_codes, caps):
        from acan.core.category_table import Table
        from acan.core.conditional import ConditionalReading

        V = self._stream_vocab
        while len(self._stream_tables) < len(discrete_keys):
            self._stream_tables.append(Table.empty(V))
        for idx, keys in enumerate(discrete_keys):
            keys = np.asarray(keys, np.uint64)
            seen = keys != 0
            if not np.any(seen):
                continue
            self._stream_tables[idx] = self._stream_tables[idx] + Table.count(keys[seen], y_codes[seen], V)
            cap = caps[idx] if idx < len(caps) else caps[-1]
            tab = self._stream_tables[idx]
            if len(tab.keys) and cap and len(tab.keys) >= cap:
                # At its ceiling the table forgets the continuations seen once of its richest contexts
                # before it drops whole keys, and then keeps only the heaviest keys.
                pruned = tab.trimmed(int(cap), self._STREAM_SINGLETON_DISTINCT)
                if pruned is not tab:
                    self._stream_tables[idx] = pruned

        reading = ConditionalReading(V)
        reading.prior = self._stream_pi.copy()
        for idx, (tab, kw) in enumerate(zip(self._stream_tables, self._stream_cw)):
            if np.isfinite(kw) and len(tab.keys):
                reading.levels.append((f'k{idx + 1}', tab, float(kw)))
        self.category_regions = {'y': reading}

    def _stream_calibrate_all(self, cal):
        from acan.core.conditional import ConditionalReading, calibrated_weights

        zc = self._stream_std_xy(cal['X'], cal.get('Y'))
        yc = np.asarray(cal['y'], np.int64)
        gc = self._stream_groups[yc]
        pv_c = self._stream_pi[yc].copy()
        pg_c = self._stream_pi_g[gc].copy()
        y_cum = np.zeros((len(yc), self._stream_dy), np.float64)
        cur_zc = zc
        for li, lv in enumerate(self._stream_levels):
            tc, g_lv, _ = self._stream_route_level(lv['s'], cur_zc, self._stream_w_obs)
            _, pv_c, pg_c, y_cum = self._stream_calibrate_level(
                lv, tc, yc, gc, pv_c, pg_c, y_cum, is_first=(li == 0), fast=False
            )
            cur_zc = cur_zc - tc @ g_lv

        stats = []
        init_w = []
        cal_keys = cal.get('discrete_keys') or ()
        for idx, tab in enumerate(self._stream_tables):
            if idx < len(cal_keys):
                stats.append(tab.lookup(np.asarray(cal_keys[idx], np.uint64), yc))
            else:
                z = np.zeros(len(yc), np.float64)
                stats.append((z, z, z))
            prev_w = self._stream_cw[idx] if idx < len(self._stream_cw) and np.isfinite(self._stream_cw[idx]) else (2. * (idx + 1))
            init_w.append(prev_w)
        has_ep = cal.get('ep') is not None
        if has_ep:
            stats.append(cal['ep'])
            prev_ep = self._stream_ep_kappa if np.isfinite(self._stream_ep_kappa) else 1.
            init_w.append(prev_ep)

        if stats:
            chosen_w = calibrated_weights(stats, init_w, pv_c)
            if has_ep:
                self._stream_cw = [float(w) for w in chosen_w[:-1]]
                self._stream_ep_kappa = float(chosen_w[-1])
            else:
                self._stream_cw = [float(w) for w in chosen_w]

        reading = ConditionalReading(self._stream_vocab)
        reading.prior = self._stream_pi.copy()
        for idx, (tab, kw) in enumerate(zip(self._stream_tables, self._stream_cw)):
            if np.isfinite(kw) and len(tab.keys):
                reading.levels.append((f'k{idx + 1}', tab, float(kw)))
        self.category_regions = {'y': reading}

        graph_p = pv_c
        p_fin = pv_c.copy()
        retained = np.ones(len(pv_c), np.float64)
        n_disc = len(self._stream_tables)
        for (m_s, n_s, d_s), kw in zip(stats[:n_disc], self._stream_cw):
            if np.isfinite(kw):
                w_s = float(kw) * np.maximum(d_s, 1.)
                retained = retained * (w_s / np.maximum(m_s + w_s, 1e-12))
                p_fin = categorical_reading(n_s, m_s, d_s, p_fin, kw, np)
        if has_ep and np.isfinite(self._stream_ep_kappa):
            m_e, n_e, d_e = cal['ep']
            w_e = float(self._stream_ep_kappa) * np.maximum(d_e, 1.)
            retained = retained * (w_e / np.maximum(m_e + w_e, 1e-12))
            p_fin = categorical_reading(n_e, m_e, d_e, p_fin, self._stream_ep_kappa, np)
        p_fin = self._stream_blend_graph(p_fin, graph_p, retained)
        return float(-np.log(np.maximum(p_fin, 1e-300)).mean())

    def _stream_refresh_graph(self, sample_X):
        """Populate native ConceptModel ``self.levels``, ``parents`` multi-parent matrices and ``self.edges``."""
        if not self._stream_levels:
            self.levels, self.edges = [], []
            return
        xs = np.asarray(sample_X[:min(len(sample_X), 4096)], np.float64)
        cur_z = self._stream_std_xy(xs, None)
        n = max(len(cur_z), 1)
        routed = []
        out_levels = []
        for place, lv in enumerate(self._stream_levels):
            t_obs, g_lv, _ = self._stream_route_level(lv['s'], cur_z, self._stream_w_obs)
            routed.append(t_obs)
            mass_sample = t_obs.sum(0)
            tot_c = max(float(lv['s']['C'].sum()), 1e-12)
            mass_share = lv['s']['C'] / tot_c
            parents = None
            if place > 0:
                parents = (routed[place - 1].T @ t_obs) / np.maximum(mass_sample[None, :], 1e-12)
                col_s = parents.sum(0, keepdims=True)
                uniform_p = 1. / max(parents.shape[0], 1)
                parents = np.where(col_s > 1e-9, parents / np.maximum(col_s, 1e-12), uniform_p)
            e1, e2, ew = self._edges(t_obs)
            lvl_edges = [(int(i), int(j), float(w / n)) for i, j, w in zip(e1, e2, ew)]
            cp = self._stream_pair_cp(lv['s'])
            out_levels.append(dict(
                depth=place + 1,
                concepts=int(len(lv['s']['C'])),
                pair_criterion=cp,
                score=float(-self._stream_last_cal_nll) if self._stream_last_cal_nll is not None else 0.,
                mass=mass_share,
                in_use=float((t_obs.max(0) > .05).sum()),
                parents=parents,
                edges=lvl_edges,
                statistics=lv['s'],
                gk=lv['gk'],
                tk=lv['tk'],
                inv_scale=lv['inv_scale'],
                eta=lv['eta'],
            ))
            cur_z = cur_z - t_obs @ g_lv
        self.levels = out_levels
        self.statistics = self._stream_levels[-1]['s']
        self.edges = out_levels[-1]['edges']

    def _stream_snapshot(self):
        return dict(
            pi=self._stream_pi.copy(),
            pi_g=self._stream_pi_g.copy(),
            group_pu=self._stream_group_pu.copy(),
            group_log_pu=self._stream_group_log_pu.copy(),
            cw=list(self._stream_cw),
            ep_kappa=float(self._stream_ep_kappa),
            levels=[dict(
                s={k: v.copy() for k, v in lv['s'].items()},
                Ng=lv['Ng'].copy(),
                Nv=None if lv['Nv'] is None else lv['Nv'].copy(),
                gk=lv['gk'], tk=lv['tk'], inv_scale=lv['inv_scale'], eta=lv['eta'],
            ) for lv in self._stream_levels],
        )

    def _stream_restore_readout(self, snap):
        """Restore validated structure/parameters if calibration regressed, while keeping additive counts where dimensions match."""
        self._stream_cw = list(snap['cw'])
        self._stream_ep_kappa = float(snap['ep_kappa'])
        if len(self._stream_levels) != len(snap['levels']):
            self._stream_levels = snap['levels'][:len(self._stream_levels)]
        for cur, old in zip(self._stream_levels, snap['levels']):
            if len(cur['s']['C']) != len(old['s']['C']):
                cur.update(old)
            else:
                cur['gk'], cur['tk'], cur['inv_scale'], cur['eta'] = old['gk'], old['tk'], old['inv_scale'], old['eta']
            self._stream_level_plan_drop(cur)

    def fit_streaming_table(self, X, Y_sem, y_codes, *, vocabulary, groups=None, unit_embeddings=None,
                            discrete_keys=(), ep_stats=None, cal_table=None, max_level_concepts=192,
                            discrete_caps=(65536, 350000, 300000), immediate_cols=0, progress=None):
        """Discover the initial multi-level ConceptModel DAG on a streaming causal table ``[X | Y_sem]``."""
        X = np.asarray(X, np.float32)
        Y_sem = np.asarray(Y_sem, np.float32)
        y_codes = np.asarray(y_codes, np.int64)
        V = int(vocabulary)

        if cal_table is None and len(X) >= 64:
            n_cal = max(16, min(len(X) // 10, 8192))
            cut = len(X) - n_cal
            cal_table = dict(
                X=X[cut:], Y=Y_sem[cut:], y=y_codes[cut:],
                discrete_keys=[np.asarray(k, np.uint64)[cut:] for k in discrete_keys],
                ep=None if ep_stats is None else tuple(np.asarray(e, np.float64)[cut:] for e in ep_stats),
            )
            X, Y_sem, y_codes = X[:cut], Y_sem[:cut], y_codes[:cut]
            discrete_keys = [np.asarray(k, np.uint64)[:cut] for k in discrete_keys]
            if ep_stats is not None:
                ep_stats = tuple(np.asarray(e, np.float64)[:cut] for e in ep_stats)
        elif cal_table is None:
            cal_table = dict(X=X, Y=Y_sem, y=y_codes, discrete_keys=discrete_keys, ep=ep_stats)

        self._stream_cal_cache = cal_table
        self._stream_vocab = V
        self._stream_dx = int(X.shape[1])
        self._stream_dy = int(Y_sem.shape[1])
        self._stream_dtot = self._stream_dx + self._stream_dy
        self._stream_max_k = max(8, min(int(max_level_concepts), int(self.max_concepts), self._STREAM_CONCEPT_CEILING))
        self.rows = int(len(X))
        self.stream_events = []

        if groups is None:
            n_g = min(V, max(2, int(np.ceil(np.sqrt(V)))))
            groups = np.arange(V, dtype=np.int64) % n_g
        self._stream_groups = np.asarray(groups, np.int64)
        self._stream_n_groups = int(self._stream_groups.max()) + 1
        self._stream_members = [np.flatnonzero(self._stream_groups == g) for g in range(self._stream_n_groups)]
        self._stream_grp_order = np.argsort(self._stream_groups, kind='stable')
        sorted_g = self._stream_groups[self._stream_grp_order]
        chg = np.flatnonzero(np.r_[True, sorted_g[1:] != sorted_g[:-1]])
        self._stream_grp_cuts = chg
        self._stream_grp_nonempty = sorted_g[chg]
        self._stream_unit_emb = None if unit_embeddings is None else np.asarray(unit_embeddings, np.float64)

        self._stream_tok_counts = np.zeros(V, np.float64)
        self._stream_sync_unigram(y_codes)

        xy = np.hstack([X.astype(np.float64), Y_sem.astype(np.float64)])
        self._stream_mean = xy.mean(0)
        std = xy.std(0)
        self._stream_std = np.where(std > 1e-8, std, 1.)
        self._stream_rec_mask = np.zeros(self._stream_dtot, bool)
        self._stream_rec_mask[:self._stream_dx] = True

        # Dimension-balanced routing weights; immediate columns carry slightly stronger recognition focus if marked.
        scale_x = .45
        wx = np.full(self._stream_dx, scale_x, np.float64)
        if 0 < immediate_cols < self._stream_dx:
            wx[:immediate_cols] = scale_x * 1.35
        self._stream_w_obs = np.zeros(self._stream_dtot, np.float64)
        self._stream_w_obs[:self._stream_dx] = wx
        self._stream_w_train = np.empty(self._stream_dtot, np.float64)
        self._stream_w_train[:self._stream_dx] = wx
        self._stream_w_train[self._stream_dx:] = float(wx.sum()) / max(self._stream_dy, 1)

        z_tr = (xy - self._stream_mean) / self._stream_std
        g_tr = self._stream_groups[y_codes]
        zc = self._stream_std_xy(cal_table['X'], cal_table.get('Y'))
        yc = np.asarray(cal_table['y'], np.int64)
        gc = self._stream_groups[yc]
        pv_c0 = self._stream_pi[yc].copy()
        pg_c0 = self._stream_pi_g[gc].copy()
        y_cum_c0 = np.zeros((len(yc), self._stream_dy), np.float64)

        self._stream_levels = []
        self._stream_tables = []
        self._stream_cw = [2. * (i + 1) for i in range(len(discrete_keys))]
        self._stream_ep_kappa = 1.
        self._stream_last_cal_nll = None

        old_rep = self.report
        if progress is not None:
            self.report = progress
        try:
            # Level 1: general concepts of the table
            pv_tr = np.ones_like(z_tr)
            gen1, work1 = self._stream_discover_level(
                z_tr, pv_tr, y_codes, g_tr, zc, yc, gc, pv_c0, pg_c0, y_cum_c0,
                is_first=True, bins=min(48, self._stream_max_k), seed=self.seed,
            )
            s1_seed = (gen1['statistics'] if (gen1 is not None and work1 is not None and 1 < gen1['k'] < work1['k'])
                       else (work1['statistics'] if work1 is not None else dict(C=np.ones(1), U=np.zeros((1, self._stream_dtot)),
                                                                               Q=np.ones((1, self._stream_dtot)), PV=np.ones((1, self._stream_dtot)))))
            t1_tr, _, _ = self._stream_route_level(s1_seed, z_tr, self._stream_w_train)
            s1 = dict(C=t1_tr.sum(0), U=t1_tr.T @ z_tr, Q=t1_tr.T @ (z_tr * z_tr), PV=t1_tr.T @ pv_tr)
            Ng1 = self._accum_cat_matrix(t1_tr, g_tr, len(s1['C']), self._stream_n_groups)
            Nv1 = self._accum_cat_matrix(t1_tr, y_codes, len(s1['C']), V)
            lv1 = dict(s=s1, Ng=Ng1, Nv=Nv1, gk=4., tk=64., inv_scale=1., eta=1.)
            t1_c, g1_c, v1_c = self._stream_route_level(s1, zc, self._stream_w_obs)
            _, pv1_c, pg1_c, y_cum1_c = self._stream_calibrate_level(lv1, t1_c, yc, gc, pv_c0, pg_c0, y_cum_c0, is_first=True)
            self._stream_levels.append(lv1)

            # Level 2: particular residual concepts seen through Level 1 (_context residual)
            if len(s1['C']) >= 2 and len(z_tr) >= 128 and self.max_levels >= 2:
                t1_obs_tr, _, _ = self._stream_route_level(s1, z_tr, self._stream_w_obs)
                z2_tr = z_tr - t1_obs_tr @ g1_c
                pv2_tr = np.maximum(t1_obs_tr @ v1_c, 1e-3)
                z2_c = zc - t1_c @ g1_c
                _, work2 = self._stream_discover_level(
                    z2_tr, pv2_tr, y_codes, g_tr, z2_c, yc, gc, pv1_c, pg1_c, y_cum1_c,
                    is_first=False, bins=min(48, self._stream_max_k), seed=self.seed + 1,
                )
                if work2 is not None and work2['k'] > 1:
                    t2_tr, _, _ = self._stream_route_level(work2['statistics'], z2_tr, self._stream_w_train)
                    s2 = dict(C=t2_tr.sum(0), U=t2_tr.T @ z2_tr, Q=t2_tr.T @ (z2_tr * z2_tr), PV=t2_tr.T @ pv2_tr)
                    Ng2 = self._accum_cat_matrix(t2_tr, g_tr, len(s2['C']), self._stream_n_groups)
                    Nv2 = self._accum_cat_matrix(t2_tr, y_codes, len(s2['C']), V)
                    lv2 = dict(s=s2, Ng=Ng2, Nv=Nv2, gk=4., tk=64., inv_scale=1., eta=.5)
                    t2_c, _, _ = self._stream_route_level(s2, z2_c, self._stream_w_obs)
                    _, pv2_c, _, _ = self._stream_calibrate_level(lv2, t2_c, yc, gc, pv1_c, pg1_c, y_cum1_c, is_first=False)
                    diff = np.log(np.maximum(pv2_c, 1e-300)) - np.log(np.maximum(pv1_c, 1e-300))
                    se = float(diff.std(ddof=1) / np.sqrt(max(len(diff) - 1, 1)))
                    if float(diff.mean()) > se:
                        self._stream_levels.append(lv2)

            self._stream_update_discrete_tables(discrete_keys, y_codes, discrete_caps)
            self._stream_last_cal_nll = self._stream_calibrate_all(cal_table)
            self._stream_refresh_graph(cal_table['X'])
            self.stream_events.append(dict(
                tokens=int(self.rows),
                choice='grafo iniziale',
                dim=int(self._stream_dx),
                concepts=[int(len(lv['s']['C'])) for lv in self._stream_levels],
                held_out=self._stream_last_cal_nll,
            ))
        finally:
            self.report = old_rep
        return self

    def update_streaming_table(self, X, Y_sem, y_codes, *, discrete_keys=(), cal_table=None,
                               discrete_caps=(65536, 350000, 300000), allow_growth=True, progress=None):
        """Accumulate extensive additive statistics on a new table chunk and grow concepts/residual layers by paired 1-SE."""
        X = np.asarray(X, np.float32)
        Y_sem = np.asarray(Y_sem, np.float32)
        y_codes = np.asarray(y_codes, np.int64)
        if not len(X):
            return self
        cal = cal_table if cal_table is not None else self._stream_cal_cache
        V = self._stream_vocab

        prev_cal_nll = self._stream_eval_cal_nll(cal) if cal is not None else None
        prev_snap = self._stream_snapshot() if prev_cal_nll is not None else None

        self._stream_sync_unigram(y_codes)
        self.rows += int(len(X))

        z_tr = self._stream_std_xy(X, Y_sem)
        g_tr = self._stream_groups[y_codes]
        zc = self._stream_std_xy(cal['X'], cal.get('Y'))
        yc = np.asarray(cal['y'], np.int64)
        gc = self._stream_groups[yc]

        cur_z = z_tr
        cur_pv = np.ones_like(z_tr)
        cur_zc = zc
        pv_c = self._stream_pi[yc].copy()
        pg_c = self._stream_pi_g[gc].copy()
        y_cum_c = np.zeros((len(yc), self._stream_dy), np.float64)

        split_added = 0
        merged_removed = 0
        layer_added = False

        old_rep = self.report
        if progress is not None:
            self.report = progress
        try:
            for li, lv in enumerate(self._stream_levels):
                is_first = (li == 0)
                t_tr, _, _ = self._stream_route_level(lv['s'], cur_z, self._stream_w_train)
                lv['s']['C'] += t_tr.sum(0)
                lv['s']['U'] += t_tr.T @ cur_z
                lv['s']['Q'] += t_tr.T @ (cur_z * cur_z)
                lv['s']['PV'] += t_tr.T @ cur_pv
                lv['Ng'] += self._accum_cat_matrix(t_tr, g_tr, len(lv['s']['C']), self._stream_n_groups)
                if lv['Nv'] is not None:
                    lv['Nv'] += self._accum_cat_matrix(t_tr, y_codes, len(lv['s']['C']), V)
                self._stream_level_plan_drop(lv)

                # Incremental concept morphogenesis on every level: conservative split + reader_cost merge
                if allow_growth and len(cur_z) >= 256:
                    t_cb, _, _ = self._stream_route_level(lv['s'], cur_zc, self._stream_w_obs)
                    _, pvb, _, _ = self._stream_calibrate_level(
                        lv, t_cb, yc, gc, pv_c, pg_c, y_cum_c, is_first=is_first, fast=True
                    )
                    lpb = np.log(np.maximum(pvb, 1e-300))

                    # 1. Data-driven split conserving 100% of accumulated historical sufficient statistics
                    if len(lv['s']['C']) < self._stream_max_k:
                        n_try = min(4, self._stream_max_k - len(lv['s']['C']), len(lv['s']['C']))
                        cand_idx = np.argsort(-lv['s']['C'])[:n_try]
                        hard_tr = np.argmax(t_tr, axis=1)
                        s_cand = {k: v.copy() for k, v in lv['s'].items()}
                        Ng_cand = lv['Ng'].copy()
                        Nv_cand = None if lv['Nv'] is None else lv['Nv'].copy()
                        ex_s = {k: [] for k in s_cand}; ex_Ng = []; ex_Nv = []
                        for ci in cand_idx:
                            rows_ci = np.flatnonzero(hard_tr == ci)
                            if len(rows_ci) < 48:
                                continue
                            z_sub = cur_z[rows_ci]
                            ax = int(np.argmax(z_sub.var(0)))
                            med = float(np.median(z_sub[:, ax]))
                            left = rows_ci[z_sub[:, ax] <= med]
                            right = rows_ci[z_sub[:, ax] > med]
                            if len(left) < 12 or len(right) < 12:
                                continue
                            f_l = len(left) / float(len(left) + len(right)); f_r = 1. - f_l
                            mu_l, mu_r = cur_z[left].mean(0), cur_z[right].mean(0)
                            mu_m = f_l * mu_l + f_r * mu_r
                            c_p = s_cand['C'][ci]; u_p = s_cand['U'][ci].copy()
                            q_p = s_cand['Q'][ci].copy(); pv_p = s_cand['PV'][ci].copy()
                            c_a, c_b = c_p * f_l, c_p * f_r
                            u_a = c_a * (u_p / max(c_p, 1e-12) + (mu_l - mu_m)); u_b = u_p - u_a
                            s_cand['C'][ci] = c_a; s_cand['U'][ci] = u_a
                            s_cand['Q'][ci] = np.maximum(q_p * f_l, u_a * u_a / max(c_a, 1e-12))
                            s_cand['PV'][ci] = pv_p * f_l
                            ex_s['C'].append(c_b); ex_s['U'].append(u_b)
                            ex_s['Q'].append(np.maximum(q_p - s_cand['Q'][ci], u_b * u_b / max(c_b, 1e-12)))
                            ex_s['PV'].append(pv_p * f_r)

                            gl = np.bincount(g_tr[left], minlength=self._stream_n_groups).astype(np.float32)
                            gr = np.bincount(g_tr[right], minlength=self._stream_n_groups).astype(np.float32)
                            rg = (gl + np.float32(2. * f_l)) / (gl + gr + np.float32(2.))
                            ng_p = Ng_cand[ci].copy(); Ng_cand[ci] = ng_p * rg; ex_Ng.append(ng_p - Ng_cand[ci])

                            if Nv_cand is not None:
                                vl = np.bincount(y_codes[left], minlength=V).astype(np.float32)
                                vr = np.bincount(y_codes[right], minlength=V).astype(np.float32)
                                rv = (vl + np.float32(2. * f_l)) / (vl + vr + np.float32(2.))
                                nv_p = Nv_cand[ci].copy(); Nv_cand[ci] = nv_p * rv; ex_Nv.append(nv_p - Nv_cand[ci])

                        if ex_Ng:
                            for key in s_cand:
                                s_cand[key] = np.concatenate([s_cand[key], np.asarray(ex_s[key])])
                            Ng_cand = np.vstack([Ng_cand, np.asarray(ex_Ng)])
                            if Nv_cand is not None:
                                Nv_cand = np.vstack([Nv_cand, np.asarray(ex_Nv)])
                            cand_lv = dict(s=s_cand, Ng=Ng_cand, Nv=Nv_cand, gk=lv['gk'], tk=lv['tk'],
                                           inv_scale=lv['inv_scale'], eta=lv['eta'])
                            t_ca, _, _ = self._stream_route_level(s_cand, cur_zc, self._stream_w_obs)
                            _, pva, _, _ = self._stream_calibrate_level(
                                cand_lv, t_ca, yc, gc, pv_c, pg_c, y_cum_c, is_first=is_first, fast=True
                            )
                            diff = np.log(np.maximum(pva, 1e-300)) - lpb
                            se = float(diff.std(ddof=1) / np.sqrt(max(len(diff) - 1, 1)))
                            if float(diff.mean()) > se:
                                added_now = len(ex_Ng)
                                lv.update(cand_lv)
                                self._stream_level_plan_drop(lv)
                                split_added += added_now
                                lpb = np.log(np.maximum(pva, 1e-300))

                    # 2. Redundancy generalization by reader_cost when two concepts nearly coincide
                    k_cur = len(lv['s']['C'])
                    if k_cur > 4:
                        mu_all = lv['s']['U'] / np.maximum(lv['s']['C'][:, None], 1e-12)
                        nrm = np.maximum(np.linalg.norm(mu_all, axis=1, keepdims=True), 1e-9)
                        cos = (mu_all / nrm) @ (mu_all / nrm).T
                        np.fill_diagonal(cos, -1.)
                        iu, ju = np.where(np.triu(cos > .988, 1))
                        if len(iu):
                            s_m = {k: v.copy() for k, v in lv['s'].items()}
                            Ng_m = lv['Ng'].copy()
                            Nv_m = None if lv['Nv'] is None else lv['Nv'].copy()
                            keep = np.ones(k_cur, bool); used = np.zeros(k_cur, bool); n_m = 0
                            for a, b in zip(iu, ju):
                                a, b = int(a), int(b)
                                if not used[a] and not used[b]:
                                    used[a] = used[b] = True
                                    for key in s_m:
                                        s_m[key][a] += s_m[key][b]
                                    Ng_m[a] += Ng_m[b]
                                    if Nv_m is not None:
                                        Nv_m[a] += Nv_m[b]
                                    keep[b] = False; n_m += 1
                            if n_m > 0 and keep.sum() >= 2:
                                s_m = {k: v[keep] for k, v in s_m.items()}
                                Ng_m = Ng_m[keep]
                                if Nv_m is not None:
                                    Nv_m = Nv_m[keep]
                                m_lv = dict(s=s_m, Ng=Ng_m, Nv=Nv_m, gk=lv['gk'], tk=lv['tk'],
                                            inv_scale=lv['inv_scale'], eta=lv['eta'])
                                t_cm, _, _ = self._stream_route_level(s_m, cur_zc, self._stream_w_obs)
                                _, pvm, _, _ = self._stream_calibrate_level(
                                    m_lv, t_cm, yc, gc, pv_c, pg_c, y_cum_c, is_first=is_first, fast=True
                                )
                                diff_m = np.log(np.maximum(pvm, 1e-300)) - lpb
                                se_m = float(diff_m.std(ddof=1) / np.sqrt(max(len(diff_m) - 1, 1)))
                                if float(diff_m.mean()) >= -.15 * se_m:
                                    lv.update(m_lv)
                                    self._stream_level_plan_drop(lv)
                                    merged_removed += n_m

                t_obs_tr, g_lv, v_lv = self._stream_route_level(lv['s'], cur_z, self._stream_w_obs)
                t_obs_c, _, _ = self._stream_route_level(lv['s'], cur_zc, self._stream_w_obs)
                pv_c, pg_c, y_cum_c = self._stream_level_probs(lv, t_obs_c, yc, gc, pv_c, pg_c, y_cum_c)
                cur_z = cur_z - t_obs_tr @ g_lv
                cur_pv = np.maximum(t_obs_tr @ v_lv, 1e-3)
                cur_zc = cur_zc - t_obs_c @ g_lv

            # 3. Incremental discovery of a deeper residual layer (Level L+1) when residuals still improve out-of-sample NLL
            max_depth = min(int(self.max_levels), self._STREAM_MAX_DEPTH)
            next_try = int(getattr(self, '_stream_next_layer_try', 0))
            if allow_growth and len(self._stream_levels) < max_depth and len(cur_z) >= 512 and self.rows >= next_try:
                _, work_new = self._stream_discover_level(
                    cur_z, cur_pv, y_codes, g_tr, cur_zc, yc, gc, pv_c, pg_c, y_cum_c,
                    is_first=False, bins=min(32, self._stream_max_k // 2),
                    seed=self.seed + len(self._stream_levels) * 17 + int(self.rows % 997),
                )
                cooldown = min(180_000, max(len(cur_z) * 2, 4096))
                if work_new is not None and work_new['k'] > 1:
                    tn_tr, _, _ = self._stream_route_level(work_new['statistics'], cur_z, self._stream_w_train)
                    sn = dict(C=tn_tr.sum(0), U=tn_tr.T @ cur_z, Q=tn_tr.T @ (cur_z * cur_z), PV=tn_tr.T @ cur_pv)
                    Ngn = self._accum_cat_matrix(tn_tr, g_tr, len(sn['C']), self._stream_n_groups)
                    Nvn = self._accum_cat_matrix(tn_tr, y_codes, len(sn['C']), V)
                    lvn = dict(s=sn, Ng=Ngn, Nv=Nvn, gk=4., tk=64., inv_scale=1., eta=.5)
                    tn_c, _, _ = self._stream_route_level(sn, cur_zc, self._stream_w_obs)
                    _, pvn_c, _, _ = self._stream_calibrate_level(
                        lvn, tn_c, yc, gc, pv_c, pg_c, y_cum_c, is_first=False, fast=False
                    )
                    diff_l = np.log(np.maximum(pvn_c, 1e-300)) - np.log(np.maximum(pv_c, 1e-300))
                    se_l = float(diff_l.std(ddof=1) / np.sqrt(max(len(diff_l) - 1, 1)))
                    if float(diff_l.mean()) > se_l + 5e-4:
                        self._stream_levels.append(lvn)
                        layer_added = True
                        self._stream_layer_misses = 0
                        self._stream_next_layer_try = self.rows + cooldown
                    else:
                        misses = int(getattr(self, '_stream_layer_misses', 0)) + 1
                        self._stream_layer_misses = misses
                        self._stream_next_layer_try = self.rows + min(600_000, cooldown * misses)
                else:
                    misses = int(getattr(self, '_stream_layer_misses', 0)) + 1
                    self._stream_layer_misses = misses
                    self._stream_next_layer_try = self.rows + min(600_000, cooldown * misses)

            self._stream_update_discrete_tables(discrete_keys, y_codes, discrete_caps)
            cal_nll = self._stream_calibrate_all(cal)
            if prev_cal_nll is not None and cal_nll > prev_cal_nll + 1e-5:
                self._stream_restore_readout(prev_snap)
                cal_nll = self._stream_calibrate_all(cal)
                layer_added = len(self._stream_levels) > len(prev_snap['levels'])
            self._stream_last_cal_nll = cal_nll
            self._stream_refresh_graph(cal['X'])

            if layer_added or split_added or merged_removed:
                if layer_added:
                    ev = dict(
                        tokens=int(self.rows),
                        choice='strato',
                        layer=len(self._stream_levels),
                        dim=int(self._stream_dx),
                        concepts=[int(len(lv['s']['C'])) for lv in self._stream_levels],
                        reference_nll=prev_cal_nll,
                        held_out=cal_nll,
                    )
                else:
                    parts = []
                    if split_added:
                        parts.append(f'+{split_added} concetti')
                    if merged_removed:
                        parts.append(f'-{merged_removed} fusi')
                    ev = dict(
                        tokens=int(self.rows),
                        choice='concetti' if (split_added and not merged_removed) else ' · '.join(parts),
                        layer=len(self._stream_levels),
                        split_count=split_added,
                        dim=int(self._stream_dx),
                        concepts=[int(len(lv['s']['C'])) for lv in self._stream_levels],
                        reference_nll=prev_cal_nll,
                        held_out=cal_nll,
                    )
                self.stream_events.append(ev)
                self.stream_events = self.stream_events[-24:]
        finally:
            self.report = old_rep
        return self

    def _stream_eval_cal_nll(self, cal):
        p = self.streaming_target_probs(
            cal['X'], cal['y'], discrete_keys=cal.get('discrete_keys') or (), ep_stats=cal.get('ep')
        )
        return float(-np.log(np.maximum(p, 1e-300)).mean())

    @classmethod
    def _stream_blend_graph(cls, p_chain, p_graph, retained):
        """Convex blend that keeps at least ``_STREAM_GRAPH_FLOOR`` of the graph distribution.

        ``retained`` is the share ``prod_i w_i / (m_i + w_i)`` of the graph prior that survives the
        conditional chain. When it falls under the floor the chain is blended with the graph itself:
        the external tables refine the graph instead of replacing it, and every stage remains a convex
        combination of distributions on the simplex.
        """
        floor = float(cls._STREAM_GRAPH_FLOOR)
        if floor <= 0.:
            return p_chain
        lam = np.clip((floor - retained) / np.maximum(1. - retained, 1e-12), 0., 1.)
        return (1. - lam) * p_chain + lam * p_graph

    def streaming_target_probs(self, X, y_codes, *, discrete_keys=(), ep_stats=None):
        """Exact target probabilities along the ConceptModel residual hierarchy + ConditionalReading chain."""
        y_codes = np.asarray(y_codes, np.int64)
        if not len(y_codes):
            return np.zeros(0, np.float64)
        if not getattr(self, '_stream_levels', None):
            return np.full(len(y_codes), 1. / max(getattr(self, '_stream_vocab', 2), 2), np.float64)
        cur_z = self._stream_std_xy(X, None)
        g_codes = self._stream_groups[y_codes]
        pv = self._stream_pi[y_codes].copy()
        pg = self._stream_pi_g[g_codes].copy()
        y_cum = np.zeros((len(y_codes), self._stream_dy), np.float64)
        for lv in self._stream_levels:
            t_obs, g_lv, _ = self._stream_route_cached(lv, cur_z)
            pv, pg, y_cum = self._stream_level_probs(lv, t_obs, y_codes, g_codes, pv, pg, y_cum)
            cur_z = cur_z - t_obs @ g_lv

        graph_p = pv
        retained = np.ones(len(y_codes), np.float64)
        for idx, (tab, kw) in enumerate(zip(self._stream_tables, self._stream_cw)):
            if np.isfinite(kw) and idx < len(discrete_keys) and len(tab.keys):
                m_s, n_s, d_s = tab.lookup(np.asarray(discrete_keys[idx], np.uint64), y_codes)
                w_s = float(kw) * np.maximum(d_s, 1.)
                retained = retained * (w_s / np.maximum(m_s + w_s, 1e-12))
                pv = categorical_reading(n_s, m_s, d_s, pv, kw, np)
        if ep_stats is not None and np.isfinite(self._stream_ep_kappa):
            m_e, n_e, d_e = ep_stats
            w_e = float(self._stream_ep_kappa) * np.maximum(d_e, 1.)
            retained = retained * (w_e / np.maximum(m_e + w_e, 1e-12))
            pv = categorical_reading(n_e, m_e, d_e, pv, self._stream_ep_kappa, np)
        pv = self._stream_blend_graph(pv, graph_p, retained)
        return np.maximum(pv, 1e-300)

    def _stream_full_within_group(self, y_sem_1d, scale):
        if scale <= 0. or self._stream_unit_emb is None:
            return self._stream_group_pu
        logits_1d = self._stream_unit_emb @ (y_sem_1d * float(scale))
        logits_1d += self._stream_group_log_pu
        ls = logits_1d[self._stream_grp_order]
        g_max = np.full(self._stream_n_groups, -np.inf, np.float64)
        g_max[self._stream_grp_nonempty] = np.maximum.reduceat(ls, self._stream_grp_cuts)
        ex = np.exp(logits_1d - g_max[self._stream_groups])
        g_sum = np.zeros(self._stream_n_groups, np.float64)
        g_sum[self._stream_grp_nonempty] = np.add.reduceat(ex[self._stream_grp_order], self._stream_grp_cuts)
        ex /= np.maximum(g_sum[self._stream_groups], 1e-300)
        return ex

    def streaming_distribution(self, x_row, *, discrete_keys=(), ep_followers=None, ep_count=0., ep_distinct=0.,
                               temperature=1., return_walk=False):
        """Full-vocabulary probability distribution at a single streaming row, numerically identical to ``streaming_target_probs``."""
        V = getattr(self, '_stream_vocab', 2)
        if not getattr(self, '_stream_levels', None):
            p = np.full(V, 1. / max(V, 1), np.float64)
            return (p, []) if return_walk else p

        dx = self._stream_dx
        cur_z = self._stream_std_xy(np.asarray(x_row, np.float64).reshape(1, -1), None)
        pv = self._stream_pi.copy()
        pg = self._stream_pi_g.copy()
        y_cum = np.zeros(self._stream_dy, np.float64)
        walk = []

        for place, lv in enumerate(self._stream_levels):
            t_obs, g_lv, _ = self._stream_route_cached(lv, cur_z)
            t1 = t_obs[0]
            plan = self._stream_level_plan(lv)
            y_cum = y_cum + (t1 @ plan['gy_std']) * self._stream_std[dx:]
            y_sem = y_cum + self._stream_mean[dx:]

            Nv = lv['Nv']
            pg = np.maximum(t1 @ plan['Ng_norm'] + float(t1 @ plan['wg_norm']) * pg, 1e-300)

            eta = lv['eta']
            if eta > 0.:
                q_in = self._stream_full_within_group(y_sem, lv['inv_scale'])
                p_cont = np.maximum(pg[self._stream_groups] * q_in, 1e-300)
                p_base = p_cont if eta >= 1. else ((1. - eta) * pv + eta * p_cont)
            else:
                p_base = pv

            if Nv is not None:
                carry = float(t1 @ plan['wv_norm'])
                keep = t1 > t1.max() * 1e-12        # a row dropped here moves a probability by at most t1[k]
                if int(keep.sum()) < len(t1):
                    own = (t1[keep] * plan['inv_denv'][keep]).astype(np.float32) @ Nv[keep]
                else:
                    own = (t1 * plan['inv_denv']).astype(np.float32) @ Nv
                pv = np.maximum(own.astype(np.float64) + carry * p_base, 1e-300)
            else:
                pv = np.maximum(p_base, 1e-300)

            if return_walk:
                walk.append(dict(level=place + 1, t=t1.copy(), dist=pv.copy()))
            cur_z = cur_z - t_obs @ g_lv

        graph_p = pv.copy()
        retained = 1.0
        for idx, (tab, kw) in enumerate(zip(self._stream_tables, self._stream_cw)):
            if np.isfinite(kw) and idx < len(discrete_keys) and len(tab.keys):
                k_val = np.uint64(discrete_keys[idx])
                if k_val != 0:
                    pos = int(tab.find(np.array([k_val], np.uint64))[0])
                    if pos >= 0:
                        t_ids, cnts = tab.followers(pos)
                        w = kw * max(float(tab.D[pos]), 1.)
                        den = float(tab.C[pos]) + w
                        retained *= w / den
                        pv = pv * (w / den)
                        pv[t_ids] += cnts.astype(np.float64) / den

        if ep_followers and ep_count > 0. and np.isfinite(self._stream_ep_kappa):
            w_ep = self._stream_ep_kappa * max(float(ep_distinct), 1.)
            den_ep = float(ep_count) + w_ep
            retained *= w_ep / den_ep
            pv = pv * (w_ep / den_ep)
            f_idx = np.fromiter(ep_followers.keys(), dtype=np.int64, count=len(ep_followers))
            f_cnt = np.fromiter(ep_followers.values(), dtype=np.float64, count=len(ep_followers))
            np.add.at(pv, f_idx, f_cnt / den_ep)

        pv = self._stream_blend_graph(pv, graph_p, retained)
        pv = np.maximum(pv, 1e-300)
        pv /= pv.sum()

        temp = float(temperature or 1.)
        if abs(temp - 1.) > 1e-6:
            lp = np.log(pv) / max(temp, 1e-4)
            lp -= lp.max()
            pv = np.exp(lp)
            pv /= pv.sum()
        return (pv, walk) if return_walk else pv


ConceptMixture = ConceptModel                                   # earlier name
