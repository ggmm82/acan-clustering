"""Specific concepts of a table from one pass over its rows: the dyadic blocks of the language layer.

The rows are read once, in blocks of ``bins`` rows in which every row is a concept of its own. Two
equal blocks become one block of twice the rows: their concepts are added together, pair by pair
where the reader loses least (reader_cost, acan/concept_algebra.py, with the tabular radius of
ConceptModel), until ``bins`` remain. The same structure and the same rule read the context of
the language model (acan/lm/graph_scan.py); a table has no age, so what is read is only the top:
the concepts of the blocks that are left, at most ``bins`` for every power of two in the number of
rows. They are sums over every row of the table, and they are where the generalization of
ConceptModel starts. Memory is one chunk of rows and the blocks left; time is linear in the rows.
"""
import numpy as np

from acan.concept_algebra import reader_cost

CONSTANT = 1e-6                                                 # as in ConceptModel: dispersion below which an attribute is constant

KEYS = ('C', 'Cm', 'U', 'Q', 'N', 'PV', 'PP', 'PG')


def rows_as_concepts(model, data):
    x, mask, onehot = data[:3]
    n = len(x)
    s = dict(C=np.ones(n), Cm=mask.copy(), U=x.copy(), Q=x*x, N=onehot.copy())
    if len(data) > 3:
        scale, frequency, impurity = data[3:]
        s.update(PV=mask*scale, PP=np.array(frequency), PG=np.array(impurity))
    else:
        s.update(PV=mask.copy(), PP=np.broadcast_to(model.root_p, onehot.shape).copy(), PG=np.broadcast_to(model.root_g, (n, len(model.root_g))).copy())
    return s


class Radius:
    """The radius of ConceptModel for sums of concepts, written out on the arrays (the same numbers, less work)."""

    def __init__(self, model):
        encoder = model.encoder
        proj = getattr(model, 'projection', None)
        if proj is not None:
            n_proj = int(proj['W'].shape[1])
            self.numeric = np.arange(n_proj, dtype=int)
            self.blocks = [encoder.block(name) for name in encoder.categorical]
            self.starts = np.array([block.start for block in self.blocks], int)
            self.categorical = np.arange(len(encoder.categorical), dtype=int)
            self.count = max(n_proj + len(encoder.categorical), 1)
            return
        read = np.array([name in model.labels for name in encoder.numeric+encoder.categorical], bool)
        recognized = ~read if (~read).any() else np.ones_like(read)
        numeric = len(encoder.numeric)
        self.numeric = np.flatnonzero(recognized[:numeric])
        self.blocks = [encoder.block(name) for name in encoder.categorical]
        self.starts = np.array([block.start for block in self.blocks], int)
        self.categorical = np.flatnonzero(recognized[numeric:])
        self.count = int(recognized.sum())

    def __call__(self, s, other=None):
        """Radius of every concept of ``s``, or of every concept of ``s`` added to ``other`` (broadcast)."""
        take = (lambda key: s[key]) if other is None else (lambda key: s[key]+other[key])
        total = 0.
        if len(self.numeric):
            members = take('Cm')[..., self.numeric]
            safe = np.maximum(members, 1e-12)
            variance = np.maximum(take('Q')[..., self.numeric]/safe-(take('U')[..., self.numeric]/safe)**2, 0)
            prior = np.maximum(np.where(members > 1e-9, take('PV')[..., self.numeric]/safe, 1.), 1e-9)
            total = np.where(prior > CONSTANT, variance/np.maximum(prior, CONSTANT), 1.).sum(-1)
        if len(self.categorical):
            counts = take('N')
            size = np.maximum(np.add.reduceat(counts, self.starts, axis=-1), 1e-12)
            gini = 1-np.add.reduceat(counts*counts, self.starts, axis=-1)/(size*size)
            base = take('PG')/np.maximum(take('C'), 1e-12)[..., None]
            ratio = np.where(base > CONSTANT, gini/np.maximum(base, CONSTANT), 1.)
            total = total+ratio[..., self.categorical].sum(-1)
        return np.sqrt(total/self.count)


def aggregate(model, s, bins, radius=None):
    """s: statistics (blocks, m, ...). Adds together, in every block, the pair the reader loses least on, until ``bins`` remain.

    Reads received are the mass, as for the rows of a table. After a pair is added together only
    the costs of the new concept change. The steps are m - bins, for all the blocks at once.
    """
    radius = radius or Radius(model)
    blocks, m = s['C'].shape
    s = {key: value.copy() for key, value in s.items()}
    rows = np.arange(blocks)
    own = radius(s)                                              # (blocks, m)
    cost = np.empty((blocks, m, m))
    for a in range(m-1):                                         # the first costs: every pair once
        one = {key: value[:, a:a+1] for key, value in s.items()}
        rest = {key: value[:, a+1:] for key, value in s.items()}
        cost[:, a, a+1:] = cost[:, a+1:, a] = reader_cost(one['C'], own[:, a:a+1], rest['C'], own[:, a+1:], radius(rest, one))
    cost[:, np.arange(m), np.arange(m)] = np.inf
    dead = np.zeros((blocks, m), bool)
    for _ in range(m-bins):
        flat = cost.reshape(blocks, -1).argmin(1)
        first, second = np.minimum(flat//m, flat % m), np.maximum(flat//m, flat % m)
        for value in s.values():
            value[rows, first] += value[rows, second]
            value[rows, second] = 0
        dead[rows, second] = True
        one = {key: value[rows, first][:, None] for key, value in s.items()}
        alone = radius(one)
        own[rows, first] = alone[:, 0]
        fresh = reader_cost(one['C'], alone, s['C'], own, radius(s, one))
        fresh[dead] = np.inf
        fresh[rows, first] = np.inf
        cost[rows, first] = fresh
        cost[rows, :, first] = fresh
        cost[rows, second] = np.inf
        cost[rows, :, second] = np.inf
    keep = np.argsort(dead, axis=1, kind='stable')[:, :bins]      # the concepts that remain, in order
    return {key: np.take_along_axis(value, keep.reshape(blocks, bins, *([1]*(value.ndim-2))), 1) for key, value in s.items()}


class Scan:
    """The blocks of a table read a chunk at a time: a binary counter of blocks and the rows not yet in one."""

    def __init__(self, model, bins, chunk=4096):
        self.model, self.bins, self.chunk, self.radius = model, bins, chunk, Radius(model)
        self.counter, self.pending, self.rows = [], None, 0

    def _carry(self, level, node):
        """A block (bins, ...) of bins * 2^level rows enters the counter; equal blocks are generalized."""
        while level < len(self.counter) and self.counter[level] is not None:
            node = self._join(self.counter[level], node)
            self.counter[level] = None
            level += 1
        self.counter.extend([None]*(level+1-len(self.counter)))
        self.counter[level] = node

    def _join(self, older, node):
        both = {key: np.concatenate((older[key], node[key]))[None] for key in KEYS}
        return {key: value[0] for key, value in aggregate(self.model, both, self.bins, self.radius).items()}

    def push(self, data, frequencies=None):
        """Rows of the table, already encoded: every one is read once."""
        s = rows_as_concepts(self.model, data)
        if frequencies is not None:
            for key, value in s.items():
                s[key] = value * frequencies.reshape((-1,) + (1,) * (value.ndim - 1))
        if self.pending is not None:
            s = {key: np.concatenate((self.pending[key], s[key])) for key in KEYS}
        self.rows += len(data[0])
        blocks = len(s['C'])//self.bins
        self.pending = {key: value[blocks*self.bins:] for key, value in s.items()}
        node = {key: value[:blocks*self.bins].reshape(blocks, self.bins, *value.shape[1:]) for key, value in s.items()}
        level = 0
        while node['C'].shape[0]:
            if node['C'].shape[0] % 2:                           # the odd block is a digit of the binary counter
                self._carry(level, {key: value[-1] for key, value in node.items()})
                node = {key: value[:-1] for key, value in node.items()}
                if not node['C'].shape[0]:
                    break
            paired = {key: value.reshape(value.shape[0]//2, 2*value.shape[1], *value.shape[2:]) for key, value in node.items()}
            parts = [aggregate(self.model, {key: value[start:start+self.chunk] for key, value in paired.items()}, self.bins, self.radius)
                     for start in range(0, paired['C'].shape[0], self.chunk)]
            node = {key: np.concatenate([part[key] for part in parts]) for key in KEYS}
            level += 1
        return self

    def absorb(self, other):
        """The blocks of another part of the table, read elsewhere, join this counter (sums are additive)."""
        self.rows += other.rows
        for level, node in enumerate(other.counter):
            if node is not None:
                self._carry(level, node)
        if other.pending is not None and len(other.pending['C']):
            waiting = other.pending if self.pending is None else {key: np.concatenate((self.pending[key], other.pending[key])) for key in KEYS}
            blocks = len(waiting['C'])//self.bins
            for block in range(blocks):
                self._carry(0, {key: value[block*self.bins:(block+1)*self.bins] for key, value in waiting.items()})
            self.pending = {key: value[blocks*self.bins:] for key, value in waiting.items()}
        return self

    def save(self):
        # The counter as plain arrays, to go on scanning from where it stopped.
        out = {'rows': np.array(float(self.rows)), 'levels': np.array(len(self.counter))}
        for level, node in enumerate(self.counter):
            if node is not None:
                for key, value in node.items():
                    out[f'level{level}.{key}'] = np.asarray(value)
        if self.pending is not None:
            for key, value in self.pending.items():
                out[f'pending.{key}'] = np.asarray(value)
        return out

    def load(self, state):
        # The blocks saved by ``save``: the counter and the rows still filling no block.
        self.counter = [None]*int(state.get('levels', 0))
        self.pending = None
        for name, value in state.items():
            if name.startswith('level') and '.' in name:
                head, key = name.split('.', 1)
                level = int(head[len('level'):])
                if self.counter[level] is None:
                    self.counter[level] = {}
                self.counter[level][key] = np.asarray(value)
            elif name.startswith('pending.'):
                self.pending = {} if self.pending is None else self.pending
                self.pending[name.split('.', 1)[1]] = np.asarray(value)
        self.rows = int(float(state.get('rows', 0)))
        return self

    def concepts(self):
        """How many concepts the counter holds now."""
        return int(sum(len(node['C']) for node in self.counter if node is not None)+(len(self.pending['C']) if self.pending is not None else 0))

    def result(self):
        """The concepts left: those of the blocks of the counter and the rows that fill no block."""
        parts = [node for node in self.counter if node is not None]+([self.pending] if self.pending is not None else [])
        out = {key: np.concatenate([part[key] for part in parts]) for key in KEYS}
        alive = out['C'] > 0
        return {key: value[alive] for key, value in out.items()}


def scan(model, data, bins, order=None, chunk=4096):
    """One pass over rows held in memory, in the given order. Returns the concepts left."""
    if order is not None:
        data = tuple(part[order] for part in data)
    return Scan(model, bins, chunk).push(data).result()


def scan_part(arguments):
    """One chunk of a table read in another process: its blocks, to be absorbed by the counter of the whole."""
    model, bins, frame = arguments
    part = Scan(model, bins).push(model.encoder.transform(frame))
    part.model = part.radius = None                              # only the sums travel back
    return part


def huygens_pair_costs(C, U_rec, Q_rec, PV_rec):
    """2D BLAS reader_cost over all concept pairs (m x m) via Huygens-Steiner variance decomposition."""
    n_rec = max(U_rec.shape[1], 1)
    safe = np.maximum(C[:, None], 1e-12)
    mu = U_rec / safe
    scatter = np.maximum(Q_rec - C[:, None] * (mu * mu), 0.0)
    pr = np.maximum(PV_rec / safe, 1e-9)
    active = pr > CONSTANT
    inv_pr = np.where(active, 1.0 / np.maximum(pr, CONSTANT), 0.0)
    own_rad = np.sqrt(((scatter / safe) * inv_pr).sum(axis=1) / n_rec + (~active).sum(axis=1) / n_rec)

    mean_pr = np.maximum(PV_rec.sum(axis=0) / max(float(C.sum()), 1e-12), 1e-9)
    act_m = mean_pr > CONSTANT
    inv_sqrt = np.where(act_m, 1.0 / np.sqrt(np.maximum(mean_pr, CONSTANT)), 0.0)
    c_const = float((~act_m).sum())
    sc_scaled = (scatter * (inv_sqrt * inv_sqrt)[None, :]).sum(axis=1)
    mu_scaled = mu * inv_sqrt[None, :]
    mu_norm2 = (mu_scaled * mu_scaled).sum(axis=1)
    dist2 = np.maximum(mu_norm2[:, None] + mu_norm2[None, :] - 2.0 * (mu_scaled @ mu_scaled.T), 0.0)
    c_sum = np.maximum(C[:, None] + C[None, :], 1e-12)
    reduced = (C[:, None] * C[None, :]) / c_sum
    rad_ab = np.sqrt(np.maximum(((sc_scaled[:, None] + sc_scaled[None, :] + reduced * dist2) / c_sum + c_const) / n_rec, 0.0))
    cost = reader_cost(C[:, None], own_rad[:, None], C[None, :], own_rad[None, :], rad_ab)
    np.fill_diagonal(cost, np.inf)
    return cost


def scan_numeric_matrix(x, pv, rec_mask, bins=48, max_rows=12288, seed=0):
    """Dyadic binary-counter scan over numeric rows using exact Huygens-Steiner reader_cost merges."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))[:min(len(x), max_rows)] if len(x) > max_rows else rng.permutation(len(x))
    xs = np.asarray(x[idx], np.float64)
    pvs = np.asarray(pv[idx], np.float64) if pv.ndim == 2 else np.broadcast_to(pv, xs.shape).copy()
    rec = np.flatnonzero(rec_mask)

    def reduce_block(C, U, Q, PV, target):
        C, U, Q, PV = C.copy(), U.copy(), Q.copy(), PV.copy()
        while len(C) > target:
            m = len(C)
            cost = huygens_pair_costs(C, U[:, rec], Q[:, rec], PV[:, rec])
            iu, ju = np.triu_indices(m, 1)
            ord_p = np.argsort(cost[iu, ju])
            n_merge = min(m - target, max(1, (m - target + 1) // 2))
            used = np.zeros(m, bool)
            keep = np.ones(m, bool)
            cnt = 0
            for p_i in ord_p:
                a, b = int(iu[p_i]), int(ju[p_i])
                if not used[a] and not used[b]:
                    used[a] = used[b] = True
                    C[a] += C[b]
                    U[a] += U[b]
                    Q[a] += Q[b]
                    PV[a] += PV[b]
                    keep[b] = False
                    cnt += 1
                    if cnt >= n_merge:
                        break
            C, U, Q, PV = C[keep], U[keep], Q[keep], PV[keep]
        return C, U, Q, PV

    counter = []
    step_sz = max(2, bins * 2)
    for st in range(0, len(xs), step_sz):
        xb, pvb = xs[st:st + step_sz], pvs[st:st + step_sz]
        node = reduce_block(np.ones(len(xb)), xb, xb * xb, pvb, min(bins, len(xb)))
        lvl = 0
        while lvl < len(counter) and counter[lvl] is not None:
            o = counter[lvl]
            counter[lvl] = None
            node = reduce_block(
                np.concatenate([o[0], node[0]]),
                np.concatenate([o[1], node[1]]),
                np.concatenate([o[2], node[2]]),
                np.concatenate([o[3], node[3]]),
                bins,
            )
            lvl += 1
        if lvl >= len(counter):
            counter.extend([None] * (lvl + 1 - len(counter)))
        counter[lvl] = node
    parts = [n for n in counter if n is not None]
    if not parts:
        d = x.shape[1]
        return dict(C=np.ones(1), U=np.zeros((1, d)), Q=np.ones((1, d)), PV=np.ones((1, d)))
    C = np.concatenate([p[0] for p in parts])
    U = np.concatenate([p[1] for p in parts])
    Q = np.concatenate([p[2] for p in parts])
    PV = np.concatenate([p[3] for p in parts])
    if len(C) > bins * 2:
        C, U, Q, PV = reduce_block(C, U, Q, PV, bins * 2)
    return dict(C=C, U=U, Q=Q, PV=PV)

