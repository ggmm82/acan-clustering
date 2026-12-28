"""Complementary orthogonal concept perspectives via domain-agnostic R^2 column peeling.

Any wide numeric table (whether a relational dataset or a causal text table) may carry
predictive structure across multiple weakly redundant feature subspaces that a single
low-dimensional routing partition cannot simultaneously resolve.

Given standardized predictor rows ``X`` and target vectors ``Y``, this module iteratively:
1. Measures the nonlinear variance fraction ``R^2_j`` of every remaining column explained
   by the current concept partition.
2. Separates the explained column block via the exact 1-D Otsu variance-minimizing cut,
   peels it out, and deflates ``Y`` by the concept-conditional expectation.
3. Fits a clean predictive subspace and a nested 3-level concept tree (coarse -> mid -> leaf)
   on each remaining complementary block.

During streaming, each perspective accumulates exact additive sparse CSR outcome counts at
leaf resolution and propagates upward in O(nnz) along exact single-parent pointers. During
prediction and tiled validation, each perspective contributes its hierarchical log-likelihood
ratio ``log(p^{(m)}(v | x) / pi_v)`` to the unified convex log-linear Product of Experts,
retained only when accepted by the paired 1-SE held-out rule.
"""
import numpy as np
from scipy import sparse

from acan.concept_algebra import categorical_reading


def _otsu_threshold(values):
    """Exact 1-D Otsu (between-class variance maximizing) split threshold."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    n = len(v)
    if n < 4 or float(v[-1] - v[0]) < 1e-6:
        return float(v.mean()) if n else 0.0
    csum = np.cumsum(v)
    total = float(csum[-1])
    i = np.arange(1, n, dtype=np.float64)
    w0 = i / n
    w1 = 1.0 - w0
    m0 = csum[:-1] / i
    m1 = (total - csum[:-1]) / (n - i)
    scores = w0 * w1 * (m0 - m1) ** 2
    best = int(np.argmax(scores))
    return float(0.5 * (v[best] + v[best + 1]))


def _fast_kmeans(z, k, iters=6, seed=0):
    """Fast tiled float32 k-means in whitened projection space returning (K_alive, r) centroids."""
    n, r = z.shape
    k = max(1, min(int(k), n))
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(n, k, replace=False)
    centroids = np.asarray(z[idx], dtype=np.float32).copy()
    if k == 1:
        centroids[0] = z.mean(axis=0, dtype=np.float64).astype(np.float32)
        return centroids
    tile = 4096
    for _ in range(int(iters)):
        c_norm = 0.5 * np.einsum('ij,ij->i', centroids, centroids)
        owner = np.empty(n, dtype=np.int32)
        for s0 in range(0, n, tile):
            s1 = min(s0 + tile, n)
            owner[s0:s1] = (z[s0:s1] @ centroids.T - c_norm[None, :]).argmax(axis=1)
        inc = sparse.csr_matrix(
            (np.ones(n, dtype=np.float32), (owner, np.arange(n, dtype=np.int32))),
            shape=(k, n),
        )
        cnt = np.bincount(owner, minlength=k).astype(np.float32)
        alive = cnt > 0
        if alive.any():
            centroids[alive] = (inc @ z)[alive] / cnt[alive, None]
    # Drop empty centroids cleanly so every leaf has live support.
    c_norm = 0.5 * np.einsum('ij,ij->i', centroids, centroids)
    owner = np.empty(n, dtype=np.int32)
    for s0 in range(0, n, tile):
        s1 = min(s0 + tile, n)
        owner[s0:s1] = (z[s0:s1] @ centroids.T - c_norm[None, :]).argmax(axis=1)
    cnt = np.bincount(owner, minlength=k)
    keep = cnt > 0
    return centroids[keep] if keep.any() else centroids[:1]


def _nested_tree(z, k_leaf, seed=0):
    """Build a 3-level nested concept tree (coarse -> mid -> leaf) with exact parent pointers.

    Splits top-down inside each parent cell so every leaf has a single deterministic parent
    at each ancestor resolution, enabling O(N) upward count propagation and exact local
    ancestry lookup for sparse inference.
    """
    n, r = z.shape
    k_leaf = max(4, min(int(k_leaf), max(n // 8, 4)))
    k_mid = max(2, min(k_leaf // 4, 256))
    k_coarse = max(2, min(k_mid // 4, 64))
    if k_leaf <= 16:
        c_leaf = _fast_kmeans(z, k_leaf, iters=6, seed=seed)
        return dict(
            centroids=c_leaf.astype(np.float32),
            c_norm=(0.5 * np.einsum('ij,ij->i', c_leaf, c_leaf)).astype(np.float32),
            parents=[],
            widths=[int(len(c_leaf))],
        )

    def _split_within(points, parent_ids, n_parents, target_total, sub_seed):
        counts = np.bincount(parent_ids, minlength=n_parents)
        # Allocate children proportional to parent mass (at least 1 per non-empty parent).
        alive = counts > 0
        n_alive = int(alive.sum())
        target_total = max(n_alive, int(target_total))
        alloc = np.zeros(n_parents, dtype=np.int64)
        alloc[alive] = 1
        extra = target_total - n_alive
        if extra > 0:
            # Cap children per parent to floor(count / 4) so no child starts empty.
            cap = np.maximum(counts // 4, 1)
            room = np.maximum(cap - alloc, 0)
            total_room = int(room.sum())
            if total_room > 0:
                give = min(extra, total_room)
                weights = counts.astype(np.float64) * (room > 0)
                w_sum = float(weights.sum())
                if w_sum > 0.0:
                    raw = weights / w_sum * give
                    add = np.minimum(np.floor(raw).astype(np.int64), room)
                    alloc += add
                    rem = give - int(add.sum())
                    if rem > 0:
                        frac = raw - add
                        frac[alloc >= cap] = -1.0
                        top = np.argsort(frac)[::-1]
                        for pid in top:
                            if rem <= 0 or alloc[pid] >= cap[pid]:
                                break
                            alloc[pid] += 1
                            rem -= 1
        order = np.argsort(parent_ids, kind='stable')
        ps = parent_ids[order]
        cuts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1], True])
        c_list, p_list = [], []
        for ci in range(len(cuts) - 1):
            lo, hi = int(cuts[ci]), int(cuts[ci + 1])
            pid = int(ps[lo])
            k_p = int(alloc[pid])
            if k_p <= 0:
                continue
            sub = points[order[lo:hi]]
            if k_p == 1 or len(sub) <= 2:
                c_sub = sub.mean(axis=0, dtype=np.float64).astype(np.float32)[None, :]
            else:
                c_sub = _fast_kmeans(sub, min(k_p, len(sub)), iters=5, seed=sub_seed + pid)
            c_list.append(c_sub)
            p_list.append(np.full(len(c_sub), pid, dtype=np.int32))
        c_all = np.vstack(c_list).astype(np.float32)
        p_all = np.concatenate(p_list).astype(np.int32)
        return c_all, p_all

    # Level 0: coarse concepts
    c0 = _fast_kmeans(z, k_coarse, iters=6, seed=seed)
    c0_norm = 0.5 * np.einsum('ij,ij->i', c0, c0)
    z0_id = np.empty(n, dtype=np.int32)
    for s0 in range(0, n, 4096):
        s1 = min(s0 + 4096, n)
        z0_id[s0:s1] = (z[s0:s1] @ c0.T - c0_norm[None, :]).argmax(axis=1)

    # Level 1: mid concepts nested in Level 0
    c1, p1_to_0 = _split_within(z, z0_id, len(c0), k_mid, seed + 1009)
    c1_norm = 0.5 * np.einsum('ij,ij->i', c1, c1)
    z1_id = np.empty(n, dtype=np.int32)
    for s0 in range(0, n, 4096):
        s1 = min(s0 + 4096, n)
        z1_id[s0:s1] = (z[s0:s1] @ c1.T - c1_norm[None, :]).argmax(axis=1)

    # Level 2: leaf concepts nested in Level 1, followed by 2 global refinement passes
    # preserving each leaf's dominant Level-1 parent.
    c2, p2_to_1 = _split_within(z, z1_id, len(c1), k_leaf, seed + 2027)
    for _ in range(2):
        c2_norm = 0.5 * np.einsum('ij,ij->i', c2, c2)
        z2_id = np.empty(n, dtype=np.int32)
        for s0 in range(0, n, 4096):
            s1 = min(s0 + 4096, n)
            z2_id[s0:s1] = (z[s0:s1] @ c2.T - c2_norm[None, :]).argmax(axis=1)
        inc = sparse.csr_matrix(
            (np.ones(n, dtype=np.float32), (z2_id, np.arange(n, dtype=np.int32))),
            shape=(len(c2), n),
        )
        cnt = np.bincount(z2_id, minlength=len(c2)).astype(np.float32)
        alive = cnt > 0
        c2[alive] = (inc @ z)[alive] / cnt[alive, None]
    # Re-align each leaf to its empirical modal Level-1 parent and prune any empty leaves.
    c2_norm = 0.5 * np.einsum('ij,ij->i', c2, c2)
    z2_id = np.empty(n, dtype=np.int32)
    for s0 in range(0, n, 4096):
        s1 = min(s0 + 4096, n)
        z2_id[s0:s1] = (z[s0:s1] @ c2.T - c2_norm[None, :]).argmax(axis=1)
    cnt2 = np.bincount(z2_id, minlength=len(c2))
    keep2 = cnt2 > 0
    if not keep2.all() and keep2.any():
        c2 = c2[keep2]
        p2_to_1 = p2_to_1[keep2]
        c2_norm = 0.5 * np.einsum('ij,ij->i', c2, c2)
    # Recompute exact modal parent in Level 1 for every surviving leaf.
    p2_to_1 = (c2 @ c1.T - c1_norm[None, :]).argmax(axis=1).astype(np.int32)
    return dict(
        centroids=c2.astype(np.float32),
        c_norm=c2_norm.astype(np.float32),
        parents=[p1_to_0.astype(np.int32), p2_to_1.astype(np.int32)],
        widths=[int(len(c0)), int(len(c1)), int(len(c2))],
    )


def _predictive_subspace(x_sub, y_rem, r_view):
    """Top predictive directions of ridge regression x_sub -> y_rem."""
    n, d = x_sub.shape
    sxx = (x_sub.T @ x_sub).astype(np.float64)
    sxy = (x_sub.T @ y_rem).astype(np.float64)
    tr_s = max(float(np.trace(sxx)) / max(d, 1), 1.0)
    lam = max(50.0, 0.02 * tr_s)
    wm = np.linalg.solve(sxx + lam * np.eye(d), sxy)
    cz = wm.T @ (sxx / max(n, 1)) @ wm
    cz = 0.5 * (cz + cz.T)
    evals, evecs = np.linalg.eigh(cz)
    r_m = min(int(r_view), d, len(evals))
    order = np.argsort(evals)[::-1][:r_m]
    keep = [int(i) for i in order if evals[i] > 1e-8]
    if len(keep) < 2:
        return None, 0.0
    wp = (wm @ evecs[:, keep]).astype(np.float32)
    return wp, float(evals[keep[0]])


def _partition_r2_and_deflate(x_sub, y_rem, z_w, k_proto, seed):
    """Fit prototype concepts in z_w, return column R^2 on x_sub and nonlinear residual of y_rem."""
    n = len(z_w)
    c_p = _fast_kmeans(z_w, k_proto, iters=5, seed=seed)
    c_norm = 0.5 * np.einsum('ij,ij->i', c_p, c_p)
    zid = np.empty(n, dtype=np.int32)
    for s0 in range(0, n, 4096):
        s1 = min(s0 + 4096, n)
        zid[s0:s1] = (z_w[s0:s1] @ c_p.T - c_norm[None, :]).argmax(axis=1)
    k_c = len(c_p)
    inc = sparse.csr_matrix(
        (np.ones(n, dtype=np.float32), (zid, np.arange(n, dtype=np.int32))),
        shape=(k_c, n),
    )
    cnt = np.maximum(np.bincount(zid, minlength=k_c).astype(np.float32), 1.0)
    mu_x = (inc @ x_sub) / cnt[:, None]
    var_tot = np.maximum(x_sub.var(axis=0, dtype=np.float64), 1e-6)
    res_x = x_sub - mu_x[zid]
    r2 = np.clip(1.0 - res_x.var(axis=0, dtype=np.float64) / var_tot, 0.0, 1.0)
    mu_y = (inc @ y_rem) / cnt[:, None]
    y_next = (y_rem - mu_y[zid]).astype(np.float32)
    return r2, y_next


def discover(x_std, y_emb, primary_proj, *, max_extra=3, r_view=32, k_leaf=1024, k_proto=256, seed=0):
    """Discover up to ``max_extra`` complementary disjoint-column concept perspectives.

    Uses the primary graph's projection to identify which columns are already explained by
    the primary concept partition, peels them off via Otsu's threshold on per-column ``R^2``,
    and iteratively discovers complementary concept perspectives on the remaining columns.
    Returns a list of perspective spec dicts (empty if the table is already low-dimensional
    or fully explained by the primary partition).
    """
    x_std = np.asarray(x_std, dtype=np.float32)
    y_emb = np.asarray(y_emb, dtype=np.float32)
    if x_std.ndim != 2 or y_emb.ndim != 2 or len(x_std) != len(y_emb):
        return []
    n, d = x_std.shape
    if d < 48 or n < 512 or y_emb.shape[1] < 2 or max_extra < 1:
        return []
    if primary_proj is None or primary_proj.get('W') is None:
        return []

    # Step 0: Measure which columns the primary concept partition already explains and peel them.
    w0 = np.asarray(primary_proj['W'], dtype=np.float32)
    m0 = np.asarray(primary_proj['mean'], dtype=np.float32)
    s0 = np.maximum(np.asarray(primary_proj['std'], dtype=np.float32), np.float32(1e-6))
    if w0.shape[0] != d:
        return []
    z0 = (x_std @ w0 - m0) / s0
    r2_0, y_rem = _partition_r2_and_deflate(x_std, y_emb, z0, min(k_proto, max(16, n // 32)), seed)
    tau0 = _otsu_threshold(r2_0)
    explained_0 = r2_0 >= tau0
    # Require genuine bimodal separation: otherwise the primary graph already covers the whole table.
    if (int(explained_0.sum()) < 4 or int((~explained_0).sum()) < 16
            or float(r2_0[explained_0].mean()) < 1.35 * max(float(r2_0[~explained_0].mean()), 1e-4)):
        return []
    rem = np.flatnonzero(~explained_0).astype(np.int32)

    specs = []
    for m_i in range(int(max_extra)):
        if len(rem) < 8:
            break
        x_rem = np.ascontiguousarray(x_std[:, rem])
        wp_init, top_eig = _predictive_subspace(x_rem, y_rem, r_view)
        if wp_init is None or top_eig <= 1e-7:
            break
        zm = x_rem @ wp_init
        zm = (zm - zm.mean(axis=0, dtype=np.float64).astype(np.float32)) / np.maximum(
            zm.std(axis=0, dtype=np.float64).astype(np.float32), np.float32(1e-6)
        )
        r2_m, _ = _partition_r2_and_deflate(x_rem, y_rem, zm, min(k_proto, max(16, n // 32)), seed + 17 * (m_i + 1))
        if m_i == int(max_extra) - 1 or len(rem) <= r_view:
            chosen = np.ones(len(rem), dtype=bool)
        else:
            tau = _otsu_threshold(r2_m)
            chosen = r2_m >= tau
            if (int(chosen.sum()) < 4 or int((~chosen).sum()) < 8
                    or float(r2_m[chosen].mean()) < 1.35 * max(float(r2_m[~chosen].mean()), 1e-4)):
                chosen = np.ones(len(rem), dtype=bool)
        cols_m = rem[chosen].astype(np.int32)
        rem = rem[~chosen]

        # Re-fit a clean, noise-free projection on cols_m alone.
        x_m = np.ascontiguousarray(x_std[:, cols_m])
        wp_c, eig_c = _predictive_subspace(x_m, y_rem, r_view)
        if wp_c is None or eig_c <= 1e-7:
            continue
        zm_c = x_m @ wp_c
        z_mu = zm_c.mean(axis=0, dtype=np.float64).astype(np.float32)
        z_sd = np.maximum(zm_c.std(axis=0, dtype=np.float64).astype(np.float32), np.float32(1e-6))
        zm_w = (zm_c - z_mu) / z_sd
        _, y_rem = _partition_r2_and_deflate(x_m, y_rem, zm_w, min(k_proto, max(16, n // 32)), seed + 97 * (m_i + 1))

        # Build the 3-level nested concept tree in whitened z_m space.
        tree = _nested_tree(zm_w, k_leaf=k_leaf, seed=seed + 313 * (m_i + 1))
        # Embed wp_c into a full-width sparse-zero (D, r) matrix for zero-copy SGEMM projection,
        # while persisting only compact (cols, W) on disk.
        specs.append(dict(
            cols=cols_m,
            W=wp_c.astype(np.float32),
            mean=z_mu,
            std=z_sd,
            centroids=tree['centroids'],
            c_norm=tree['c_norm'],
            parents=tree['parents'],
            widths=tree['widths'],
            d_full=int(d),
        ))
    return specs


def _project_rows(spec, x_std):
    """Project standardized rows x_std (N, D) into whitened perspective coordinates (N, r)."""
    x32 = np.asarray(x_std, dtype=np.float32)
    cols = spec['cols']
    if len(x32) == 1:
        z = x32[0, cols] @ spec['W']
        return ((z - spec['mean']) / spec['std'])[None, :]
    if len(cols) * 10 <= x32.shape[1] * 6:
        z = np.ascontiguousarray(x32[:, cols], dtype=np.float32) @ spec['W']
    else:
        w_full = spec.get('_w_full')
        if w_full is None or w_full.shape[0] != x32.shape[1]:
            w_full = np.zeros((x32.shape[1], spec['W'].shape[1]), dtype=np.float32)
            w_full[cols] = spec['W']
            spec['_w_full'] = w_full
        z = x32 @ w_full
    z -= spec['mean']
    z /= spec['std']
    return z


def route_argmax(spec, x_std):
    """Exact tiled float32 argmax leaf assignment for streaming accumulation."""
    z = _project_rows(spec, x_std)
    centroids = spec['centroids']
    c_norm = spec['c_norm']
    n = len(z)
    out = np.empty(n, dtype=np.int32)
    tile = 4096
    for s0 in range(0, n, tile):
        s1 = min(s0 + tile, n)
        out[s0:s1] = (z[s0:s1] @ centroids.T - c_norm[None, :]).argmax(axis=1)
    return out


def _project_rows_f64(spec, x_std):
    """Exact float64 perspective projection with identical path for N=1 and N>1."""
    x64 = np.asarray(x_std, dtype=np.float64)
    cols = spec['cols']
    w64 = spec.get('_w64')
    if w64 is None:
        w64 = np.ascontiguousarray(spec['W'], dtype=np.float64)
        spec['_w64'] = w64
    mean64 = np.asarray(spec['mean'], dtype=np.float64)
    std64 = np.asarray(spec['std'], dtype=np.float64)
    if len(x64) == 1:
        z = x64[0, cols] @ w64
        return ((z - mean64) / std64)[None, :]
    z = np.ascontiguousarray(x64[:, cols], dtype=np.float64) @ w64
    z -= mean64
    z /= std64
    return z


def route_topk(spec, x_std, temp=0.35, top_k=8):
    """Soft top-k leaf routing returning (indices (N, k), weights (N, k)) in float32."""
    z = _project_rows_f64(spec, x_std)
    c64 = spec.get('_centroids64')
    cn64 = spec.get('_c_norm64')
    if c64 is None or cn64 is None:
        c64 = np.ascontiguousarray(spec['centroids'], dtype=np.float64)
        cn64 = np.asarray(spec['c_norm'], dtype=np.float64)
        spec['_centroids64'] = c64
        spec['_c_norm64'] = cn64
    n, k_all = len(z), len(c64)
    k = min(int(top_k), k_all)
    sc = (z @ c64.T - cn64[None, :]) * float(temp)
    if k >= k_all:
        idx = np.broadcast_to(np.arange(k_all, dtype=np.int32), (n, k_all)).copy()
        top_sc = sc
    else:
        # Deterministic 1e-12 tie-breaker dominates float64 GEMM/GEMV rounding (~1e-15)
        # so near-duplicate centroids never flip top-k membership between bulk and cursor.
        sc_rank = sc - (1e-12 * np.arange(k_all, dtype=np.float64))[None, :]
        idx = np.argpartition(sc_rank, -k, axis=1)[:, -k:].astype(np.int32, copy=False)
        top_sc = sc[np.arange(n)[:, None], idx]
    top_sc = top_sc - top_sc.max(axis=1, keepdims=True)
    wt = np.exp(top_sc)
    wt /= np.maximum(wt.sum(axis=1, keepdims=True), 1e-30)
    return idx, wt.astype(np.float32, copy=False)


def init_counts(specs, categories):
    """Allocate empty additive CSR (or dense for small vocab) count lists per perspective."""
    use_sparse = int(categories) > 256
    out = []
    for spec in specs:
        layers = []
        for width in spec['widths']:
            if use_sparse:
                layers.append(sparse.csr_matrix((int(width), int(categories)), dtype=np.float32))
            else:
                layers.append(np.zeros((int(width), int(categories)), dtype=np.float64))
        out.append(dict(counts=layers))
    return out


def flush_counts(specs, states, owner_chunks, y_all, categories):
    """Consolidate buffered leaf assignments into leaf and ancestor counts in O(N)."""
    if not specs or not states or not len(y_all):
        return
    use_sparse = int(categories) > 256
    ones = np.ones(len(y_all), dtype=np.float32) if use_sparse else None
    for spec, state, chunks in zip(specs, states, owner_chunks):
        if not chunks:
            continue
        own = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        layers = state['counts']
        parents = spec['parents']
        if use_sparse:
            delta = sparse.csr_matrix((ones, (own, y_all)), shape=layers[-1].shape, dtype=np.float32)
            layers[-1] = layers[-1] + delta
            # Propagate upward along exact single-parent pointers in O(nnz_delta).
            cur = delta
            for lv in range(len(layers) - 2, -1, -1):
                p_idx = parents[lv]
                p_map = sparse.csr_matrix(
                    (np.ones(len(p_idx), dtype=np.float32), (p_idx, np.arange(len(p_idx), dtype=np.int32))),
                    shape=(layers[lv].shape[0], len(p_idx)),
                )
                cur = p_map @ cur
                layers[lv] = layers[lv] + cur
        else:
            np.add.at(layers[-1], (own, y_all), 1.0)
            cur_own = own
            for lv in range(len(layers) - 2, -1, -1):
                cur_own = parents[lv][cur_own]
                np.add.at(layers[lv], (cur_own, y_all), 1.0)


def layer_stats(counts_list):
    """Precompute per-row mass and distinct counts for every level of a perspective."""
    stats = []
    for c_mat in counts_list:
        if sparse.issparse(c_mat):
            csr = c_mat if isinstance(c_mat, sparse.csr_matrix) else c_mat.tocsr()
            mass = np.asarray(csr.sum(axis=1), dtype=np.float32).ravel()
            distinct = np.maximum(np.diff(csr.indptr), 1).astype(np.float32)
            stats.append((csr, mass, distinct))
        else:
            arr = np.asarray(c_mat, dtype=np.float64)
            mass = arr.sum(axis=1)
            distinct = np.maximum((arr > 1e-9).sum(axis=1), 1).astype(np.float64)
            stats.append((arr, mass, distinct))
    return stats


def _col_selector(cols):
    """Convert contiguous index ranges to O(1) Python slices for fast sparse column slicing."""
    if cols is None or isinstance(cols, slice):
        return cols
    arr = np.asarray(cols)
    if arr.ndim == 1 and len(arr) > 1 and int(arr[-1]) - int(arr[0]) == len(arr) - 1:
        if arr[1] == arr[0] + 1 and bool(np.all(np.diff(arr) == 1)):
            return slice(int(arr[0]), int(arr[-1]) + 1)
    return arr


def _leaf_rows_on_cols(spec, stats, kappa, prior_cols, act_leaves, cols=None):
    """Exact 3-level hierarchical smoothed probabilities for ``act_leaves`` on ``cols``."""
    n_lv = len(stats)
    parents = spec['parents']
    act = [None] * n_lv
    act[-1] = np.asarray(act_leaves, dtype=np.int32)
    rel_parent = [None] * (n_lv - 1)
    for lv in range(n_lv - 2, -1, -1):
        p_raw = parents[lv][act[lv + 1]]
        uniq, inv = np.unique(p_raw, return_inverse=True)
        act[lv] = uniq.astype(np.int32)
        rel_parent[lv] = inv

    is_sparse = sparse.issparse(stats[-1][0])
    dt = np.float32 if is_sparse else np.float64
    prior_c = np.asarray(prior_cols, dtype=dt)
    n_cols = int(prior_c.shape[0])
    kf = dt(kappa)
    col_sel = _col_selector(cols)
    p_cur = None
    for lv in range(n_lv):
        c_mat, mass, distinct = stats[lv]
        ids = act[lv]
        w = kf * distinct[ids]
        denom = mass[ids] + w
        if lv == 0:
            base = np.broadcast_to(prior_c, (len(ids), n_cols)).astype(dt, copy=True)
        else:
            base = p_cur[rel_parent[lv - 1]].astype(dt, copy=True)
        base *= w[:, None]
        if is_sparse:
            sub = c_mat[ids] if col_sel is None else c_mat[ids][:, col_sel]
            coo = sub.tocoo()
            if coo.nnz:
                base[coo.row, coo.col] += coo.data.astype(dt, copy=False)
        else:
            sub = c_mat[ids] if col_sel is None else c_mat[ids][:, col_sel]
            base += sub.astype(dt, copy=False)
        base /= denom[:, None]
        p_cur = base
    return p_cur


def prepare_tile_reader(spec, head_p, routed):
    """Precompute active ancestry, mixing weights, and CSC-sliced counts once for all vocab tiles."""
    stats = head_p['stats']
    kappa = float(head_p['kappa'])
    idx, wt = routed
    n, k = idx.shape
    uniq_leaves, inv = np.unique(idx, return_inverse=True)
    inv_1d = inv.ravel()
    n_lv = len(stats)
    parents = spec['parents']
    act = [None] * n_lv
    act[-1] = np.asarray(uniq_leaves, dtype=np.int32)
    rel_parent = [None] * (n_lv - 1)
    for lv in range(n_lv - 2, -1, -1):
        p_raw = parents[lv][act[lv + 1]]
        uniq, p_inv = np.unique(p_raw, return_inverse=True)
        act[lv] = uniq.astype(np.int32)
        rel_parent[lv] = p_inv

    is_sparse = sparse.issparse(stats[-1][0])
    dt = np.float32 if is_sparse else np.float64
    kf = dt(kappa)
    levels = []
    for lv in range(n_lv):
        c_mat, mass, distinct = stats[lv]
        ids = act[lv]
        w = (kf * distinct[ids]).astype(dt, copy=False)
        denom = (mass[ids] + w).astype(dt, copy=False)
        inv_denom = (dt(1.0) / np.maximum(denom, dt(1e-30))).astype(dt, copy=False)
        alpha_par = (w * inv_denom).astype(dt, copy=False)
        if is_sparse:
            c_sub = c_mat[ids].astype(dt, copy=True)
            # Pre-scale each sparse CSR row by inv_denom once before converting to CSC.
            row_nnz = np.diff(c_sub.indptr)
            if c_sub.nnz:
                c_sub.data *= np.repeat(inv_denom, row_nnz)
            c_sub = c_sub.tocsc()
        else:
            c_sub = np.asarray(c_mat[ids], dtype=dt) * inv_denom[:, None]
        levels.append((c_sub, alpha_par))
    w_sp = (None if n == 1 else sparse.csr_matrix(
        (wt.ravel().astype(dt, copy=False), (np.repeat(np.arange(n, dtype=np.int32), k), inv_1d)),
        shape=(n, len(uniq_leaves)),
        dtype=dt,
    ))
    return dict(
        n=n, is_sparse=is_sparse, dt=dt, levels=levels,
        rel_parent=rel_parent, w_sp=w_sp, wt0=(wt[0].astype(dt, copy=False) if n == 1 else None),
        inv0=(inv_1d if n == 1 else None),
    )


def read_tile_log_ratio(reader, cols, log_prior_cols, prior_cols, dtype=np.float64):
    """Compute exact log(p^{(m)}(v | x) / pi_v) on a vocabulary tile using a prepared reader."""
    dt = reader['dt']
    is_sparse = reader['is_sparse']
    prior_c = np.asarray(prior_cols, dtype=dt)
    col_sel = _col_selector(cols)
    rel_parent = reader['rel_parent']
    p_cur = None
    for lv, (c_sub, alpha_par) in enumerate(reader['levels']):
        if lv == 0:
            base = np.outer(alpha_par, prior_c).astype(dt, copy=False)
        else:
            base = p_cur[rel_parent[lv - 1]] * alpha_par[:, None]
        if is_sparse:
            sub = c_sub if col_sel is None else c_sub[:, col_sel]
            if sub.nnz:
                col_nnz = np.diff(sub.indptr)
                col_ids = np.repeat(np.arange(sub.shape[1], dtype=np.int32), col_nnz)
                base[sub.indices, col_ids] += sub.data
        else:
            sub = c_sub if col_sel is None else c_sub[:, col_sel]
            base += sub
        p_cur = base
    if reader['n'] == 1:
        probs = (reader['wt0'] @ p_cur[reader['inv0']])[None, :]
    else:
        probs = np.asarray(reader['w_sp'] @ p_cur, dtype=dt)
    if dtype == np.float32:
        p32 = np.asarray(probs, dtype=np.float32)
        np.maximum(p32, np.float32(1e-30), out=p32)
        np.log(p32, out=p32)
        p32 -= np.asarray(log_prior_cols, dtype=np.float32)
        return p32
    with np.errstate(divide='ignore'):
        lr = np.log(np.maximum(probs.astype(np.float64, copy=False), 1e-300))
    lr -= log_prior_cols
    return lr


def mix_on_cols(spec, stats, idx, wt, kappa, prior_cols, cols=None):
    """Mix top-k hierarchical leaf probabilities on column slice ``cols`` -> (N, len(cols))."""
    n, k = idx.shape
    uniq_leaves, inv = np.unique(idx, return_inverse=True)
    inv_1d = inv.ravel()
    rows_p = _leaf_rows_on_cols(spec, stats, kappa, prior_cols, uniq_leaves, cols=cols)
    if n == 1:
        return (wt[0] @ rows_p[inv_1d])[None, :]
    w_sp = sparse.csr_matrix(
        (wt.ravel(), (np.repeat(np.arange(n, dtype=np.int32), k), inv_1d)),
        shape=(n, len(uniq_leaves)),
        dtype=rows_p.dtype,
    )
    return np.asarray(w_sp @ rows_p, dtype=rows_p.dtype)


def calibrate_perspective(spec, counts_list, x_std, y, prior,
                          kappa_grid=(1.0, 4.0, 16.0), temp_grid=(0.25, 0.5, 1.0)):
    """Select (kappa, temp) for one perspective using only observed target columns."""
    stats = layer_stats(counts_list)
    prior_arr = np.asarray(prior, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.int64)
    if len(y) < 8:
        return dict(kappa=4.0, temp=0.35, stats=stats)
    cols, col_inv = np.unique(y, return_inverse=True)
    col_inv = col_inv.ravel()
    prior_cols = prior_arr[cols]
    best_ll, best_pair = -np.inf, (4.0, 0.35)
    n = len(y)
    rows_i = np.arange(n)
    # Pre-slice observed columns once per level so the 3x3 (temp, kappa) grid is O(nnz_obs).
    obs_stats = []
    for c_mat, mass, distinct in stats:
        c_obs = c_mat[:, cols].tocsr() if sparse.issparse(c_mat) else c_mat[:, cols]
        obs_stats.append((c_obs, mass, distinct))
    for temp in temp_grid:
        idx, wt = route_topk(spec, x_std, temp=temp, top_k=8)
        uniq_leaves, inv = np.unique(idx, return_inverse=True)
        w_sp = sparse.csr_matrix(
            (wt.ravel(), (np.repeat(np.arange(n, dtype=np.int32), idx.shape[1]), inv.ravel())),
            shape=(n, len(uniq_leaves)),
            dtype=np.float32,
        )
        for kappa in kappa_grid:
            rows_p = _leaf_rows_on_cols(spec, obs_stats, kappa, prior_cols, uniq_leaves, cols=None)
            probs = np.asarray(w_sp @ rows_p, dtype=np.float64)[rows_i, col_inv]
            ll = float(np.log(np.maximum(probs, 1e-300)).mean())
            if ll > best_ll:
                best_ll = ll
                best_pair = (float(kappa), float(temp))
    return dict(kappa=best_pair[0], temp=best_pair[1], stats=stats)


def tile_log_ratio(spec, head_p, routed, cols, log_prior_cols, prior_cols, dtype=np.float64):
    """Compute log(p^{(m)}(v | x) / pi_v) on column slice ``cols``."""
    idx, wt = routed
    probs = mix_on_cols(spec, head_p['stats'], idx, wt, head_p['kappa'], prior_cols, cols=cols)
    if dtype == np.float32:
        p32 = np.asarray(probs, dtype=np.float32)
        np.maximum(p32, np.float32(1e-30), out=p32)
        np.log(p32, out=p32)
        p32 -= np.asarray(log_prior_cols, dtype=np.float32)
        return p32
    with np.errstate(divide='ignore'):
        lr = np.log(np.maximum(probs.astype(np.float64, copy=False), 1e-300))
    lr -= log_prior_cols
    return lr
