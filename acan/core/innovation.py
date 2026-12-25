"""Additive moments in the part of a numeric table omitted by its initial projection."""
import numpy as np
from scipy import sparse
from scipy.linalg import solve_triangular


def allocate(projection, classes, budget):
    if projection is None:
        return None
    d, r = projection.shape
    # Reserve room for the sums, their factored reading and the factorization.
    # This is one table for the entire graph, independent of the leaf count.
    if d <= r or 12 * classes * d + 48 * d * d > budget // 4:
        return None
    return dict(count=np.zeros(classes), sums=np.zeros((classes, d)),
                gram=np.zeros((d, d)))


def accumulate(stats, x, y):
    """Sum every known training row once, even across promotions or exchanges."""
    if stats is None or not len(x):
        return
    x = np.asarray(x, np.float32)
    ids, index, counts = np.unique(y, return_inverse=True, return_counts=True)
    incidence = sparse.csr_matrix((np.ones(len(y), np.float32), (index, np.arange(len(y)))),
                                  shape=(len(ids), len(y)))
    stats['sums'][ids] += incidence @ x
    stats['count'][ids] += counts
    stats['gram'] += x.T @ x


def factor(stats, projection):
    """Whiten the remaining directions conditional on the frozen subspace.

    For H = cov(X) + ridge I, return F with F' H F = I and B' H F = 0.
    A category contributes its normalized sum in that space, attenuated by
    the expected squared norm of the sum under independence.
    """
    if stats is None or projection is None:
        return None
    counts, sums = stats['count'], stats['sums']
    n = counts.sum()
    d, r = projection.shape
    if n <= d or d <= r:
        return None
    mean = sums.sum(axis=0, dtype=np.float64) / n
    cov = stats['gram'] / n - np.outer(mean, mean)
    scale = np.trace(cov) / d
    if not np.isfinite(scale) or scale <= 0.:
        return None
    ridge = scale * np.sqrt(d / n)
    try:
        lower = np.linalg.cholesky(cov + ridge * np.eye(d))
    except np.linalg.LinAlgError:
        return None
    q, _ = np.linalg.qr(lower.T @ projection, mode='complete')
    f = solve_triangular(lower.T, q[:, r:])
    noise = np.sum(f * (cov @ f))
    if not np.isfinite(noise) or noise <= 0.:
        return None
    transform = f.astype(np.float32)
    basis = np.empty((len(counts), d - r), np.float32)
    for start in range(0, len(counts), 1024):
        sl = slice(start, start + 1024)
        centered = sums[sl] - counts[sl, None] * mean
        v = centered.astype(np.float32) @ transform
        norm = np.sqrt(np.einsum('ij,ij->i', v, v) + counts[sl] * noise)
        basis[sl] = v / np.maximum(norm[:, None], 1e-30)
    return dict(mean=mean.astype(np.float32), transform=transform, basis=basis)


def coordinates(x, reading):
    r = (np.asarray(x, np.float32) - reading['mean']) @ reading['transform']
    return r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), np.float32(1e-30))
