"""Reproduce the streaming review benchmarks in separate Linux processes.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 and PYTHONPATH pointing at
the checkout under test. Data are local files only. Use --data for the corpus directory.
"""
import argparse
from collections import Counter
from pathlib import Path
import resource
import time

import numpy as np
from scipy import sparse

from acan.core.concepts import ConceptModel, Encoder


def pressure():
    """Exercise the online review, including the actual sparse merge if accepted.

    This is a stress fixture, not a trained checkpoint. The other levels and
    cross-moments are resident ballast. Only the working geometry is routed.
    """
    rng = np.random.default_rng(42)
    n, k, v = 4_194_304, 1751, 32000
    model = ConceptModel(max_concepts=0, memory_budget=1536 << 20, covariance=False)
    model.encoder = Encoder()
    model.encoder.numeric = list(range(32))
    model.encoder.categorical = []
    model.encoder.width = 0
    model.labels = []
    model.root_p = model.root_g = np.empty(0)
    model.above = None
    x = rng.normal(size=(2 * k, 32))
    rows = (x, np.ones_like(x), np.empty((len(x), 0)))
    stats = model._hard_statistics(np.arange(2 * k) % k, k, rows)
    model.statistics = stats
    model.resolution = np.full(32, 1.e-9)
    model.candidates = []
    y = rng.integers(0, v, n, dtype=np.int32)
    z = rng.integers(0, k, n, dtype=np.int32)
    counts = []
    for width in [1, 2, 5, 11, 24, 54, 113, 238, 500, 986, 1212, k]:
        counts.append(sparse.csr_matrix((np.ones(n, np.float32), (z % width, y)), shape=(width, v)))
    model.outcome = dict(categories=v, counts=counts, cond=None)
    model.levels = [dict(statistics=stats, table=stats.copy(), mass=stats['C'] / stats['C'].sum())]
    moments = np.ones((500, 128, 256), np.float64)
    print('Nonzeros', sum(c.nnz for c in counts), 'moment bytes', moments.nbytes)
    model._review(tuple(a[:128] for a in rows), model._weights(0.))
    assert model.outcome['counts'][-1].sum() == n
    print('Reviewed', n, 'observations. Remaining concepts', model.concepts)


def long_prefix():
    """Check that a large single document is read in bounded pieces."""
    from acan.lm.tabular_lm import TabularNextTokenModel

    rng = np.random.default_rng(42)
    ids = rng.integers(1, 32000, size=300_001)
    model = TabularNextTokenModel(32000, seed=42, memory_budget=1536 << 20)
    enc = model._ensure_causal_encoder([ids])
    n = largest = 0
    for block, y in model._numeric_batches([ids], with_targets=True):
        np.testing.assert_array_equal(y, ids[n + 1:n + len(y) + 1])
        n += len(y)
        largest = max(largest, len(y))
    assert n == len(ids) - 1
    np.testing.assert_array_equal(block[-1], enc.encode(ids, n - 1))
    print('Rows', n, 'columns', enc.width, 'largest batch', largest)


def reading():
    """Exercise the large final reading including the semantic normalization."""
    rng = np.random.default_rng(42)
    n, k, v = 4_194_304, 2013, 32000
    model = ConceptModel(memory_budget=1024 << 20)
    counts = sparse.csr_matrix((np.ones(n, np.float32), (rng.integers(k, size=n), rng.integers(v, size=n))),
                               shape=(k, v))
    mass, distinct = model._count_mass_distinct(counts)
    basis = rng.normal(size=(v, 128)).astype(np.float32)
    head = dict(counts=counts, prior=np.full(v, 1. / v), mass=mass[:, None], distinct=distinct[:, None],
                embeddings=basis, target_sum=counts @ basis, semantic_weight=.75, kappa=8.)
    prob = model._prepare_reading(head)
    weights = rng.dirichlet(np.ones(k), size=16)
    predicted = model._mix_reading(weights, prob)
    np.testing.assert_allclose(predicted.sum(1), 1., atol=1e-6)
    cols = rng.integers(v, size=256)
    np.testing.assert_allclose(predicted[:, cols], weights @ model._reading_columns(prob, cols),
                               rtol=1e-5, atol=1e-9)
    print('Events', n, 'shape', prob.shape, 'tile width', prob.width)


def language(path, characters=False, saturated=False, extra=False):
    """Word-level WikiText-2 or character-level Tiny Shakespeare."""
    from acan.lm.tabular_lm import TabularNextTokenModel

    def words(name, limit):
        return (path / f'{name}.txt').read_text(encoding='utf-8').split()[:limit]

    if characters:
        text = (path / 'shakespeare.txt').read_text(encoding='utf-8')
        train, tune, test = text[:50000], text[50000:54097], text[54097:62290]
        vocab = {c: i + 2 for i, c in enumerate(sorted(set(train)))}
        width = 1024
        model = TabularNextTokenModel(len(vocab) + 2, seed=42, embed_dim=16,
                                      max_concepts=64, refine_rows=1024, chunk_rows=2048)
    else:
        size, rows = (4096, 1_200_000) if saturated else (32000, 450_000)
        train, tune, test = words('train', rows), words('valid', 4097), words('test', 8193)
        if extra:
            test = words('test', 24578)[8193:]
        vocab = {w: i + 2 for i, (w, _) in enumerate(Counter(train).most_common(size - 2))}
        width = 4096
        options = dict(max_concepts=32, refine_rows=4096) if saturated else {}
        model = TabularNextTokenModel(size, seed=42, memory_budget=(1024 if saturated else 1536) << 20,
                                      live_rows=100_000, **options)

    def docs(tokens):
        ids = np.fromiter((vocab.get(w, 1) for w in tokens), np.int64)
        return [ids[i:i+width+1] for i in range(0, len(ids)-1, width)]

    def progress(event):
        if event.get('live_nll') is not None:
            print(event['rows'], event['levels'], event['live_nll'], flush=True)

    valid = docs(tune)
    model.fit(docs(train), calibration_sequences=valid, progress=progress)
    print('Levels', model.concepts(), 'power', model.model.observed_targets['y'].get('routing_power', 1.))
    for label, sequences in [('validation', valid), ('test', docs(test))]:
        losses = -np.concatenate([model.logp(x) for x in sequences])
        print(label, len(losses), 'NLL', losses.mean())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['pressure', 'language', 'characters', 'saturated',
                                         'extra', 'prefix', 'reading'])
    parser.add_argument('--data', type=Path, default=Path('.'))
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    start = time.monotonic()
    try:
        if args.case == 'prefix':
            long_prefix()
        elif args.case == 'reading':
            reading()
        elif args.case == 'pressure':
            pressure()
        else:
            language(args.data, characters=args.case == 'characters', saturated=args.case == 'saturated',
                     extra=args.case == 'extra')
    finally:
        print('Peak RSS MiB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              'seconds', time.monotonic() - start)
