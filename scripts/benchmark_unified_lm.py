"""Reproducible benchmark verifying UnifiedConceptLM growth, concept utilization, and NLL.

Runs two pure-NumPy benchmarks:
  1. Multi-scale contextual language task (local order + long-range topic + repeated entity).
  2. Real Italian technical prose: a snapshot of ``acan/MODEL.md`` frozen in ``scripts/corpus_italiano.txt``
     (85% train / 15% held-out test), so that updating a score in the documentation cannot move the corpus.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np

from acan.lm.unified_concept_lm import UnifiedConceptLM

CORPUS = Path(__file__).resolve().parent / 'corpus_italiano.txt'    # the prose, frozen: see tokenize_italian_repo


def make_multiscale_corpus(n_docs=240, seed=10):
    rng = np.random.default_rng(seed)
    docs = []
    for _ in range(n_docs):
        topic = int(rng.integers(0, 2))
        ent = int(rng.integers(16, 24))
        doc = [1 if topic == 0 else 2, 6, ent, 7]
        for _ in range(5):
            if rng.random() < 0.5:
                doc += [3, 4, 10 if topic == 0 else 11, 8]
            else:
                doc += [4, 3, 12 if topic == 0 else 13, 9]
        doc += [5, ent, 0]
        docs.append(np.array(doc, dtype=np.int64))
    return np.concatenate(docs)


def tokenize_italian_repo(max_vocab=512):
    """Tokens of the Italian technical prose of ``acan/MODEL.md``, frozen in ``corpus_italiano.txt``.

    The benchmark must not read the live documentation: every update of a score inside it would move the
    corpus and the very number being documented. The snapshot is that documentation as it stood before this
    section published its own scores (commit 07fcd04).
    """
    text = CORPUS.read_text(encoding='utf-8')
    # Numeric literals collapse on one placeholder token, so the tables of measured accuracies that
    # the prose carries cannot move the corpus either.
    text = re.sub(r'\d+', '0', text)
    tokens = re.findall(r"[A-Za-zÀ-ÿ0-9_]+|[^\sA-Za-zÀ-ÿ0-9_]", text.lower())
    # Map frequent tokens to 1..max_vocab-1, rare to UNK=max_vocab-1, EOS=0
    vals, counts = np.unique(tokens, return_counts=True)
    order = np.argsort(-counts, kind='stable')[:max_vocab - 2]
    vocab = {str(vals[i]): idx + 1 for idx, i in enumerate(order)}
    unk = max_vocab - 1
    ids = []
    for tok in tokens:
        if tok == '\n':
            continue
        ids.append(vocab.get(tok, unk))
        if tok == '.':
            ids.append(0)
    return np.asarray(ids, dtype=np.int64), max_vocab


def run_benchmark():
    print('=== BENCHMARK 1: Multi-Scale Contextual Language (Order + Topic + Entity) ===')
    train = make_multiscale_corpus(n_docs=200, seed=10)
    val = make_multiscale_corpus(n_docs=60, seed=99)

    t0 = time.monotonic()
    # Baseline A: Lag-1 only (no multi-scale context, fixed concepts)
    m_lag1 = UnifiedConceptLM(vocabulary=24, eos=0, embed_dim=8, lags=1, decays=(),
                              start_concepts=8, max_concepts=8, max_levels=1, use_cache=False, seed=0)
    m_lag1.fit(train, val_ids=val, em_iters=4, growth_rounds=0)
    nll_unigram = float(-np.log(np.maximum(m_lag1.unigram[val], 1e-300)).mean())
    nll_lag1 = float(-m_lag1.logp(val).mean())

    # Unified model: multi-scale context + target-weighted Natural-EM + selective morphogenesis
    m_uni = UnifiedConceptLM(vocabulary=24, eos=0, embed_dim=8, lags=3, decays=(0.5, 0.85, 0.98),
                             start_concepts=4, max_concepts=48, max_levels=3, use_cache=True, seed=0)
    m_uni.fit(train, val_ids=val, em_iters=4, growth_rounds=8, split_batch=4)
    nll_uni_init = m_uni.growth_history[0]['val_nll']
    nll_uni_final = float(-m_uni.logp(val).mean())
    elapsed1 = time.monotonic() - t0

    print(f'  Unigram baseline NLL       : {nll_unigram:.4f} (PPL={np.exp(nll_unigram):.2f})')
    print(f'  Lag-1 only (K=8) NLL       : {nll_lag1:.4f} (PPL={np.exp(nll_lag1):.2f})')
    print(f'  Unified init (K=4) NLL     : {nll_uni_init:.4f} (PPL={np.exp(nll_uni_init):.2f})')
    print(f'  Unified grown ({m_uni.concepts()}) NLL: {nll_uni_final:.4f} (PPL={np.exp(nll_uni_final):.2f}) [{elapsed1:.2f}s]')
    print(f'  Diagnostics                : {m_uni.diagnostics()}')

    print('\n=== BENCHMARK 2: Real Italian Technical Prose (acan/MODEL.md snapshot, 85/15 split) ===')
    ids, vocab_size = tokenize_italian_repo(max_vocab=512)
    cut = int(len(ids) * 0.85)
    tr_it, va_it = ids[:cut], ids[cut:]
    t1 = time.monotonic()
    m_it = UnifiedConceptLM(vocabulary=vocab_size, eos=0, embed_dim=12, lags=3, decays=(0.5, 0.85, 0.98),
                            start_concepts=8, max_concepts=64, max_levels=3, use_cache=True, seed=0)
    m_it.fit(tr_it, val_ids=va_it, em_iters=4, growth_rounds=8, split_batch=4)
    nll_it_uni = float(-np.log(np.maximum(m_it.unigram[va_it], 1e-300)).mean())
    nll_it_init = m_it.growth_history[0]['val_nll']
    nll_it_final = float(-m_it.logp(va_it).mean())
    elapsed2 = time.monotonic() - t1

    print(f'  Tokens: train={len(tr_it)}, held-out={len(va_it)}, vocab={vocab_size}')
    print(f'  Unigram baseline NLL       : {nll_it_uni:.4f} (PPL={np.exp(nll_it_uni):.2f})')
    print(f'  Unified init (K=8) NLL     : {nll_it_init:.4f} (PPL={np.exp(nll_it_init):.2f})')
    print(f'  Unified grown ({m_it.concepts()}) NLL: {nll_it_final:.4f} (PPL={np.exp(nll_it_final):.2f}) [{elapsed2:.2f}s]')
    print(f'  Growth events              : {len(m_it.growth_history) - 1} accepted')
    print(f'  Diagnostics                : {m_it.diagnostics()}')


if __name__ == '__main__':
    run_benchmark()
