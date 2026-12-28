"""Fit once, freeze calibration, score consecutive disjoint test blocks.

Use train.txt, valid.txt and test.txt with whitespace-delimited tokens, or
train.bin, validation.bin and test.bin of little-endian uint32 category IDs
(EOS = 0). No training text is needed for scoring after export.
"""
import argparse
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np

from acan.lm.tabular_lm import TabularNextTokenModel


def read_splits(directory, binary, vocabulary, train_size, blocks):
    sizes = [train_size, 4097, 8193 * blocks]
    if binary:
        splits = [np.memmap(directory / (name + '.bin'), '<u4', 'r')[:size]
                  for name, size in zip(('train', 'validation', 'test'), sizes)]
    else:
        def words(name, size):
            with (directory / (name + '.txt')).open(encoding='utf-8') as stream:
                yield from islice((w for line in stream for w in line.split()), size)

        counts = Counter(words('train', train_size))
        codes = {word: i + 2 for i, (word, _) in enumerate(counts.most_common(vocabulary - 2))}
        splits = [np.fromiter((codes.get(w, 1) for w in words(name, size)), np.int64)
                  for name, size in zip(('train', 'valid', 'test'), sizes)]
    if any(len(part) < size for part, size in zip(splits, sizes)):
        raise ValueError('Partizione troppo corta per il confronto richiesto.')
    return splits


def pieces(ids):
    for i in range(0, len(ids) - 1, 4096):
        yield ids[i:i + 4097]


def run(args):
    train, calibration, test = read_splits(args.directory, args.binary, args.vocabulary,
                                           args.train_size, args.blocks)
    model = TabularNextTokenModel(args.vocabulary, seed=args.seed, memory_budget=1536 << 20,
                                 live_rows=100000)
    model.fit(lambda: pieces(train), calibration_sequences=list(pieces(calibration)))
    head = model.model.observed_targets['y']
    print(dict(levels=head.get('evidence'), roles=(head.get('discriminative') or {}).get('role_weights')),
          flush=True)
    for i in range(args.blocks):
        block = test[i * 8193:(i + 1) * 8193]
        losses = -np.concatenate([model.logp(doc) for doc in pieces(block)])
        print(dict(block=i + 1, rows=len(losses), nll=float(losses.mean())), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--binary', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--vocabulary', type=int, default=32000)
    parser.add_argument('--train-size', type=int, default=250000)
    parser.add_argument('--blocks', type=int, default=2)
    run(parser.parse_args())
