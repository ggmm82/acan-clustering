"""Paired counterfactuals. Swap only the two values, keep the query fixed."""
import argparse
from itertools import combinations

import numpy as np

from acan.lm.tabular_lm import TabularNextTokenModel


def samples(seed):
    # Every name and colour occurs in training. A pair of people belongs
    # to exactly one split, irrespective of the order of the statements.
    people = list(range(1, 13))
    colours = list(range(13, 17))
    rng = np.random.default_rng(seed)
    groups = list(combinations(people, 2))
    rng.shuffle(groups)
    splits = []
    for group in (groups[:-16], groups[-16:-8], groups[-8:]):
        docs = []
        for a, b in group:
            for c, d in combinations(colours, 2):
                for query in (a, b):
                    for left, right in ((c, d), (d, c)):
                        # "Ada owns a car red . Bob owns a car blue . Which
                        # colour is the car of Ada ? [assistant] Answer is ..."
                        docs.append([a, 17, 18, 19, left, 20, b, 17, 18, 19, right, 20,
                                     21, 22, 23, 24, 19, 25, query, 26, 27, 28, 23,
                                     left if query == a else right, 0])
        splits.append(np.array(docs))
    return splits


def run(seed, repeats):
    train, calibration, test = samples(seed)
    rng = np.random.default_rng(seed)
    train = np.concatenate([rng.permutation(train).ravel() for _ in range(repeats)])
    model = TabularNextTokenModel(29, seed=seed, memory_budget=1024 << 20)
    model.fit([train[i:i+4097] for i in range(0, len(train)-1, 4096)],
              calibration_sequences=[calibration.ravel()])
    prompt, y = test[:, :-2], test[:, -2]
    reversed_prompt = np.hstack((prompt[:, 6:12], prompt[:, :6], prompt[:, 12:]))
    for order, rows in (('original', prompt), ('reversed', reversed_prompt)):
        p = np.stack([model.distribution(row) for row in rows])
        correct = p.argmax(axis=1) == y
        logp = np.log(np.maximum(p[np.arange(len(y)), y], 1e-300))
        opposite = np.log(np.maximum(p[np.arange(len(y)) ^ 1, y], 1e-300))
        print(dict(seed=seed, order=order, questions=len(y), correct=int(correct.sum()),
                   pairs_both_correct=int(correct.reshape(-1, 2).all(1).sum()),
                   nll=float(-logp.mean()), swap_gain=float((logp-opposite).mean())), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--repeats', type=int, default=4)
    args = parser.parse_args()
    run(args.seed, args.repeats)
