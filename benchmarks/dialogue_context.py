"""Controlled ChatML retrieval. The train and test questions use disjoint templates."""
import argparse
import re

import numpy as np

from acan.lm.dialogue_data import chat
from acan.lm.probes import chat_prompt
from acan.lm.tabular_lm import TabularNextTokenModel


def run(seed, decode_words=False):
    rng = np.random.default_rng(seed)
    vocabulary = {'<|endoftext|>': 0}

    def encode(text):
        pieces = re.findall(r'<\|\w+\|>|\w+|[^\w ]', text)
        return [vocabulary.setdefault(piece, len(vocabulary)) for piece in pieces]

    names = 'Ada Berto Carla Dino Elena Fabio Gina Hugo Irma John Katia Leo Mario Nora Omar Pia Quentin Rosa Sam Tina'.split()
    cities = 'Roma London Bari Chicago Parma Seattle Madrid Mosca Lima Dublino Torino Berlin Verona Napoli Paris Firenze Siena Lisbon Prato Pisa'.split()
    templates = ['Dove abita {}?', 'In quale città vive {}?', 'Dove vive {}?', 'Where does {} live?',
                 'Which city is home to {}?', 'What is the home city of {}?']
    held = ['In quale città abita {}?', 'Which city does {} live in?']
    pairs = list(zip(names, rng.permutation(cities)))
    rows = [encode(chat([('user', t.format(name)), ('assistant', city)])) + [0]
            for t in templates for name, city in pairs]
    test = [(encode(chat_prompt(held[i % 2].format(name))), encode(city)[0])
            for i, (name, city) in enumerate(pairs)]
    # Include unrelated dialogues and pack documents separated by EOS.
    noise = [encode(chat([('user', f'What is item {i}?'), ('assistant', f'It is object {i}.')])) + [0]
             for i in range(120)]

    def pack(repeats):
        ids = np.concatenate([r for _ in range(repeats) for r in rng.permutation(
            np.asarray(rows + noise, dtype=object))]).astype(np.int64)
        return [ids[i:i+4097] for i in range(0, len(ids)-1, 4096)]

    train = pack(8)
    # Calibrate on other word orders. Reserve both test templates for evaluation.
    calibration = [np.concatenate([
        encode(chat([('user', t.format(name)), ('assistant', city)])) + [0]
        for t in ['{} dove vive?', 'Where is the home of {}?', 'In quale città vive {} oggi?',
                  'What city is {} from?'] for name, city in pairs] + [
        encode(chat([('user', f'What is the item {i}?'), ('assistant', f'It is object {i}.')])) + [0]
        for i in range(120)])]
    words = list(vocabulary)

    def decode(ids):
        return ' '.join(words[i] for i in ids)

    model = TabularNextTokenModel(len(vocabulary), seed=seed, memory_budget=1024 << 20,
                                 decode=decode if decode_words else None)
    model.fit(train, calibration_sequences=calibration)
    y = np.array([target for _, target in test])
    # Keep the query fixed, insert the same neutral, known tokens between
    # the question mark and the closing turn. The two roles remain intact.
    filler = np.random.default_rng(seed).choice(
        [vocabulary[word] for word in ('the','of','is','In','quale')], size=512)
    for distance in [0, 8, 24, 64, 512]:
        p = np.stack([model.distribution(np.r_[prefix[:-5], filler[:distance], prefix[-5:]].astype(np.int64))
                      for prefix, _ in test])
        nll = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-300))
        swap = -np.log(np.maximum(p[np.arange(len(y)), np.roll(y, 2)], 1e-300))
        print(dict(seed=seed, gap=distance, questions=len(y), correct=int((p.argmax(1) == y).sum()),
                   nll=float(nll.mean()), swap_gain=float((swap - nll).mean())), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--decode-words', action='store_true', help='Supply a display decoder as in the training queue')
    args = parser.parse_args()
    run(args.seed, args.decode_words)
