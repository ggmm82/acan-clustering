"""Controlled ChatML retrieval. The train and test questions use disjoint templates."""
import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np

from acan.lm.dialogue_data import chat
from acan.lm.probes import chat_prompt
from acan.lm.tabular_lm import TabularNextTokenModel


def run(seed):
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

    train = pack(32)
    # Calibrate on other word orders. Reserve both test templates for evaluation.
    calibration = [np.concatenate([
        encode(chat([('user', t.format(name)), ('assistant', city)])) + [0]
        for t in ['{} dove vive?', 'Where is the home of {}?', 'In quale città vive {} oggi?',
                  'What city is {} from?'] for name, city in pairs] + [
        encode(chat([('user', f'What is the item {i}?'), ('assistant', f'It is object {i}.')])) + [0]
        for i in range(120)])]
    model = TabularNextTokenModel(len(vocabulary), seed=seed, memory_budget=1024 << 20)
    model.fit(train, calibration_sequences=calibration)
    p = np.stack([model.distribution(prefix) for prefix, _ in test])
    y = np.array([target for _, target in test])
    # Permute within language, changing only the name in each prompt.
    losses = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-300))
    wrong = -np.log(np.maximum(p[np.arange(len(y)), np.roll(y, 2)], 1e-300))
    print(dict(seed=seed, rows=sum(len(x)-1 for x in train), correct=int((p.argmax(1) == y).sum()),
               questions=len(y), nll=float(losses.mean()), swapped_nll=float(wrong.mean())))


def evaluate_text(root, seed, chat_ids=None):
    """Fixed splits. A local binary corpus always stays on the operator's machine."""
    def chunks(ids):
        return [ids[i:i+4097] for i in range(0, len(ids)-1, 4096)]

    if chat_ids is None:
        train = (root / 'train.txt').read_text(encoding='utf-8').split()[:250000]
        dictionary = {t: i+2 for i, (t, _) in enumerate(Counter(train).most_common(31998))}

        def encode(words):
            return np.array([dictionary.get(word, 1) for word in words], dtype=np.int64)

        train = encode(train)
        valid = encode((root / 'valid.txt').read_text(encoding='utf-8').split()[:4097])
        test = encode((root / 'test.txt').read_text(encoding='utf-8').split()[:8193])
    else:
        def load(split):
            return np.memmap(root / f'{split}.bin', dtype='<u4', mode='r')

        train, valid, test = load('train')[:500000], load('validation')[:4097], load('test')[:500000]
    if len(valid) < 4097 or len(test) < 8193 or len(train) < (500000 if chat_ids else 250000):
        raise ValueError('Insufficient tokens in a benchmark split')
    model = TabularNextTokenModel(32000, seed=seed, memory_budget=1536 << 20, live_rows=100000)
    model.fit(chunks(train), calibration_sequences=chunks(valid))
    loss = -np.concatenate([model.logp(x) for x in chunks(test[:8193])])
    print(dict(seed=seed, train_tokens=len(train), test_tokens=len(loss), nll=float(loss.mean())))
    if chat_ids is None:
        return
    # ChatML byte BPE with <|im_start|>, a one-token role and a newline.
    user, assistant, newline = chat_ids
    prompts, answers = [], []
    for doc in np.split(test, np.flatnonzero(test == 0) + 1):
        turn = np.flatnonzero(doc == 1)
        if len(turn) != 2 or doc[turn[0]+1:turn[0]+3].tolist() != [user, newline]:
            continue
        start = turn[1] + 3
        if doc[turn[1]+1:start].tolist() != [assistant, newline]:
            continue
        ends = np.flatnonzero(doc[start:] == 2)
        if len(ends) and ends[0]:
            prompts.append(doc[:start])
            answers.append(doc[start:start+min(24, ends[0])])
        if len(prompts) == 256:
            break
    if len(answers) < 2:
        raise ValueError('Check the supplied role and newline IDs')

    def measure(questions):
        scores = [-model.logp(np.r_[q, a], np.arange(len(q), len(q)+len(a)))
                  for q, a in zip(questions, answers)]
        return np.concatenate(scores), np.array([s.mean() for s in scores])

    original, per_answer = measure(prompts)
    swapped, other = measure(prompts[1:] + prompts[:1])
    print(dict(dialogues=len(prompts), tokens=len(original), answer_nll=float(original.mean()),
               swapped_nll=float(swapped.mean()), paired_gain=float(np.mean(other-per_answer))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data', type=Path, help='WikiText-2 train/valid/test.txt or 32k train/validation/test.bin')
    parser.add_argument('--chat-ids', nargs=3, type=int, metavar=('USER', 'ASSISTANT', 'NEWLINE'))
    args = parser.parse_args()
    if args.data:
        evaluate_text(args.data, args.seed, args.chat_ids)
    elif args.chat_ids:
        parser.error('--chat-ids requires --data')
    else:
        run(args.seed)
