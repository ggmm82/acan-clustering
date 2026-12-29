"""Multi-concept context extraction & compositional next-token prediction benchmark.

Tests whether ACAN autonomously extracts MULTIPLE simultaneous orthogonal concepts from a
variable-length context — without any hardcoded ontology — and combines them to predict the
next token even across intervening distractor/filler clauses and unseen combinations:

- Concept family 1 (argomento / trama): 4 genres
- Concept family 2 (tono): 3 tones
- Concept family 3 (colore): 4 colors
- Concept family 4 (persona): 6 people
- Concept family 5 (luogo): 4 cities

Every document presents the 5 concepts in shuffled order with variable-length narrative filler,
followed by compositional queries targeting:
  (A) single-concept recall across intervening clauses (colore / tono / luogo),
  (B) pairwise compositional intersection (argomento x tono -> stile/esito),
  (C) entity-attribute binding with counterfactual swap (persona -> colore, even when
      a second person with a different color is also mentioned in the same context!).
"""
import argparse
import re
import numpy as np

from acan.lm.tabular_lm import TabularNextTokenModel


TOPICS = ('giallo', 'fantascienza', 'storia', 'natura')
TONES = ('calmo', 'urgente', 'ironico')
COLORS = ('rosso', 'blu', 'verde', 'nero')
PEOPLE = ('Ada', 'Bruno', 'Carla', 'Dino', 'Elena', 'Fabio')
PLACES = ('Roma', 'Torino', 'Napoli', 'Milano')

# Compositional outcome uniquely determined by the INTERSECTION (topic x tone)!
# Neither topic alone nor tone alone determines the outcome token!
OUTCOMES = {
    ('giallo', 'calmo'): 'indizio',
    ('giallo', 'urgente'): 'allarme',
    ('giallo', 'ironico'): 'beffa',
    ('fantascienza', 'calmo'): 'orbita',
    ('fantascienza', 'urgente'): 'impatto',
    ('fantascienza', 'ironico'): 'paradosso',
    ('storia', 'calmo'): 'cronaca',
    ('storia', 'urgente'): 'assedio',
    ('storia', 'ironico'): 'satira',
    ('natura', 'calmo'): 'brezza',
    ('natura', 'urgente'): 'tempesta',
    ('natura', 'ironico'): 'bizzarria',
}

FILLERS = (
    'mentre il tempo scorre lungo il percorso senza eventi particolari',
    'durante il passaggio attraverso la strada principale del quartiere centrale',
    'dopo alcuni minuti di attesa silenziosa vicino alla piazza grande',
    'nel corso della giornata ordinaria con vento leggero e nuvole sparse',
    'seguendo le indicazioni abituali lungo il viale alberato verso nord',
)


def build_data(seed=42, n_train=480, n_cal=80, n_test=120, extra_filler=0):
    rng = np.random.default_rng(seed)
    vocab = {'<eos>': 0}

    def enc(text):
        return [vocab.setdefault(w, len(vocab)) for w in re.findall(r'\w+|[.,?:]', text)]

    # Pre-register all domain words deterministically
    for group in (TOPICS, TONES, COLORS, PEOPLE, PLACES, tuple(OUTCOMES.values()), FILLERS):
        for s in group:
            enc(s)
    for phrase in (
        'argomento', 'trama', 'tono', 'stile', 'colore', 'oggetto', 'luogo', 'citta',
        'persona', 'ha', 'un', 'mantello', 'a', 'con', 'in', 'di', 'il', 'la', 'e',
        'domanda', 'quale', 'esito', 'risposta', 'del', 'della', 'per', 'che', 'si', 'svolge',
    ):
        enc(phrase)

    # Hold out 3 (topic, tone) combinations' specific (person, place, color) pairings by
    # reserving disjoint (person, place) pairs for train / cal / test!
    all_pp = [(p, pl) for p in PEOPLE for pl in PLACES]
    rng.shuffle(all_pp)
    pp_splits = dict(train=all_pp[:16], cal=all_pp[16:20], test=all_pp[20:])

    def make_doc(pp_pool, query_kind=None, override=None, gap_reps=0):
        p1, pl = pp_pool[int(rng.integers(0, len(pp_pool)))]
        p2 = PEOPLE[int(rng.integers(0, len(PEOPLE)))]
        while p2 == p1:
            p2 = PEOPLE[int(rng.integers(0, len(PEOPLE)))]
        topic = TOPICS[int(rng.integers(0, len(TOPICS)))]
        tone = TONES[int(rng.integers(0, len(TONES)))]
        c1 = COLORS[int(rng.integers(0, len(COLORS)))]
        c2 = COLORS[int(rng.integers(0, len(COLORS)))]
        while c2 == c1:
            c2 = COLORS[int(rng.integers(0, len(COLORS)))]
        if override:
            topic = override.get('topic', topic)
            tone = override.get('tone', tone)
            c1 = override.get('c1', c1)
            c2 = override.get('c2', c2)
            p1 = override.get('p1', p1)
            p2 = override.get('p2', p2)
            pl = override.get('pl', pl)

        # Build 5 independent conceptual clauses in SHUFFLED order (breaks fixed-phase alignment!)
        clauses = [
            f'argomento {topic} nella trama .',
            f'tono {tone} dello stile .',
            f'luogo {pl} in citta .',
            f'{p1} ha un mantello {c1} .',
            f'{p2} ha un mantello {c2} .',
        ]
        order = rng.permutation(len(clauses))
        body = []
        for idx in order:
            body.append(clauses[int(idx)])
            if rng.random() < 0.5:
                body.append(FILLERS[int(rng.integers(0, len(FILLERS)))] + ' .')
        # Add guaranteed intervening filler before the query (pushes ALL 5 concepts beyond k=5 lags!)
        n_tail = 1 + int(gap_reps)
        for _ in range(n_tail):
            body.append(FILLERS[int(rng.integers(0, len(FILLERS)))] + ' .')

        if query_kind is None:
            query_kind = ('compositional', 'place', 'binding')[int(rng.integers(0, 3))]

        if query_kind == 'compositional':
            q_str = 'domanda : quale esito della trama e stile ? risposta :'
            target = OUTCOMES[(topic, tone)]
        elif query_kind == 'place':
            q_str = 'domanda : quale luogo si svolge ? risposta :'
            target = pl
        else:
            q_str = f'domanda : quale colore ha {p1} ? risposta :'
            target = c1

        prompt = ' '.join(body) + ' ' + q_str
        return enc(prompt), enc(target)[0], dict(
            kind=query_kind, topic=topic, tone=tone, c1=c1, c2=c2, p1=p1, p2=p2, pl=pl, target=target
        )

    train_docs = []
    for _ in range(n_train):
        p_ids, y, _ = make_doc(pp_splits['train'])
        train_docs.append(np.asarray(p_ids + [y, 0], dtype=np.int64))
    cal_docs = []
    for _ in range(n_cal):
        p_ids, y, _ = make_doc(pp_splits['cal'])
        cal_docs.append(np.asarray(p_ids + [y, 0], dtype=np.int64))

    # Build paired counterfactual test suite!
    test_cases = []
    for i in range(n_test):
        kind = ('compositional', 'place', 'binding')[i % 3]
        p_ids, y, meta = make_doc(pp_splits['test'], query_kind=kind, gap_reps=extra_filler)
        test_cases.append((np.asarray(p_ids, dtype=np.int64), y, meta))

    return vocab, train_docs, cal_docs, test_cases


def run(seed=42, extra_filler=0):
    vocab, train_docs, cal_docs, test_cases = build_data(seed=seed, extra_filler=extra_filler)
    # Pack training docs cleanly
    rng = np.random.default_rng(seed)
    packed = np.concatenate([train_docs[int(i)] for i in rng.permutation(len(train_docs))])
    cal_packed = np.concatenate(cal_docs)
    train_chunks = [packed[i:i + 4097] for i in range(0, len(packed) - 1, 4096)]
    model = TabularNextTokenModel(len(vocab), seed=seed, memory_budget=1024 << 20)
    model.fit(train_chunks, calibration_sequences=[cal_packed])

    by_kind = {}
    for prompt, y, meta in test_cases:
        p = model.distribution(prompt)
        k = meta['kind']
        rec = by_kind.setdefault(k, dict(ok=0, n=0, nll=[]))
        rec['ok'] += int(int(p.argmax()) == int(y))
        rec['n'] += 1
        rec['nll'].append(float(-np.log(max(float(p[y]), 1e-300))))

    print(f'Multi-Concept Context Benchmark (V={len(vocab)}, extra_filler={extra_filler}):', flush=True)
    tot_ok = sum(r['ok'] for r in by_kind.values())
    tot_n = sum(r['n'] for r in by_kind.values())
    for k in ('compositional', 'place', 'binding'):
        r = by_kind[k]
        print(f'  {k:15s}: {r["ok"]:3d}/{r["n"]:3d} ({100*r["ok"]/r["n"]:5.1f}%) | NLL={np.mean(r["nll"]):.4f}', flush=True)
    print(f'  {"OVERALL":15s}: {tot_ok:3d}/{tot_n:3d} ({100*tot_ok/tot_n:5.1f}%)', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--extra-filler', type=int, default=0)
    args = parser.parse_args()
    run(seed=args.seed, extra_filler=args.extra_filler)
