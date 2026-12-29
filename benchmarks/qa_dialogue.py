"""Held-out Italian & English ChatML QA benchmark with unseen phrasings and verbatim answer inspection.

Evaluates whether a language model actually reads the user question across the
``<|im_end|>\\n<|im_start|>assistant\\n`` turn boundary (beyond local 5-token lags)
and generates coherent, factually grounded answers rather than off-topic continuations.
"""
import argparse
import math
import re

import numpy as np

from acan.lm.dialogue_data import chat
from acan.lm.probes import chat_prompt
from acan.lm.tabular_lm import TabularNextTokenModel


# (keyword_expected, train_questions, held_out_question, answer)
QA_TOPICS = [
    ('Parigi', [
        'Qual è la capitale della Francia?',
        'Dimmi il nome della capitale francese.',
        'In quale città si trova la sede del governo francese?',
        'Che città è capitale della Francia?',
    ], 'Puoi dirmi qual è la capitale della Francia?',
     'La capitale della Francia è Parigi.'),
    ('Roma', [
        'Qual è la capitale dell\'Italia?',
        'Dimmi la capitale italiana.',
        'Che città è capitale dell\'Italia?',
        'Quale città è la capitale d\'Italia?',
    ], 'Puoi indicarmi la capitale dell\'Italia?',
     'La capitale dell\'Italia è Roma.'),
    ('Berlino', [
        'Qual è la capitale della Germania?',
        'Dimmi la capitale tedesca.',
        'Che città è capitale della Germania?',
        'Quale città è la capitale tedesca?',
    ], 'Puoi dirmi qual è la capitale della Germania?',
     'La capitale della Germania è Berlino.'),
    ('Madrid', [
        'Qual è la capitale della Spagna?',
        'Dimmi la capitale spagnola.',
        'Che città è capitale della Spagna?',
        'Quale città è la capitale spagnola?',
    ], 'Puoi indicarmi la capitale della Spagna?',
     'La capitale della Spagna è Madrid.'),
    ('Tokyo', [
        'Qual è la capitale del Giappone?',
        'Dimmi la capitale giapponese.',
        'Che città è capitale del Giappone?',
        'Quale città è la capitale giapponese?',
    ], 'Puoi dirmi qual è la capitale del Giappone?',
     'La capitale del Giappone è Tokyo.'),
    ('luce', [
        'Che cos\'è la fotosintesi?',
        'Spiegami la fotosintesi clorofilliana.',
        'Come funziona la fotosintesi nelle piante?',
        'Descrivi brevemente la fotosintesi.',
    ], 'Spiegami in due frasi che cos\'è la fotosintesi.',
     'La fotosintesi è il processo con cui le piante trasformano luce solare, acqua e anidride carbonica in ossigeno e zuccheri.'),
    ('ossigeno', [
        'Di cosa è composta l\'acqua?',
        'Qual è la formula chimica dell\'acqua?',
        'Quali elementi formano una molecola d\'acqua?',
        'Da quali atomi è fatta l\'acqua?',
    ], 'Dimmi la composizione chimica dell\'acqua.',
     'L\'acqua è composta da due atomi di idrogeno e un atomo di ossigeno.'),
    ('gravità', [
        'Perché gli oggetti cadono verso il basso?',
        'Che cos\'è la forza di gravità?',
        'Quale forza tiene i pianeti in orbita attorno al Sole?',
        'Spiegami brevemente la gravità.',
    ], 'Quale forza attira i corpi verso la Terra?',
     'La gravità è la forza naturale che attira i corpi dotati di massa verso la Terra e tiene i pianeti in orbita.'),
    ('assistente', [
        'Ciao! Chi sei?',
        'Presentati brevemente.',
        'Chi sei e cosa fai?',
        'Buongiorno, chi sei?',
    ], 'Salve! Puoi dirmi chi sei?',
     'Ciao! Sono un assistente basato su un modello a concetti e posso rispondere alle tue domande.'),
    ('Python', [
        'A cosa serve il linguaggio Python?',
        'Cos\'è Python in informatica?',
        'Spiegami brevemente cos\'è Python.',
        'Perché si usa il linguaggio Python?',
    ], 'Puoi descrivere brevemente il linguaggio Python?',
     'Python è un linguaggio di programmazione ad alto livello usato per automazione, analisi dei dati e intelligenza artificiale.'),
    ('Linux', [
        'Che cos\'è Linux?',
        'Spiegami cos\'è il sistema operativo Linux.',
        'Cos\'è il kernel Linux?',
        'A cosa serve Linux sui server?',
    ], 'Puoi spiegarmi brevemente che cos\'è Linux?',
     'Linux è un sistema operativo open source molto diffuso su server, computer e dispositivi embedded.'),
    ('sonno', [
        'Come posso dormire meglio la notte?',
        'Dammi un consiglio per migliorare il sonno.',
        'Cosa aiuta a dormire bene?',
        'Quali abitudini migliorano il riposo notturno?',
    ], 'Puoi darmi qualche consiglio per dormire meglio la notte?',
     'Per migliorare il sonno conviene mantenere orari regolari, ridurre gli schermi prima di dormire e tenere la stanza fresca e buia.'),
    ('Marte', [
        'Quale pianeta è chiamato il pianeta rosso?',
        'Perché Marte appare rosso?',
        'Qual è il quarto pianeta del sistema solare?',
        'Dimmi il nome del pianeta rosso.',
    ], 'Che pianeta è noto come il pianeta rosso?',
     'Marte è il quarto pianeta del sistema solare ed è chiamato pianeta rosso per l\'ossido di ferro sulla sua superficie.'),
    ('cuore', [
        'Qual è la funzione del cuore?',
        'A cosa serve il cuore nel corpo umano?',
        'Cosa fa il cuore nel sistema circolatorio?',
        'Spiegami il ruolo del cuore.',
    ], 'Che compito svolge il cuore nell\'organismo?',
     'Il cuore è un muscolo che pompa il sangue attraverso le arterie e le vene per portare ossigeno ai tessuti.'),
    ('vulcano', [
        'Che cos\'è un vulcano?',
        'Spiegami cosa sono i vulcani.',
        'Come si forma un\'eruzione vulcanica?',
        'Descrivi brevemente un vulcano.',
    ], 'Puoi spiegare in breve che cos\'è un vulcano?',
     'Un vulcano è una frattura della crosta terrestre da cui fuoriescono magma, gas e cenere durante un\'eruzione.'),
    ('DNA', [
        'Che cos\'è il DNA?',
        'Qual è la funzione del DNA nelle cellule?',
        'A cosa serve il DNA?',
        'Spiegami il ruolo del DNA.',
    ], 'Puoi spiegarmi cosa contiene il DNA?',
     'Il DNA è la molecola che conserva le informazioni genetiche necessarie allo sviluppo e al funzionamento degli organismi viventi.'),
]


def run(seed=42, repeats=16):
    rng = np.random.default_rng(seed)
    vocab = {'<|endoftext|>': 0}

    def encode(text):
        pieces = re.findall(r'<\|[^|]+\|>|\w+|[^\w ]|\n', text)
        return [vocab.setdefault(p, len(vocab)) for p in pieces]

    inv_vocab = None

    def decode(ids):
        out = []
        for i in ids:
            tok = inv_vocab[int(i)]
            if tok in ('<|im_start|>', '<|im_end|>', '<|endoftext|>'):
                continue
            if out and re.match(r'^\w', tok) and re.match(r'\w$', out[-1]):
                out.append(' ' + tok)
            elif tok == '\n':
                out.append('\n')
            elif out and tok in ('.', ',', '?', '!', ':', ';', '\''):
                out.append(tok)
            elif out and out[-1] == '\'':
                out.append(tok)
            else:
                out.append((' ' + tok) if out and not out[-1].endswith('\n') else tok)
        return ''.join(out).strip()

    train_dialogues = []
    cal_dialogues = []
    test_items = []
    for kw, train_qs, held_q, ans in QA_TOPICS:
        for qi, q in enumerate(train_qs):
            seq = encode(chat([('user', q), ('assistant', ans)])) + [0]
            if qi == len(train_qs) - 1:
                cal_dialogues.append(np.asarray(seq, dtype=np.int64))
            else:
                train_dialogues.append(np.asarray(seq, dtype=np.int64))
        p_ids = encode(chat_prompt(held_q))
        a_ids = encode(ans + '<|im_end|>')
        test_items.append((held_q, kw, np.asarray(p_ids, dtype=np.int64), np.asarray(a_ids, dtype=np.int64)))

    # Add encyclopedic background paragraphs (mimicking mixed Wikipedia + Chat corpus)
    bg_texts = [
        'La storia europea comprende eventi politici, scientifici e culturali dal medioevo all\'età contemporanea.',
        'L\'architettura rinascimentale sviluppò nuove proporzioni geometriche e cupole monumentali in molte città.',
        'La musica sinfonica combina archi, fiati e percussioni secondo strutture armoniche complesse.',
        'Il commercio marittimo collegò porti lontani favorendo lo scambio di spezie, libri e conoscenze tecniche.',
    ]
    bg_docs = [np.asarray(encode(t) + [0], dtype=np.int64) for t in bg_texts]
    inv_vocab = {idx: tok for tok, idx in vocab.items()}

    # Pack training stream with repeats
    pool = train_dialogues + bg_docs
    train_docs = []
    for _ in range(repeats):
        order = rng.permutation(len(pool))
        for idx in order:
            train_docs.append(pool[int(idx)])
    cal_docs = cal_dialogues + bg_docs[:2]

    model = TabularNextTokenModel(len(vocab), eos=0, embed_dim=64, seed=seed, memory_budget=512 << 20)
    model.fit(train_docs, calibration_sequences=cal_docs)

    stop = {0, vocab.get('<|im_end|>', -1), vocab.get('<|im_start|>', -1)}
    first_nlls, ans_nlls, swap_nlls = [], [], []
    hits = 0
    print(f'\n=== QA Dialogue Benchmark (V={len(vocab)}, topics={len(test_items)}, seed={seed}) ===', flush=True)
    for idx, (q_txt, kw, p_ids, a_ids) in enumerate(test_items):
        full = np.concatenate([p_ids, a_ids])
        pos = np.arange(len(p_ids), len(full), dtype=np.int64)
        lp = model.logp(full, positions=pos)
        first_nlls.append(float(-lp[0]))
        ans_nlls.append(float(-lp.mean()))
        # Question swap: pair with another topic's prompt
        other_p = test_items[(idx + 5) % len(test_items)][2]
        full_sw = np.concatenate([other_p, a_ids])
        pos_sw = np.arange(len(other_p), len(full_sw), dtype=np.int64)
        lp_sw = model.logp(full_sw, positions=pos_sw)
        swap_nlls.append(float(-lp_sw.mean()))

        gen_ids = model.generate(p_ids, count=32, stop=stop, temperature=0.0, seed=seed)
        gen_txt = decode(gen_ids)
        ok = kw.lower() in gen_txt.lower()
        hits += int(ok)
        if idx < 8:
            print(f'  [{"OK" if ok else "NO"}] Q: {q_txt}\n       A: {gen_txt}', flush=True)

    mean_ans = float(np.mean(ans_nlls))
    mean_first = float(np.mean(first_nlls))
    mean_swap = float(np.mean(swap_nlls)) - mean_ans
    print(dict(
        seed=seed, vocab=len(vocab), hits=hits, total=len(test_items),
        first_token_nll=round(mean_first, 4),
        answer_nll=round(mean_ans, 4),
        answer_ppl=round(math.exp(min(mean_ans, 20.0)), 2),
        question_swap_gain=round(mean_swap, 4),
    ), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--repeats', type=int, default=16)
    args = parser.parse_args()
    run(seed=args.seed, repeats=args.repeats)
