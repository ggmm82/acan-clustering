"""Shared corpus helpers, probe answers, evaluation and dispatch for the unified ACAN 15 tabular LM."""
import json
import math
import time
from pathlib import Path

import numpy as np

from . import checkpoints
from .corpus_data import PreparationPaused
from .queue_options import piece_tokens
from .store import Store

PROFILE = 'concept-pairs-v1'


def contract(profile=PROFILE):
    """The contract identifier of the unified ACAN 15 generative model."""
    if profile != PROFILE:
        raise ValueError(f'Il modello generativo «{profile}» non fa più parte del prodotto: '
                         f'crea un nuovo progetto, che userà il modello tabellare unificato ACAN 15 ({PROFILE}).')
    return 'concept-pairs-v1/1'


def training_contract(config):
    return contract(config['routing_profile'])


def previous_checkpoint(store, job):
    """The latest checkpoint of the item before this one in its queue."""
    series = job['config'].get('series') or {}
    before = [other for other in store.jobs(job['owner']) if (other['config'].get('series') or {}).get('id') == series.get('id')
              and other['config']['series']['order'] < series.get('order', 0)]
    if not before:
        raise ValueError('Primo file della coda: non c\'è un apprendimento precedente da cui ripartire.')
    previous = max(before, key=lambda other: other['config']['series']['order'])
    if previous['status'] in ('queued', 'preparing', 'running', 'pausing') or not previous['checkpoint']:
        raise ValueError('Il file precedente della coda non ha ancora un checkpoint salvato.')
    path = store.directory('jobs', previous['id']) / 'checkpoints' / previous['checkpoint']
    if not (path / 'manifest.json').exists():
        raise ValueError('Checkpoint del file precedente non trovato: ripristina il backup.')
    return path


def judged_pieces(blocks, limit, disjoint=False):
    """Validation pieces: the even ones calibrate, the odd ones measure the error (never the same)."""
    indices = blocks.evaluation_indices('validation', 2 * limit)
    pieces = [np.asarray(blocks._block('validation', index), np.int64) for index in indices]
    if disjoint and len(pieces) == 1:
        middle = len(pieces[0]) // 2
        return [pieces[0][:middle]], [pieces[0][middle:]]
    return pieces[0::2], pieces[1::2] or pieces[0::2]


def calibration_pieces(blocks, limit, max_blocks=128):
    """Cover the validation corpus without reading any final-judge blocks.

    Map evenly spaced ranks in the complement to their original indices.
    Space depends on the number of selected blocks, not the corpus size.
    Keep prefixes separate even when two selected blocks are adjacent.
    """
    excluded = np.asarray(blocks.evaluation_indices('validation', 2 * limit)[1::2], np.int64)
    if not len(excluded):
        return None  # keep the split of the sole block made by judged_pieces
    available = blocks.counts['validation'] - len(excluded)
    ranks = np.linspace(0, available - 1, min(available, max(limit, max_blocks)), dtype=np.int64)
    # Before excluded[i] there are exactly excluded[i] - i usable blocks.
    skips = np.searchsorted(excluded - np.arange(len(excluded)), ranks, side='right')
    return [np.asarray(blocks._block('validation', int(i)), np.int64) for i in ranks + skips]


def corpus_bundles(train, read, eos, seed, bundle_tokens=4096, *, document_limit=None):
    """Deterministic permutation of document-aligned bundles across ``train[:read]``."""
    spans, start = [], 0
    # The open bundle contains fewer than bundle_tokens rows at each
    # document start. Leave space for an entire permitted document even
    # across a scan boundary. Keep historical spans for old partial fits.
    max_bundle = (4 * bundle_tokens if document_limit is None else
                  bundle_tokens + max(1, int(document_limit)))
    chunk = 4_000_000
    for offset in range(0, read, chunk):
        part = np.asarray(train[offset:min(offset + chunk, read)])
        for end in np.flatnonzero(part == eos) + 1 + offset:
            while end - start > max_bundle:
                spans.append((start, start + max_bundle))
                start += max_bundle
            if end - start >= bundle_tokens:
                spans.append((start, int(end)))
                start = int(end)
        limit = min(offset + chunk, read)
        while limit - start >= max_bundle:
            spans.append((start, start + max_bundle))
            start += max_bundle
    if start < read:
        spans.append((start, int(read)))
    if len(spans) <= 1:
        return spans, np.array([0, read], dtype=np.int64)
    order = np.random.default_rng(seed).permutation(len(spans))
    ordered = [spans[int(i)] for i in order]
    lengths = np.array([b - a for a, b in ordered], dtype=np.int64)
    return ordered, np.r_[0, np.cumsum(lengths)]


def piece_from_bundles(train, bundles, offsets, start, stop):
    """Exact token slice ``[start, stop)`` of the permuted bundle stream as an int64 array."""
    if stop <= start or not bundles:
        return np.empty(0, np.int64)
    first = max(0, int(np.searchsorted(offsets, start, side='right')) - 1)
    last = min(len(bundles), int(np.searchsorted(offsets, stop, side='left')))
    parts = []
    for idx in range(first, last):
        a, b = bundles[idx]
        lo = a + max(0, start - int(offsets[idx]))
        hi = a + min(b - a, stop - int(offsets[idx]))
        if hi > lo:
            parts.append(np.asarray(train[lo:hi], np.int64))
    return np.concatenate(parts) if parts else np.empty(0, np.int64)


def measure(model, pieces, kinds=None, state=None):
    """Mean error (nats per token) on pieces of text the model never counted, every position read causally."""
    values = [model.logp(piece, np.arange(1, len(piece))) for piece in pieces]
    every = np.concatenate(values)
    if kinds is not None and state is not None:
        from .media import error_by_kind
        state['nll_by_kind'] = error_by_kind(every, np.concatenate([np.asarray(piece)[1:] for piece in pieces]), kinds)
    return float(-every.mean())


def record_answers(directory, model, tokenizer, state, questions=None, new_tokens=64, rows=None):
    """Record deterministic answers to probe questions alongside their concept-graph trace."""
    from .media import readable
    from .probes import QUESTIONS, chat_prompt, stop_tokens
    started = time.monotonic()
    stop = set(stop_tokens(tokenizer))
    answers, paths = [], []
    with model.model.repeated_predictions('y', directory):
        for q_idx, question in enumerate(questions or QUESTIONS):
            ids = tokenizer(chat_prompt(question))['input_ids']
            evidence = []
            produced = model.generate(ids, new_tokens, stop=stop, temperature=.7, seed=q_idx, evidence=evidence)
            answers.append(dict(question=question, answer=readable(tokenizer, produced).strip()))
            paths.append(answer_path(model, ids, produced, tokenizer, state, evidence))
    entry = dict(step=state['step'], tokens_trained=state.get('tokens_trained'), validation_nll=state.get('validation_nll'),
                 seconds=time.monotonic() - started, answers=answers)
    if rows is not None:
        entry['rows'] = int(rows)
    with (Path(directory) / 'answers.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + '\n')
    if any(paths):
        target = Path(directory) / 'answer_paths.json'
        try:
            target.with_suffix('.tmp').write_text(json.dumps(dict(step=state['step'], questions=[a['question'] for a in answers],
                                                                  paths=paths), ensure_ascii=False))
            target.with_suffix('.tmp').replace(target)
        except (OSError, TypeError, ValueError):
            pass
    return entry


def answer_path(model, ids, produced, tokenizer, state, evidence=None):
    """Trace how the unified model wrote an answer, token by token, with concept labels."""
    if not produced or not hasattr(model, 'explain'):
        return None
    try:
        path = model.explain(ids, produced, tokenizer.decode, evidence=evidence)
    except Exception:
        return None
    if not path:
        return None
    names = dict(path.get('names') or {})
    names.update({node['id']: f"{' '.join(node['enters'])} → {' '.join(node['follows'])}"
             for node in (state.get('network_graph') or {}).get('nodes', [])})
    path['names'] = {cid: names[cid] for cid in {view['id'] for step in path['steps'] for level in step['levels']
                                                 for view in level.get('lit', [])} if cid in names}
    return json.loads(json.dumps(path, default=lambda value: value.tolist() if hasattr(value, 'tolist') else str(value)))


def run_training(root, identifier, stop_event=None):
    """Prepare the corpus and train the unified ACAN 15 tabular next-token model."""
    from transformers import AutoTokenizer
    from .concept_lm import default_budget
    from .corpus_data import Blocks, prepare
    from .resources import cuda_usable
    from .tabular_trainer import run_tabular_training
    from .tokenizer import resolve

    store = Store(root)
    job = store.job(identifier)
    config = job['config']
    profile = config['routing_profile']
    directory = store.directory('jobs', identifier)
    should_pause = lambda: bool((stop_event and stop_event.is_set()) or store.job(identifier)['pause'])

    def check():
        if should_pause():
            raise PreparationPaused()

    last_read = 0

    def preparation(event):
        nonlocal last_read
        counts = event.get('tokens') or {}
        last_read = int(event.get('read_offset') or last_read)
        store.update(identifier, status='preparing', progress=dict(
            step=0, tokens_trained=int(counts.get('train', 0)),
            reading=dict(profile=config['routing_profile'], vocabulary=len(tokenizer)),
            structure=dict(phase=event.get('phase', 'tokens'), done=int(counts.get('train', 0)),
                           piece=int(config.get('concept_piece') or 1_000_000),
                           read_offset=last_read,
                           document_bytes=int(event.get('document_bytes') or 0),
                           documents=counts),
            heartbeat=time.time(),
            network=dict(bytes=0, parameters=0, layers=0, groups=[]), tabular_next=True))

    try:
        contract(profile)
        if config.get('architecture') != 'tabular-next':
            raise ValueError('Questo progetto usa un modello precedente che non fa più parte di ACAN 15: crea una coda nuova.')
        check()
        requested = config.get('device', 'cpu')
        cuda = requested != 'cpu' and cuda_usable()
        if requested == 'cuda' and not cuda:
            raise ValueError('CUDA non disponibile nel worker generativo.')
        device = 'cuda' if cuda else 'cpu'
        initial = dict(step=0, tokens_trained=0, device=device,
                       reading=dict(profile=config['routing_profile'], vocabulary=config.get('vocabulary', 0)),
                       structure=dict(phase='tokens', done=0, piece=int(config.get('concept_piece') or 200_000)),
                       network=dict(bytes=0, parameters=0, layers=0, groups=[]), tabular_next=True)
        store.update(identifier, status='preparing', progress=initial, error=None)
        path, base = resolve(store, job, config)
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False, local_files_only=True)
        corpus = store.corpus(config['corpus_id'], job['owner'], ready=True)
        source = store.directory('corpora', corpus['id']) / 'corpus'
        if checkpoints.digest_file(source) != corpus['sha256']:
            raise ValueError('Il corpus è stato modificato dopo il caricamento.')
        tokens = prepare(source, corpus['name'], tokenizer, directory, dict(corpus=corpus['sha256'], base=base),
                         should_pause, report=preparation)
        check()
        blocks = Blocks(directory, config['sequence_length'], config['seed'], config['validation_batches'])
        train = blocks.tokens['train']
        budget = int(config.get('concept_memory_mb') or 0) * (1 << 20) or default_budget()
        piece = piece_tokens(config, budget)
        share = min(config.get('passes') or 1., 1.)
        read = math.ceil(len(train) * share)
        steps = max(1, math.ceil(read / piece))
        if config.get('total_steps') != steps and not job['checkpoint']:
            config['total_steps'] = steps
            store.set_config(identifier, config)
        identity = checkpoints.fingerprint(dict(config={key: value for key, value in config.items() if key != 'total_steps'},
                                                base=base, corpus=corpus['sha256'], tokens=tokens['sha256'],
                                                contract=training_contract(config)))
        root_checkpoints = directory / 'checkpoints'
        root_checkpoints.mkdir(exist_ok=True)
        previous = checkpoints.for_resume(root_checkpoints, identity, job['checkpoint'], job['progress'].get('step', 0))
        tune, judge = judged_pieces(blocks, config['validation_batches'], disjoint=True)
        return run_tabular_training(store, identifier, job, config, directory, tokenizer, blocks,
                                    train, tune, judge, piece, budget, identity, previous,
                                    should_pause=should_pause)
    except PreparationPaused:
        store.update(identifier, status='paused', pause=0, error=None)
    except Exception as exc:
        store.update(identifier, status='failed', error=str(exc), pause=0)
        raise


def generate(store, job, request, directory):
    """Continue a prompt with a unified ACAN 15 tabular checkpoint."""
    if job['config'].get('architecture') != 'tabular-next':
        raise ValueError('Questo checkpoint appartiene a una versione ritirata: riaddestra con ACAN 15.')
    from .tabular_trainer import generate_tabular
    return generate_tabular(store, job, request, directory)


def evaluate(store, job, request, directory, check):
    """Measure held-out test NLL and streaming latency on a unified ACAN 15 checkpoint."""
    if job['config'].get('architecture') != 'tabular-next':
        raise ValueError('Questo checkpoint appartiene a una versione ritirata: riaddestra con ACAN 15.')
    from .corpus_data import Blocks
    from .tabular_trainer import load_tabular_checkpoint
    model, state = load_tabular_checkpoint(directory)
    folder = store.directory('jobs', job['id'])
    blocks = Blocks(folder, job['config']['sequence_length'], job['config']['seed'], job['config']['validation_batches'])
    limit = int(request.get('test_batches', 32))
    values, targets = [], []
    for index in blocks.evaluation_indices('test', limit):
        check()
        piece = np.asarray(blocks._block('test', index), np.int64)
        values.append(model.logp(piece, np.arange(1, len(piece))))
        targets.append(piece[1:])
    every = np.concatenate(values)
    nll = float(-every.mean())
    quality = dict(nll=nll, perplexity=math.exp(nll) if nll < 700 else None, tokens=len(every), batches=len(values),
                   block_indices=blocks.evaluation_indices('test', limit), step=state['step'],
                   concept_model=False, tabular_model=True)
    tokenizer_path = folder / 'tokenizer'
    if tokenizer_path.exists():
        from transformers import AutoTokenizer
        from .media import error_by_kind, token_kinds
        kinds = token_kinds(AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True))
        quality['by_kind'] = error_by_kind(every, np.concatenate(targets), kinds)
    performance = []
    tokens = blocks.tokens['test']
    for length in request.get('context_lengths', ()):
        check()
        prompt = np.resize(tokens, length) if length > len(tokens) else tokens[:length]
        started = time.perf_counter()
        cursor = model.cursor(prompt)
        cursor.distribution()
        reading = time.perf_counter() - started
        new_tokens = int(request.get('new_tokens', 16))
        started = time.perf_counter()
        for _ in range(new_tokens):
            cursor.observe(int(np.argmax(cursor.distribution())), remember=False)
        writing = time.perf_counter() - started
        memory = model.nbytes()
        performance.append(dict(prompt_tokens=length, new_tokens=new_tokens, prefill_seconds=reading,
                                prefill_tokens_per_second=length / max(reading, 1e-9), decode_seconds=writing,
                                decode_tokens_per_second=new_tokens / max(writing, 1e-9),
                                cache=dict(dense_layers=0, acan_layers=memory, total=memory)))
    quality['performance'] = performance
    return quality
