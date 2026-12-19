"""Train, validate and checkpoint the unified concept language model (acan/lm/unified_concept_lm.py) from the long queue.

The generative model is the unified algebraic concept hierarchy: every position is encoded as a multi-scale contextual
row, each level learns joint context+target sufficient statistics via online Natural-EM, and concepts and residual levels
adapt automatically on held-out validation (acan/MODEL.md). Checkpoints of retired models are refused with a clear message.
"""
import json
import math
import resource
import time
from pathlib import Path

import numpy as np

from . import checkpoints
from .corpus_data import PreparationPaused
from .queue_options import piece_tokens
from .store import Store

PROFILE = 'concept-pairs-v1'


def contract(profile=PROFILE):
    """The sources that define what a checkpoint of this model means."""
    if profile != PROFILE:
        raise ValueError(f'Il modello generativo «{profile}» non fa più parte del prodotto: '
                         f'crea un nuovo progetto, che userà il modello a concetti ({PROFILE}).')
    return 'concept-pairs-v1/1'


def training_contract(config):
    return contract(config['routing_profile'])


def previous_checkpoint(store, job):
    """The latest checkpoint of the item before this one in its queue (its sums are the start)."""
    series = job['config'].get('series') or {}
    before = [other for other in store.jobs(job['owner']) if (other['config'].get('series') or {}).get('id') == series.get('id')
              and other['config']['series']['order'] < series.get('order', 0)]
    if not before:
        raise ValueError('Primo file della coda: non c\'è un apprendimento precedente da cui ripartire.')
    previous = max(before, key=lambda other: other['config']['series']['order'])
    if previous['status'] in ('queued', 'preparing', 'running', 'pausing') or not previous['checkpoint']:
        raise ValueError('Il file precedente della coda non ha ancora un checkpoint salvato.')
    path = store.directory('jobs', previous['id'])/'checkpoints'/previous['checkpoint']
    if not (path/'manifest.json').exists():
        raise ValueError('Checkpoint del file precedente non trovato: ripristina il backup.')
    return path


def judged_pieces(blocks, limit, disjoint=False):
    """Validation pieces: the even ones choose the weights, the odd ones measure the error (never the same)."""
    indices = blocks.evaluation_indices('validation', 2*limit)
    pieces = [np.asarray(blocks._block('validation', index), np.int64) for index in indices]
    if disjoint and len(pieces) == 1:
        middle = len(pieces[0]) // 2
        return [pieces[0][:middle]], [pieces[0][middle:]]
    return pieces[0::2], pieces[1::2] or pieces[0::2]


def decision_text(blocks, limit, max_blocks=128, eos=None):
    """Representative validation text excluding the blocks that measure the error: the model decides on it (when to
    grow, when to stop), and the error the page shows stays on text no decision has seen."""
    indices = blocks.evaluation_indices('validation', 2*limit)
    if len(indices) < 2:
        return None                                              # one block only: the decisions use the tuning half
    measured = set(indices[1::2])
    candidates = [index for index in range(blocks.counts['validation']) if index not in measured]
    cap = max(4*limit, max_blocks)
    if len(candidates) > cap:
        picks = np.linspace(0, len(candidates)-1, cap, dtype=int)
        candidates = [candidates[i] for i in picks]
    kept = []
    for pos, index in enumerate(candidates):
        block = blocks._block('validation', index)
        if eos is not None and pos > 0 and index != candidates[pos - 1] + 1:
            block = np.r_[int(eos), block]
        kept.append(block)
    return np.concatenate(kept) if kept else None


def corpus_bundles(train, read, eos, seed, bundle_tokens=4096):
    """Deterministic permutation of document-aligned bundles across ``train[:read]``.

    Multi-source corpora concatenate sources sequentially (dialogues, encyclopaedias, code, bash);
    permuting document bundles gives every piece the same mixture of domains as held-out validation
    while preserving exact token counts and resumability at any step.
    """
    spans, start = [], 0
    max_bundle = 4 * bundle_tokens
    chunk = 4_000_000
    for offset in range(0, read, chunk):
        part = np.asarray(train[offset:min(offset+chunk, read)])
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
    """Mean error (nats per token) on pieces of text the model never counted, every position read causally. With the
    kinds of the tokens, the error of each kind (text, conversation markers, images and videos, audio) goes in the state."""
    values = [model.logp(piece, np.arange(1, len(piece))) for piece in pieces]
    every = np.concatenate(values)
    if kinds is not None and state is not None:
        from .media import error_by_kind
        state['nll_by_kind'] = error_by_kind(every, np.concatenate([np.asarray(piece)[1:] for piece in pieces]), kinds)
    return float(-every.mean())


def record_answers(directory, model, tokenizer, state, questions=None, new_tokens=64, rows=None):
    """The answers to the same questions at every save, as for every project (acan/lm/probes.py).

    Drawn with temperature 0.7 from a fixed seed: deterministic, so two saves differ only because the
    model changed. With temperature 0 a counting model repeats its most frequent phrase.
    """
    from .media import readable
    from .probes import QUESTIONS, chat_prompt, stop_tokens
    started = time.monotonic()
    stop = set(stop_tokens(tokenizer))
    answers, paths = [], []
    for q_idx, question in enumerate(questions or QUESTIONS):
        ids = tokenizer(chat_prompt(question))['input_ids']
        produced = model.generate(ids, new_tokens, stop=stop, temperature=.7, seed=q_idx)
        answers.append(dict(question=question, answer=readable(tokenizer, produced).strip()))
        paths.append(answer_path(model, ids, produced, tokenizer, state))
    entry = dict(step=state['step'], tokens_trained=state.get('tokens_trained'), validation_nll=state.get('validation_nll'),
                 seconds=time.monotonic()-started, answers=answers)
    if rows is not None:
        entry['rows'] = int(rows)
    with (Path(directory)/'answers.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(entry, ensure_ascii=False)+'\n')
    if any(paths):                                       # how the last answers were written: only the latest save, apart
        target = Path(directory)/'answer_paths.json'
        try:
            target.with_suffix('.tmp').write_text(json.dumps(dict(step=state['step'], questions=[a['question'] for a in answers],
                                                                  paths=paths), ensure_ascii=False))
            target.with_suffix('.tmp').replace(target)
        except (OSError, TypeError, ValueError):         # the answers are saved all the same
            pass
    return entry


def apply_growth_options(model, config):
    """The growth options of the queue, as they are now: whether it grows, which growths may race, the ceilings."""
    model.growth = bool(config.get('concept_network_growth', True))
    # Receptive morphology (local lags and temporal EMA scales) is a separate axis and is enabled by default,
    # also for projects saved before this option existed: structural kinds never switch it off implicitly.
    model.receptive_growth = bool(config.get('concept_receptive_growth', True)) and model.growth
    kinds = config.get('concept_growth_kinds')
    model.kinds_allowed = None if kinds is None else set(kinds)
    model.split_usage = max(0, min(100, int(config.get('concept_split_usage') or 0)))
    model.layer_usage = max(0, min(100, int(config.get('concept_layer_usage') or 0)))
    model.limits = model._clean_limits(dict(max_dim=config.get('concept_max_dim'), max_layers=config.get('concept_max_layers'),
                                            max_heads=config.get('concept_max_heads'), max_concepts=config.get('concept_max_concepts')))


def answer_path(model, ids, produced, tokenizer, state):
    """How the network wrote an answer, token after token (explain), with the names of its concepts; None
    for a model without an explainable graph or if reading it fails (the answers are saved all the same)."""
    has_net = getattr(getattr(model, 'model', None), 'net', None) is not None or bool(getattr(model, 'multiview', False))
    if not produced or not hasattr(model, 'explain') or not has_net:
        return None
    try:
        path = model.explain(ids, produced, tokenizer.decode)
    except Exception:
        return None
    names = {node['id']: f"{' '.join(node['enters'])} → {' '.join(node['follows'])}"
             for node in (state.get('network_graph') or {}).get('nodes', [])}
    path['names'] = {cid: names[cid] for cid in {view['id'] for step in path['steps'] for level in step['levels']
                                                 for view in level.get('lit', [])} if cid in names}
    # Plain numbers only: the path is written as JSON next to the answers.
    return json.loads(json.dumps(path, default=lambda value: value.tolist() if hasattr(value, 'tolist') else str(value)))


def quantities(model, config):
    """What the page shows about the model while it learns."""
    levels = model.concepts()
    net = getattr(model.model, 'net', None) if model.model is not None else None
    shape = {} if net is None else dict(network=net.footprint())
    return dict(concepts_per_level=levels, concepts_total=sum(levels), statistics_bytes=model.nbytes(),
                budget_bytes=model.budget_bytes, context_tokens=model.context_tokens(),
                memory_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, **shape)


def run_training(root, identifier, stop_event=None):
    from copy import copy
    from threadpoolctl import threadpool_limits
    from transformers import AutoTokenizer
    from .concept_lm import default_budget, load, save
    from .tokenizer import resolve
    from .unified_concept_lm import UnifiedConceptLM
    from .corpus_data import Blocks, prepare
    from .retention import retain_with_milestones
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
        if config.get('architecture') != 'tabular-next':
            return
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
        contract(profile)                                       # an earlier generative model is refused here
        check()
        from .resources import cuda_usable
        requested = config.get('device', 'cpu')
        cuda = requested != 'cpu' and cuda_usable()
        if requested == 'cuda' and not cuda:
            raise ValueError('CUDA non disponibile nel worker generativo.')
        device = 'cuda' if cuda else 'cpu'
        initial = dict(step=0, tokens_trained=0, device=device,
                       reading=dict(profile=config['routing_profile'], vocabulary=config.get('vocabulary', 0)),
                       structure=dict(phase='tokens', done=0, piece=int(config.get('concept_piece') or 200_000)),
                       network=dict(bytes=0, parameters=0, layers=0, groups=[])) if config.get('architecture') == 'tabular-next' else None
        if config.get('architecture') == 'tabular-next':
            initial['tabular_next'] = True
        store.update(identifier, status='preparing', progress=initial, error=None) if initial else store.update(identifier, status='preparing', error=None)
        path, base = resolve(store, job, config)
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False, local_files_only=True)
        corpus = store.corpus(config['corpus_id'], job['owner'], ready=True)
        source = store.directory('corpora', corpus['id'])/'corpus'
        if checkpoints.digest_file(source) != corpus['sha256']:
            raise ValueError('Il corpus è stato modificato dopo il caricamento.')
        tokens = prepare(source, corpus['name'], tokenizer, directory, dict(corpus=corpus['sha256'], base=base), should_pause,
                         report=preparation)
        check()
        blocks = Blocks(directory, config['sequence_length'], config['seed'], config['validation_batches'])
        train = blocks.tokens['train']
        budget = int(config.get('concept_memory_mb') or 0)*(1 << 20) or default_budget()
        piece = piece_tokens(config, budget)
        share = min(config.get('passes') or 1., 1.)              # counting a text twice teaches nothing new
        read = math.ceil(len(train)*share)
        steps = max(1, math.ceil(read/piece))
        if config.get('total_steps') != steps and not job['checkpoint']:
            config['total_steps'] = steps
            store.set_config(identifier, config)
        identity = checkpoints.fingerprint(dict(config={key: value for key, value in config.items() if key != 'total_steps'},
                                                base=base, corpus=corpus['sha256'], tokens=tokens['sha256'], contract=training_contract(config)))
        root_checkpoints = directory/'checkpoints'
        root_checkpoints.mkdir(exist_ok=True)
        previous = checkpoints.for_resume(root_checkpoints, identity, job['checkpoint'], job['progress'].get('step', 0))
        tune, judge = judged_pieces(blocks, config['validation_batches'], disjoint=True)
        if config.get('architecture') == 'tabular-next':
            from .tabular_trainer import run_tabular_training
            return run_tabular_training(store, identifier, job, config, directory, tokenizer, blocks,
                                        train, tune, judge, piece, budget, identity, previous,
                                        should_pause=should_pause)
        growth = bool(config.get('concept_network_growth', True))
        limits = dict(max_dim=int(config.get('concept_max_dim') or 0),
                      max_layers=int(config.get('concept_max_layers') or 0),
                      max_heads=int(config.get('concept_max_heads') or 0),
                      max_concepts=int(config.get('concept_max_concepts') or 0))
        if previous:
            model, state = load(previous, identity, budget)
            model.max_context = config.get('concept_context', 512)   # used if the scales are not learned yet
            model.limits = model._clean_limits(limits)
            with store.db() as db:
                db.execute('DELETE FROM metrics WHERE job=? AND step>?', (identifier, state['step']))
        else:
            start = None
            if config.get('warm_start'):                        # the queue goes on with the concepts of the previous text
                source = previous_checkpoint(store, job)
                start, _ = load(source, budget_bytes=budget)
                if start.vocabulary != len(tokenizer) or start.eos != tokenizer.eos_token_id:
                    raise ValueError('La coda contiene un checkpoint con un vocabolario diverso.')
            if start is not None:
                start.prepare_warm_start(growth=growth, limits=limits)
                model = start
            else:
                # Unified pure-NumPy concept model: multi-scale context encoder, target-weighted Natural-EM,
                # hierarchical calibrated categorical_reading and selective local split/merge morphogenesis.
                model = UnifiedConceptLM.for_queue(
                    len(tokenizer), tokenizer.eos_token_id, budget,
                    max_context=config.get('concept_context', 512),
                    growth=growth, limits=limits,
                    start=dict(dim=int(config.get('concept_start_dim') or 0),
                               layers=int(config.get('concept_start_layers') or 0),
                               heads=int(config.get('concept_start_heads') or 0),
                               concepts=int(config.get('concept_start_concepts') or 0)),
                    seed=int(config.get('seed', 42)),
                )
            model.tail = np.empty(0, np.int64)                   # a new text starts with an empty prefix
            state = dict(step=0, tokens_trained=0, device=device, identity=identity, model_contract=contract(profile), profile=profile,
                         dataset={key: tokens[key] for key in ('tokens', 'documents', 'duplicates', 'sha256')},
                         reading=dict(profile=profile, vocabulary=len(tokenizer)))
            if start is not None:
                state['warm_start'] = dict(checkpoint=source.name, job=source.parent.parent.name, tokens=start.tokens)
            state['baseline_nll'] = measure(model, judge)       # before reading this text
            state['validation_nll'] = state['baseline_nll']
            state['best_validation_nll'] = state['validation_nll']
            state.update(quantities(model, config))
            previous = save(root_checkpoints, model, state, identity)
            store.record(identifier, 0, dict(state))           # the chart starts from the error before reading
        from .media import token_kinds
        kinds = token_kinds(tokenizer)
        sample_docs = [p[:512] for p in tune[:8] if len(p) >= 2]
        quick_docs = [p[:256] for p in tune[:4] if len(p) >= 2]

        def refresh_graph(net, dest=None, quick=False, measurer=None):
            docs = quick_docs if quick else sample_docs
            if net is None or not docs:
                return
            target = state if dest is None else dest
            target['network_concepts'] = net.describe(docs, tokenizer.decode)
            # The concepts every layer has in use and the gates of the layers, measured as the races measure them: the
            # same count, on the piece learned, so the page shows what the next race will see
            source = measurer if measurer is not None else model    # the copy that is learning has the count
            used, gates = source.race_measures(net) if hasattr(source, 'race_measures') else (None, None)
            if used is None:                                    # nothing learned yet: the concepts of the validation text
                used = [sum(layer['in_use']) / max(len(layer['in_use']), 1) for layer in target['network_concepts']]
                gates = [float(np.abs(net.p[f'layers.{i}.gate']).mean()) for i in range(net.layers)] if hasattr(net, 'p') else [1.0] * len(used)
            target['concepts_used'] = [round(u, 1) for u in used]
            target['layer_gates'] = [round(g, 3) for g in gates]
            target['network_graph'] = net.graph(docs, tokenizer.decode)

        model.device = state['device'] = device
        model.read, model.piece = state['tokens_trained'], piece   # the current text, also when resuming a queue
        model.trace = list(state.get('network_trace') or [])
        model.races = list(state.get('network_races') or [])
        state.pop('structure', None)
        if getattr(model.model, 'net', None) is not None and not (state.get('network_graph') or {}).get('nodes'):
            refresh_graph(model.model.net)
        store.update(identifier, checkpoint=previous.name, progress=state, status='running')

        model.watch = judge                                     # the chart inside a step: the same text as its validation
        model.decide_on = decision_text(blocks, config['validation_batches'], eos=tokenizer.eos_token_id)
        bundles, bundle_offsets = (corpus_bundles(train, read, tokenizer.eos_token_id, config['seed'])
                                   if config['total_steps'] > 1
                                   else ([(0, read)], np.array([0, read], dtype=np.int64)))
        import os as _os
        threads = max(2, min(_os.cpu_count() or 2, 4))
        if device == 'cpu':
            try:
                import torch as _torch
                _torch.set_num_threads(threads)
            except ImportError:
                pass
        started, initial = time.monotonic(), state['tokens_trained']
        last_save = time.monotonic()
        saved_step = state['step']
        while state['step'] < config['total_steps'] and not should_pause():
            apply_growth_options(model, store.job(identifier)['config'])   # growth options changed from the page apply from this piece
            begin = state['step']*piece
            ids = piece_from_bundles(train, bundles, bundle_offsets, begin, min(begin+piece, read))
            # Commit a whole piece or keep the previous sums intact on pause.
            updated = copy(model)
            updated.trace = model.trace.copy()
            updated.races = model.races.copy()
            live_extra = {k: state[k] for k in ('network_graph', 'network_concepts', 'concepts_used', 'layer_gates') if k in state}
            last_live_graph = [0.]

            def structure(phase, width, seconds, **facts):
                live = dict(phase=phase, width=int(width), seconds=float(seconds),
                            **facts)
                now_mono = time.monotonic()
                race_done = (facts.get('race_projection') is not None
                             and len(facts.get('race_scores') or ()) == facts.get('race_total'))
                grew_now = bool(facts.get('grew'))
                need_first = not (live_extra.get('network_graph') or {}).get('nodes')
                grower = getattr(updated, '_learner', None)
                if grower is not None and getattr(grower, 'learner', None) is not None and grower.learner.seen > 0:
                    live_net = grower.learner.network.export()
                else:
                    live_net = getattr(getattr(updated, 'model', None), 'net', None)
                    if live_net is not None and not getattr(live_net, 'levels', True):
                        live_net = None
                if live_net is not None and (need_first or race_done or grew_now or now_mono - last_live_graph[0] >= 20.):
                    refresh_graph(live_net, live_extra, quick=True, measurer=updated)
                    last_live_graph[0] = now_mono
                live_progress = dict(state, **live_extra, structure=live, network_trace=list(updated.trace))
                if updated.races:
                    live_progress['network_races'] = list(updated.races)
                store.update(identifier, progress=live_progress)

            updated.report = structure
            if model.model is not None:
                updated.model = copy(model.model)
                updated.model.tables = dict(model.model.tables)
                if getattr(updated.model, 'net', None) is model:
                    updated.model.net = updated
            try:
                with threadpool_limits(limits=threads):
                    updated.add(ids, train[:read], tune, check)
            except PreparationPaused:
                if not (state.get('network_graph') or {}).get('nodes') and (live_extra.get('network_graph') or {}).get('nodes'):
                    state.update(live_extra)
                break
            model = updated
            state.update(step=state['step']+1, tokens_trained=state['tokens_trained']+len(ids))
            # the error on unseen text, at every piece
            model.judge(tune, final=state['step'] == config['total_steps'])
            state['network_trace'] = list(model.trace)  # save the complete trace aligned with validation_nll
            if model.races:
                state['network_races'] = list(model.races)
            state['tokens_per_second'] = (state['tokens_trained']-initial)/max(time.monotonic()-started, 1e-6)
            due = state['step'] % config['save_steps'] == 0 or time.monotonic()-last_save >= config['save_seconds']
            last = due or should_pause() or state['step'] == config['total_steps']
            state['validation_nll'] = measure(model, judge, kinds, state)
            state['validation_perplexity'] = math.exp(state['validation_nll']) if state['validation_nll'] < 700 else None
            next_begin = state['step']*piece
            following = piece_from_bundles(train, bundles, bundle_offsets, next_begin, min(next_begin+4096, read))
            if len(following) > 1:                           # the text it is about to read: unseen, as validation
                state['training_nll'] = float(-model.logp(following, np.arange(1, len(following))).mean())
            state['best_validation_nll'] = min(state.get('best_validation_nll', state['validation_nll']), state['validation_nll'])
            state.update(quantities(model, config))
            if getattr(model.model, 'net', None) is not None:
                # What the concepts of the network hold, on validation text, for the page
                refresh_graph(model.model.net)
                state['network_stopped'] = bool(model.network_done)
            if last:
                previous = save(root_checkpoints, model, state, identity)
                saved_step = state['step']
                store.update(identifier, checkpoint=previous.name)
                retain_with_milestones(root_checkpoints, milestone=config.get('milestone_steps', 0))
                if config.get('chat_probes'):
                    record_answers(directory, model, tokenizer, state, config.get('probe_prompts') or None)
                last_save = time.monotonic()
            row = {key: value for key, value in state.items()
                   if key not in ('network_trace', 'network_races', 'network_graph', 'network_concepts')}
            store.record(identifier, state['step'], row, progress=state)
        if state['step'] != saved_step:                          # paused between two saves: keep what was read
            model.judge(tune)
            state.update(quantities(model, config))
            if getattr(model.model, 'net', None) is not None:
                refresh_graph(model.model.net)
                state['network_stopped'] = bool(model.network_done)
            state['validation_nll'] = measure(model, judge, kinds, state)
            state['validation_perplexity'] = math.exp(state['validation_nll'])
            state['best_validation_nll'] = min(state['best_validation_nll'], state['validation_nll'])
            previous = save(root_checkpoints, model, state, identity)
            store.update(identifier, checkpoint=previous.name)
            pause_row = {key: value for key, value in state.items()
                         if key not in ('network_trace', 'network_races', 'network_graph', 'network_concepts')}
            store.record(identifier, state['step'], pause_row, progress=state)
            retain_with_milestones(root_checkpoints, milestone=config.get('milestone_steps', 0))
        store.update(identifier, status='completed' if state['step'] >= config['total_steps'] else 'paused',
                     pause=0, progress=state, error=None)
    except PreparationPaused:
        store.update(identifier, status='paused', pause=0, error=None)
    except Exception as exc:
        store.update(identifier, status='failed', error=str(exc), pause=0)
        raise


def generate(store, job, request, directory):
    """Continue a prompt with a checkpoint: the result in the shape the generation page reads."""
    from transformers import AutoTokenizer
    if job['config'].get('architecture') == 'tabular-next':
        from .tabular_trainer import generate_tabular
        return generate_tabular(store, job, request, directory)
    from .concept_lm import load
    from .media import readable
    from .probes import chat_prompt, stop_tokens
    model, state = load(directory)
    tokenizer = AutoTokenizer.from_pretrained(str(store.directory('jobs', job['id'])/'tokenizer'), local_files_only=True,
                                              trust_remote_code=False)
    chat = request.get('chat', False)
    ids = tokenizer(chat_prompt(request['prompt']) if chat else request['prompt'])['input_ids']
    if not ids:
        raise ValueError('Prompt vuoto.')
    stop = set(stop_tokens(tokenizer)) if chat else (set() if request.get('full_length') else {tokenizer.eos_token_id})
    started = time.perf_counter()
    produced = model.generate(ids, request['max_new_tokens'], stop=stop, temperature=request['temperature'], seed=request['seed'])
    elapsed = time.perf_counter()-started
    statistics = model.nbytes()
    return dict(text=readable(tokenizer, produced), checkpoint=request['checkpoint'], step=state['step'],
                generated_tokens=len(produced), seconds=elapsed, tokens_per_second=len(produced)/max(elapsed, 1e-6),
                cache_dense_layers_bytes=0, cache_acan_layers_bytes=statistics, cache_total_bytes=statistics,
                dense_gqa_reference_bytes=None, cache_reduction_fraction=None, cache_tokens=len(ids)+len(produced),
                explanations=[], layer_inspection=None, gpu_peak_bytes=None, concept_model=True,
                concepts_per_level=model.concepts())


def evaluate(store, job, request, directory, check):
    """The error on the test documents (never counted, never used to choose the weights)."""
    from .concept_lm import load
    from .corpus_data import Blocks
    tabular = job['config'].get('architecture') == 'tabular-next'
    if tabular:
        from .tabular_trainer import load_tabular_checkpoint
        model, state = load_tabular_checkpoint(directory)
    else:
        model, state = load(directory)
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
                   block_indices=blocks.evaluation_indices('test', limit), step=state['step'], concept_model=not tabular,
                   tabular_model=tabular)
    tokenizer_path = folder/'tokenizer'
    if tokenizer_path.exists():                                 # the error of text, images and videos, audio apart
        from transformers import AutoTokenizer
        from .media import error_by_kind, token_kinds
        kinds = token_kinds(AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True))
        quality['by_kind'] = error_by_kind(every, np.concatenate(targets), kinds)
    performance = []
    tokens = blocks.tokens['test']  # keep multi-GB test files memory-mapped
    for length in request.get('context_lengths', ()):
        check()
        prompt = np.resize(tokens, length) if length > len(tokens) else tokens[:length]   # longer than the test text: repeated
        started = time.perf_counter()
        if tabular:
            cursor = model.cursor(prompt)
            cursor.distribution()
        else:
            cursor = model.prediction_cursor(prompt)
        reading = time.perf_counter()-started
        new_tokens = int(request.get('new_tokens', 16))
        started = time.perf_counter()
        if tabular:
            for _ in range(new_tokens):
                cursor.observe(int(np.argmax(cursor.distribution())), remember=False)
        else:
            model.generate((), new_tokens, temperature=0., cursor=cursor)
        writing = time.perf_counter()-started
        memory = model.nbytes()
        performance.append(dict(prompt_tokens=length, new_tokens=new_tokens, prefill_seconds=reading,
                                prefill_tokens_per_second=length/max(reading, 1e-9), decode_seconds=writing,
                                decode_tokens_per_second=new_tokens/max(writing, 1e-9),
                                cache=dict(dense_layers=0, acan_layers=memory, total=memory)))
    quality['performance'] = performance
    return quality
