"""Trainer, checkpointing and generation for the unified ``ConceptModel`` Tabular Next-Token model.

Implements ``architecture='tabular-next'`` with:
* true pre-reading ``baseline_nll`` recorded at step 0,
* smooth intra-step sub-block telemetry (``structure``, ``network_trace``, speed, live NLL),
* incremental ``ConceptModel`` hierarchy discovery (splits, merges, residual layers) across steps and ``warm_start`` queues,
* ``retain_with_milestones`` checkpoint retention (``best.json``, milestones, disk protection),
* ``nll_by_kind`` breakdown, ``record_answers`` chat probes, and ``answer_paths.json`` walk generation.
"""

import gc
import json
import math
import os
import resource
import shutil
import time
import uuid
from pathlib import Path

import numpy as np

from . import checkpoints
from .retention import protect, retain_with_milestones
from .store import atomic_json, digest_file, sync_directory
from .tabular_lm import TabularNextTokenModel, load_fit_state, save_fit_state, train_tabular_next_token


def _cap_trace(trace, limit=512):
    """Preserve the full 0..100% NLL trajectory by uniform downsampling when exceeding ``limit`` points."""
    if not trace or len(trace) <= limit:
        return list(trace or ())
    idx = np.unique(np.linspace(0, len(trace) - 1, int(limit)).round().astype(np.int64))
    return [trace[int(i)] for i in idx]


def _split_documents(ids, eos, longest=None):
    """Split a flat token stream on ``eos``, prepending ``eos`` to every document."""
    ids = np.asarray(ids, np.int64)
    if not len(ids):
        return []
    cuts = np.flatnonzero(ids == eos) + 1
    raw = np.split(ids, cuts)
    docs = [np.r_[eos, doc] for doc in raw if len(doc) >= 1]
    if longest is not None and longest > 2:
        chunked = []
        for doc in docs:
            if len(doc) <= longest:
                chunked.append(doc)
            else:
                for start in range(0, len(doc) - 1, longest - 1):
                    seg = doc[start:start + longest]
                    if len(seg) >= 2:
                        chunked.append(seg)
        return chunked
    return docs


def _documents(train, eos, max_context, limit=None):
    docs = [doc for doc in _split_documents(np.asarray(train, np.int64), eos, max_context) if len(doc) >= 2]
    if limit:
        kept, total = [], 0
        for doc in docs:
            kept.append(doc)
            total += len(doc) - 1
            if total >= limit:
                break
        return kept
    return docs


def _measure_nll(model, docs, limit=2048, kinds=None, state=None):
    values, targets = [], []
    for doc in docs:
        arr = np.asarray(doc, np.int64)
        if len(arr) < 2:
            continue
        steps = min(int(limit), len(arr) - 1)
        positions = np.unique(np.linspace(1, len(arr) - 1, steps).round().astype(np.int64))
        lp = model.logp(arr, positions)
        if len(lp):
            values.append(lp)
            targets.append(arr[positions])
    if not values:
        vocab = int(getattr(model, 'vocabulary', getattr(model.encoder, 'vocabulary', 2)))
        return float(math.log(max(vocab, 2)))
    every = np.concatenate(values)
    if kinds is not None and state is not None:
        from .media import error_by_kind
        state['nll_by_kind'] = error_by_kind(every, np.concatenate(targets), kinds)
    return float(-every.mean())


def _nll(model, docs, limit=2048):
    return _measure_nll(model, docs, limit=limit)


def _save_tabular_checkpoint(store, identifier, model, state, directory, identity, milestone_steps=0):
    root = Path(directory) / 'checkpoints'
    root.mkdir(parents=True, exist_ok=True)
    name = f"step-{state['step']:012d}-{time.time_ns():020d}-{uuid.uuid4().hex[:8]}"
    temporary, final = root / ('.' + name + '.tmp'), root / name
    temporary.mkdir()
    try:
        model.save(temporary / 'model.pkl')
        atomic_json(temporary / 'state.json', state)
        files = ['model.pkl', 'state.json']
        for filename in files:
            with (temporary / filename).open('rb') as stream:
                os.fsync(stream.fileno())
        manifest = dict(format=1, contract=checkpoints.contract(), identity=identity, step=state['step'],
                        sha256={filename: digest_file(temporary / filename) for filename in files})
        atomic_json(temporary / 'manifest.json', manifest)
        sync_directory(temporary)
        os.replace(temporary, final)
        sync_directory(root)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    size_bytes = int(os.path.getsize(final / 'model.pkl'))
    state.setdefault('network', {})['bytes'] = size_bytes
    state['statistics_bytes'] = size_bytes
    protect(root, name)
    retain_with_milestones(root, keep=3, milestone=int(milestone_steps or 0))
    store.update(identifier, checkpoint=name, progress=state, status='running', error=None)
    return name


def _rss_bytes():
    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return rss_kib * 1024, rss_kib


def _clean_saved_trace(trace, step_tokens, max_step=None):
    cleaned = []
    denom = float(max(step_tokens, 1))
    for item in (trace or ()):
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            x, y = float(item[0]), float(item[1])
        elif isinstance(item, dict) and item.get('nll') is not None:
            y = float(item['nll'])
            x = float(item['step']) if item.get('step') is not None else float(item.get('tokens') or 0) / denom
        else:
            continue
        if max_step is None or x <= float(max_step) + 1e-6:
            cleaned.append([round(x, 4), round(y, 4)])
    return cleaned


class _Paused(Exception):
    """The corpus fit stops at a chunk boundary: the state of the last pass is kept."""


def _training_pieces(train, total, eos, seed, max_context, steps, legacy=False):
    """Yield the original bundle ranges once, in shuffled order, on each pass."""
    from .concept_trainer import corpus_bundles, piece_from_bundles

    spans, offsets = (corpus_bundles(train, total, eos, seed, document_limit=None if legacy else max_context)
                      if steps > 1 else ([(0, total)], np.array([0, total])))

    def pieces():
        for a, b in spans:
            # Old sums and resume offsets require replaying the old order.
            # Only that format treated original offsets as shuffled offsets.
            yield piece_from_bundles(train, spans, offsets, a, b) if legacy else train[a:b]

    return pieces


def _fit_whole_corpus(store, identifier, config, directory, identity, train, total, blocks,
                      eos, max_context, vocab_size, calibration, evaluation, state, steps, tokenizer, kinds,
                      pause_requested, budget=None, warm_model=None, passes=1.0):
    """One fit over the whole corpus: bounded warmup + streaming pass(es), resumable and warm-startable.

    The text table is learned as the tabular model learns a table: incremental scale & predictive
    subspace warmup, initial hierarchy on the prefix, then exact additive sums over every row as
    the corpus is read, with online morphogenetic splits and redundancy merges judged on held-out
    rows. The state saved after each phase lets the next run go on from there, and a completed v11
    (or legacy v4–v10) checkpoint can warm-start the next corpus in a multi-corpus queue additively.
    """
    from .concept_trainer import calibration_pieces, record_answers

    passes = float(passes) if float(passes or 0.0) > 0.0 else 1.0
    n_passes = max(1, int(math.ceil(passes)))
    total_target = max(1, int(round(float(total) * passes))) if passes > 1.0 else int(total)

    fit_path = Path(directory) / 'fit_state.pkl'
    resume = load_fit_state(fit_path) if fit_path.is_file() else None
    if resume is None and warm_model is not None:
        resume = warm_model.to_continuation_state()
        warm_model = None
        gc.collect()
    if isinstance(resume, dict):
        res_rows = resume.get('rows')
        if res_rows is None and isinstance(resume.get('model'), dict):
            res_rows = resume['model'].get('rows')
        if res_rows is not None and total_target:
            max_at = float(steps) * min(1.0, float(int(res_rows)) / max(float(total_target), 1.0))
            cleaned = _clean_saved_trace(state.get('network_trace'), max(int(total_target // max(steps, 1)), 1), max_step=max_at)
            if cleaned:
                state['network_trace'] = cleaned
    cfg_limit = int(config.get('tabular_max_rows') or 0) or None
    limit = min(cfg_limit, total_target) if (cfg_limit and passes > 1.0) else (total_target if passes > 1.0 else cfg_limit)
    legacy = bool(resume and resume.get('codec') != 'profiles')
    base_seed = int(config.get('seed', 42))
    first_pieces = _training_pieces(train, total, eos, base_seed, max_context, steps, legacy)
    if not legacy:
        calibration = calibration_pieces(blocks, config['validation_batches']) or calibration
    profile_rows = 0

    def single_pass_documents():
        nonlocal profile_rows
        rows = 0
        for piece in first_pieces():
            for doc in _split_documents(np.asarray(piece, np.int32), eos, max_context):
                if len(doc) < 2:
                    continue
                if cfg_limit and rows + len(doc) - 1 > cfg_limit:
                    return
                rows += len(doc) - 1
                profile_rows = rows
                yield doc

    def documents():
        # Bootstrap reads a prefix while the training iterator is suspended.
        # Its position must never change the outer iterator's row budget.
        nonlocal profile_rows
        rows = 0
        for pass_idx in range(n_passes):
            pass_pieces = (first_pieces if pass_idx == 0
                           else _training_pieces(train, total, eos, base_seed + pass_idx * 1009, max_context, steps, legacy))
            for piece in pass_pieces():
                for doc in _split_documents(np.asarray(piece, np.int32), eos, max_context):
                    if len(doc) < 2:
                        continue
                    if limit and rows + len(doc) - 1 > limit:
                        return
                    rows += len(doc) - 1
                    profile_rows = rows
                    yield doc
    started = time.perf_counter()
    phase_clock = {'phase': None, 'started': started, 'rows': 0}
    names = {'profiles': 'profili dei simboli', 'scale': 'scala', 'levels': 'strati del grafo', 'learn': 'lettura e statistiche',
             'head': 'conteggio della testa'}

    def answers(model, rows, live=None):
        record_answers(directory, model, tokenizer,
                       dict(state, tokens_trained=max(int(state.get('tokens_trained') or 0), int(rows or 0)),
                            validation_nll=live if live is not None else state.get('validation_nll')),
                       config.get('probe_prompts') or None, rows=rows)

    def report(event):
        phase = event.get('phase')
        if phase is None:                          # a step of the search, not a phase of the fit
            return
        rows, piece = int(event.get('rows') or 0), int(event.get('total') or 0)
        if phase == 'profiles':
            # The codec sees a leading EOS too. Report original token rows.
            rows = profile_rows
            if time.perf_counter() - phase_clock.get('profile_report', 0.) < 1. and rows < total:
                return
            phase_clock['profile_report'] = time.perf_counter()
        if not piece and phase in ('profiles', 'scale', 'learn'):
            piece = int(total if phase == 'profiles' else (total_target or 0))
        now = time.perf_counter()
        if phase != phase_clock['phase']:
            phase_clock['phase'] = phase
            phase_clock['started'] = now
            phase_clock['rows'] = rows
        elapsed = max(now - started, 1e-3)
        phase_elapsed = max(now - phase_clock['started'], 1e-3)
        phase_rows = max(rows - phase_clock['rows'], 0)
        speed = (phase_rows / phase_elapsed) if phase_rows > 0 else (
            (rows / elapsed) if rows > 0 else state.get('tokens_per_second'))
        if any(key in event for key in ('columns', 'dim', 'horizons', 'bank_slots', 'bank_width', 'relation_width')):
            network = dict(state.get('network') or {})
            network.update(table_columns=int(event.get('columns') or network.get('table_columns') or 0),
                           dim=int(event.get('dim') or network.get('dim') or 0),
                           horizon_names=list(event.get('horizons') or network.get('horizon_names') or []))
            if event.get('bank_slots') is not None:
                network['bank_slots'] = int(event['bank_slots'])
            if event.get('bank_width') is not None:
                network['bank_width'] = int(event['bank_width'])
            if event.get('relation_width') is not None:
                network['relation_width'] = int(event['relation_width'])
            if event.get('bank_examples'):
                network['bank_examples'] = list(event['bank_examples'])
            state['network'] = network
        levels = event.get('levels')
        if levels:
            c_list = [int(count) for count in levels]
            state['concepts_per_level'] = c_list
            network = dict(state.get('network') or {})
            network.update(layers=len(c_list), groups=[(1, c) for c in c_list])
            if event.get('cond_concepts') is not None:
                network['cond_concepts'] = int(event['cond_concepts'])
            if event.get('disc_concepts') is not None:
                network['disc_concepts'] = int(event['disc_concepts'])
            if event.get('disc_level') is not None:
                network['disc_level'] = int(event['disc_level'])
            if event.get('use_swiglu') is not None:
                network['use_swiglu'] = bool(event['use_swiglu'])
            if event.get('sal_horizons') is not None:
                network['sal_horizons'] = [int(h) for h in event['sal_horizons']]
            if event.get('state_layers') is not None:
                network['state_layers'] = int(event['state_layers'])
            if event.get('state_heads') is not None:
                network['state_heads'] = int(event['state_heads'])
            if event.get('win_size') is not None:
                network['win_size'] = int(event['win_size'])
            state['network'] = network
        elif event.get('cond_concepts') is not None or event.get('disc_concepts') is not None:
            network = dict(state.get('network') or {})
            if event.get('cond_concepts') is not None:
                network['cond_concepts'] = int(event['cond_concepts'])
            if event.get('disc_concepts') is not None:
                network['disc_concepts'] = int(event['disc_concepts'])
            if event.get('disc_level') is not None:
                network['disc_level'] = int(event['disc_level'])
            if event.get('use_swiglu') is not None:
                network['use_swiglu'] = bool(event['use_swiglu'])
            if event.get('sal_horizons') is not None:
                network['sal_horizons'] = [int(h) for h in event['sal_horizons']]
            if event.get('state_layers') is not None:
                network['state_layers'] = int(event['state_layers'])
            if event.get('state_heads') is not None:
                network['state_heads'] = int(event['state_heads'])
            if event.get('win_size') is not None:
                network['win_size'] = int(event['win_size'])
            state['network'] = network
        if event.get('model_bytes') or event.get('parameters'):
            network = dict(state.get('network') or {})
            if event.get('model_bytes'):
                network['bytes'] = int(event['model_bytes'])
                state['statistics_bytes'] = int(event['model_bytes'])
            if event.get('parameters'):
                network['parameters'] = int(event['parameters'])
            state['network'] = network
        graph = event.get('graph')
        if graph and graph.get('nodes'):
            state['network_graph'] = graph
            state['has_graph'] = True
        live = event.get('live_nll')
        if live is not None:
            live_val = float(live)
            state['validation_nll'] = live_val
            state['validation_perplexity'] = float(math.exp(min(live_val, 700.0)))
            state['live_calibration_nll'] = live_val
            trace = list(state.get('network_trace') or [])
            at = float(steps) * min(1.0, float(rows) / max(float(total_target), 1.0)) if total_target else float(steps)
            trace.append([round(at, 4), round(live_val, 4)])
            state['network_trace'] = _cap_trace(trace, 512)
        mem_b, mem_kib = _rss_bytes()
        state['memory_peak_bytes'] = max(int(state.get('memory_peak_bytes') or 0), mem_b)
        state['process_peak_rss_kib'] = max(int(state.get('process_peak_rss_kib') or 0), mem_kib)
        shown_live = float(live) if live is not None else state.get('validation_nll')
        state['structure'] = dict(phase=phase, done=rows, piece=piece,
                                  learned=rows if phase != 'profiles' else state.get('tokens_trained', 0), sub_step=1, sub_total=1,
                                  speed=speed, live_nll=shown_live, seconds=elapsed,
                                  concepts=event.get('concepts'), levels=levels,
                                  cond_concepts=event.get('cond_concepts'),
                                  disc_concepts=event.get('disc_concepts'),
                                  disc_level=event.get('disc_level'),
                                  label=event.get('label') or names.get(phase, phase))
        if speed is not None:
            state['tokens_per_second'] = speed
        if phase in ('learn', 'head', 'done'):
            state['tokens_trained'] = max(int(state.get('tokens_trained') or 0), rows)
        store.update(identifier, progress=state)
        if pause_requested():
            raise _Paused()

    def checkpoint(phase, snapshot):
        if phase in ('scale', 'learn'):
            save_fit_state(fit_path, snapshot)
        state['fit_phases'] = phase

    base_cp = max(int(config.get('tabular_step_rows') or 200_000) * 5, 500_000)
    checkpoint_rows = (min(5_000_000, max(base_cp, total_target // 40)) if total_target > 40_000_000
                       else min(2_000_000, base_cp))
    raw_mc = config.get('tabular_max_concepts', config.get('concept_max_concepts', 0))
    max_concepts = 0 if raw_mc in (None, '') else int(raw_mc)
    try:
        model = train_tabular_next_token(
            documents, vocab_size,
            embed_dim=int(config.get('tabular_start_dim', config.get('concept_start_dim', 32)) or 32),
            eos=eos,
            max_concepts=max_concepts,
            memory_budget=int(budget) if budget else None,
            seed=base_seed,
            decode_temperature=float(config.get('tabular_decode_temperature', 1.0) or 1.0),
            covariance=bool(config.get('tabular_covariance', False)),
            refine_rows=int(config.get('tabular_refine_rows', 20_000) or 20_000),
            progress=report, calibration_sequences=calibration,
            space_sequences=(single_pass_documents if n_passes > 1 else None),
            resume=resume, checkpoint=checkpoint,
            checkpoint_rows=checkpoint_rows,
            decode=tokenizer.decode, answers=answers if config.get('chat_probes') else None,
        )
    except _Paused:
        state.pop('structure', None)
        store.update(identifier, status='paused', progress=state, error=None)
        return None, state
    eval_batch = model.prepare_eval_batch(evaluation, limit=2048) if evaluation else None
    nll = (model.eval_batch_nll(eval_batch, kinds=kinds, state=state) if eval_batch is not None
           else _measure_nll(model, evaluation, limit=2048, kinds=kinds, state=state))
    ppl = float(math.exp(min(nll, 700.0)))
    mem_b, mem_kib = _rss_bytes()
    desc = model.describe(decode=tokenizer.decode)
    graph = model.graph(top=64, decode=tokenizer.decode)
    if graph and graph.get('nodes'):
        state['network_graph'] = graph
        state['has_graph'] = True
    trace = list(state.get('network_trace') or [])
    # The final judge belongs to the checkpoint history. Joining it to
    # provisional calibration scores would draw a spurious last jump.
    state['trace_kind'] = 'calibration'
    rows = int(model.model.rows)
    state.update(step=steps, tokens_trained=rows, validation_nll=nll, validation_perplexity=ppl,
                 best_validation_nll=nll,
                 tokens_per_second=rows / max(time.perf_counter() - started, 1e-3),
                 memory_peak_bytes=max(int(state.get('memory_peak_bytes') or 0), mem_b),
                 process_peak_rss_kib=max(int(state.get('process_peak_rss_kib') or 0), mem_kib),
                 network_trace=_cap_trace(trace, 512), **desc)
    state.pop('structure', None)
    store.update(identifier, progress=state)
    store.record(identifier, steps, {key: value for key, value in state.items()
                                     if key not in ('structure', 'network_graph')}, progress=state)
    gc.collect()
    _save_tabular_checkpoint(store, identifier, model, state, directory, identity,
                             int(config.get('milestone_steps') or 0))
    if fit_path.is_file():
        fit_path.unlink()
    if config.get('chat_probes'):
        record_answers(directory, model, tokenizer, state, config.get('probe_prompts') or None)
    store.update(identifier, status='completed', progress=state, error=None)
    return model, state


def run_tabular_training(store, identifier, job, config, directory, tokenizer, blocks, train, tune, judge,
                         piece, budget, identity, previous=None, should_pause=None):
    """Learn the unified ``ConceptModel`` hierarchy piece by piece on causal tabular rows with exact additive statistics."""
    from .concept_trainer import previous_checkpoint
    from .media import token_kinds

    eos = tokenizer.eos_token_id
    vocab_size = len(tokenizer)
    kinds = token_kinds(tokenizer)
    pause_requested = should_pause if should_pause is not None else (lambda: bool(store.job(identifier)['pause']))

    max_context = int(config.get('tabular_context', config.get('concept_context', 1_048_576)) or 1_048_576)
    total = len(train)
    budget_tokens = int(config.get('tabular_max_tokens') or 0) or total
    total = min(total, budget_tokens)
    raw_passes = float(config.get('passes') or 0.0)
    passes = raw_passes if raw_passes > 0.0 else 1.0
    total_target = max(1, int(round(float(total) * passes))) if passes > 1.0 else int(total)
    step_tokens = min(int(piece), int(config.get('tabular_step_rows') or 200_000))
    step_tokens = max(1, step_tokens)
    steps = max(1, math.ceil(total_target / step_tokens))
    if int(config.get('total_steps') or 0) != steps:
        config['total_steps'] = steps
        store.set_config(identifier, config)

    evaluation = judge if judge else tune
    # Held-out rows: tune when judge exists, otherwise the evaluation slice itself. They never take
    # part in training, so they can also judge whether the concept structure may grow block by block.
    calibration = tune if (judge and tune) else (evaluation or None)

    fit_state_exists = (Path(directory) / 'fit_state.pkl').is_file()
    warm_model = None
    if previous:
        model, state = load_tabular_checkpoint(previous)
        start = int(state.get('step') or 0)
        state['network_trace'] = _clean_saved_trace(state.get('network_trace'), step_tokens, max_step=start)
        with store.db() as db:
            db.execute('DELETE FROM metrics WHERE job=? AND step>?', (identifier, start))
    else:
        model, start = None, 0
        if config.get('warm_start') and not fit_state_exists:
            src_cp = previous_checkpoint(store, job)
            if src_cp is not None and (Path(src_cp) / 'model.pkl').is_file():
                loaded_warm, _ = load_tabular_checkpoint(src_cp)
                if getattr(loaded_warm, 'vocabulary', 0) == vocab_size and getattr(loaded_warm, 'eos', 0) == eos:
                    warm_model = loaded_warm

        init_nll = (_measure_nll(warm_model, evaluation, kinds=kinds) if warm_model is not None and evaluation
                    else float(math.log(max(vocab_size, 2))))
        mem_b, mem_kib = _rss_bytes()
        state = dict(
            step=0,
            tokens_trained=0,
            device='cpu',
            identity=identity,
            model_contract='concept-pairs-v1/1',
            profile=config['routing_profile'],
            reading=dict(profile=config['routing_profile'], vocabulary=vocab_size),
            dataset={},
            baseline_nll=init_nll,
            validation_nll=init_nll,
            validation_perplexity=float(math.exp(min(init_nll, 700.0))),
            best_validation_nll=init_nll if warm_model is not None else None,
            training_nll=None,
            tokens_per_second=None,
            budget_bytes=int(budget),
            memory_peak_bytes=mem_b,
            process_peak_rss_kib=mem_kib,
            network=dict(bytes=0, parameters=0, layers=0, groups=[], view_names=[], view_shares=[]),
            concepts_per_level=[],
            concepts_used=[],
            layer_gates=[],
            network_races=[],
            network_trace=[[0.0, round(init_nll, 4)]],
            tabular_next=True,
        )
        if warm_model is not None:
            state.update(warm_model.describe(decode=tokenizer.decode))
            _measure_nll(warm_model, evaluation, kinds=kinds, state=state)
        elif fit_state_exists and isinstance(job.get('progress'), dict):
            prev_prog = job['progress']
            saved_trace = _clean_saved_trace(prev_prog.get('network_trace'), step_tokens)
            if saved_trace:
                state['network_trace'] = saved_trace
            for key in ('baseline_nll', 'validation_nll', 'validation_perplexity', 'best_validation_nll',
                        'tokens_trained', 'concepts_per_level', 'network', 'network_graph', 'has_graph',
                        'statistics_bytes'):
                if prev_prog.get(key) not in (None, [], {}):
                    state[key] = prev_prog[key]
            state['memory_peak_bytes'] = max(int(state['memory_peak_bytes']), int(prev_prog.get('memory_peak_bytes') or 0))
            state['process_peak_rss_kib'] = max(int(state['process_peak_rss_kib']), int(prev_prog.get('process_peak_rss_kib') or 0))

    state.update(
        tabular_next=True,
        trace_kind='calibration',
        total_steps=steps,
        reading=dict(profile=config['routing_profile'], vocabulary=vocab_size),
    )
    store.update(identifier, status='running', progress=state, error=None)
    if start == 0 and not fit_state_exists:
        store.record(identifier, 0, {k: v for k, v in state.items() if k not in ('structure', 'network_graph')}, progress=state)

    if model is not None:
        raise ValueError('Checkpoint del vecchio protocollo a passi: il modello ora si addestra in un solo fit '
                         'a blocchi sul corpus; avvia un nuovo progetto.')
    return _fit_whole_corpus(store, identifier, config, directory, identity, train, total, blocks,
                             eos, max_context, vocab_size, calibration, evaluation, state, steps,
                             tokenizer, kinds, pause_requested, budget=budget, warm_model=warm_model, passes=passes)


def load_tabular_checkpoint(directory):
    directory = Path(directory)
    model = TabularNextTokenModel.load(directory / 'model.pkl')
    state = json.loads((directory / 'state.json').read_text())
    return model, state


def generate_tabular(store, job, request, directory):
    """Generate text with a tabular-next checkpoint (respecting stop tokens, temperature and seed)."""
    from transformers import AutoTokenizer
    from .media import readable
    from .probes import chat_prompt, stop_tokens

    model, state = load_tabular_checkpoint(directory)
    tokenizer = AutoTokenizer.from_pretrained(
        str(store.directory('jobs', job['id']) / 'tokenizer'),
        local_files_only=True,
        trust_remote_code=False,
    )
    chat = bool(request.get('chat', False))
    ids = tokenizer(chat_prompt(request['prompt']) if chat else request['prompt'])['input_ids']
    if not ids:
        raise ValueError('Prompt vuoto.')
    tokenizer_stop = (
        set(stop_tokens(tokenizer))
        if chat
        else (set() if request.get('full_length') else {tokenizer.eos_token_id})
    )
    temperature = float(request.get('temperature', 0.0) or 0.0)
    seed = int(request.get('seed', 0) or 0)

    started = time.perf_counter()
    produced = model.generate(
        ids,
        int(request['max_new_tokens']),
        stop=tokenizer_stop,
        temperature=temperature,
        seed=seed,
    )
    elapsed = time.perf_counter() - started
    size = int(os.path.getsize(Path(directory) / 'model.pkl'))
    explanations = []
    if produced and hasattr(model, 'explain'):
        try:
            walk = model.explain(ids, produced, tokenizer.decode)
            if walk and walk.get('steps'):
                explanations = walk['steps'][:16]
        except Exception:
            explanations = []
    return dict(
        text=readable(tokenizer, produced),
        checkpoint=request['checkpoint'],
        step=state['step'],
        generated_tokens=len(produced),
        seconds=elapsed,
        tokens_per_second=len(produced) / max(elapsed, 1e-6),
        cache_dense_layers_bytes=0,
        cache_acan_layers_bytes=size,
        cache_total_bytes=size,
        dense_gqa_reference_bytes=None,
        cache_reduction_fraction=None,
        cache_tokens=len(ids) + len(produced),
        explanations=explanations,
        layer_inspection=None,
        gpu_peak_bytes=None,
        concept_model=True,
        concepts_per_level=model.concepts(),
    )
