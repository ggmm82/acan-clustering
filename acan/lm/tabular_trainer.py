"""Trainer, checkpointing and generation for the unified ``ConceptModel`` Tabular Next-Token model.

Implements ``architecture='tabular-next'`` with:
* true pre-reading ``baseline_nll`` recorded at step 0,
* smooth intra-step sub-block telemetry (``structure``, ``network_trace``, speed, live NLL),
* incremental ``ConceptModel`` hierarchy discovery (splits, merges, residual layers) across steps and ``warm_start`` queues,
* ``retain_with_milestones`` checkpoint retention (``best.json``, milestones, disk protection),
* ``nll_by_kind`` breakdown, ``record_answers`` chat probes, and ``answer_paths.json`` walk generation.
"""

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
from .unified_concept_lm import _split_documents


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


def _fit_whole_corpus(store, identifier, config, directory, identity, train, bundles, bundle_offsets, total,
                      eos, max_context, vocab_size, calibration, evaluation, state, steps, tokenizer, kinds,
                      pause_requested):
    """One fit over the whole corpus: the tabular passes, reported as phases, resumable per pass.

    The text table is learned as the tabular model learns a table (the scale and the rows drawn, the
    scan, the levels, the sums over every row), not a piece at a time: the phase is the unit of
    progress, and the state saved after a pass (encoder, rows drawn, blocks of the scan) lets the
    next run go on from there. At the end the validation is measured once and the checkpoint kept.
    """
    from .concept_trainer import piece_from_bundles, record_answers

    fit_path = Path(directory) / 'fit_state.pkl'
    resume = load_fit_state(fit_path) if fit_path.is_file() else None
    limit = int(config.get('tabular_max_rows') or 0) or None
    documents = _documents(piece_from_bundles(train, bundles, bundle_offsets, 0, total), eos, max_context, limit)
    started = time.perf_counter()
    names = {'scale': 'scala e campione', 'scan': 'scansione dei blocchi',
             'levels': 'strati del grafo', 'finish': 'statistiche su tutte le righe'}

    def report(event):
        phase = event.get('phase')
        rows, piece = int(event.get('rows') or 0), int(event.get('total') or 0)
        elapsed = max(time.perf_counter() - started, 1e-3)
        state['structure'] = dict(phase=phase, done=rows, piece=piece, learned=rows, sub_step=1, sub_total=1,
                                  speed=(rows / elapsed) if rows else state.get('tokens_per_second'),
                                  live_nll=state.get('validation_nll'), seconds=elapsed,
                                  concepts=event.get('concepts'), label=names.get(phase, phase))
        state['tokens_trained'] = max(int(state.get('tokens_trained') or 0), rows)
        store.update(identifier, progress=state)
        if pause_requested():
            raise _Paused()

    def checkpoint(phase, snapshot):
        if phase in ('sample', 'scan'):
            save_fit_state(fit_path, snapshot)
        state['fit_phases'] = phase

    try:
        model = train_tabular_next_token(
            documents, vocab_size,
            embed_dim=int(config.get('tabular_start_dim', config.get('concept_start_dim', 32)) or 32),
            semantic=True, eos=eos,
            max_concepts=int(config.get('tabular_max_concepts', config.get('concept_max_concepts', 4096)) or 4096),
            seed=int(config.get('seed', 42)),
            decode_temperature=float(config.get('tabular_decode_temperature', 1.0) or 1.0),
            growth_every=int(config.get('tabular_growth_every', 200_000) or 0),
            symbol_keys=int(config.get('tabular_symbol_keys', 3) or 0),
            covariance=bool(config.get('tabular_covariance', False)),
            episodic=bool(config.get('tabular_episodic', True)),
            progress=report, calibration_sequences=calibration, resume=resume, checkpoint=checkpoint,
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
    trace.append([float(steps), round(nll, 4)])
    rows = int(sum(len(doc) - 1 for doc in documents))
    best_prev = state.get('best_validation_nll')
    state.update(step=steps, tokens_trained=rows, validation_nll=nll, validation_perplexity=ppl,
                 best_validation_nll=nll if best_prev is None else min(nll, float(best_prev)),
                 tokens_per_second=rows / max(time.perf_counter() - started, 1e-3),
                 memory_peak_bytes=max(int(state.get('memory_peak_bytes') or 0), mem_b),
                 process_peak_rss_kib=max(int(state.get('process_peak_rss_kib') or 0), mem_kib),
                 network_trace=trace[-512:], **desc)
    state.pop('structure', None)
    store.update(identifier, progress=state)
    store.record(identifier, steps, {key: value for key, value in state.items()
                                     if key not in ('structure', 'network_graph')}, progress=state)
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
    from .concept_trainer import corpus_bundles, piece_from_bundles, previous_checkpoint, record_answers
    from .media import token_kinds

    eos = tokenizer.eos_token_id
    vocab_size = len(tokenizer)
    kinds = token_kinds(tokenizer)
    pause_requested = should_pause if should_pause is not None else (lambda: bool(store.job(identifier)['pause']))

    max_context = int(config.get('tabular_context', config.get('concept_context', 1_048_576)) or 1_048_576)
    total = len(train)
    budget_tokens = int(config.get('tabular_max_tokens') or 0) or total
    total = min(total, budget_tokens)
    step_tokens = min(int(piece), int(config.get('tabular_step_rows') or 200_000))
    step_tokens = max(1, step_tokens)
    steps = max(1, math.ceil(total / step_tokens))
    if int(config.get('total_steps') or 0) != steps:
        config['total_steps'] = steps
        store.set_config(identifier, config)

    seed = int(config.get('seed', 42))
    bundles, bundle_offsets = (
        corpus_bundles(train, total, eos, seed)
        if steps > 1
        else ([(0, total)], np.array([0, total], dtype=np.int64))
    )

    evaluation = judge if judge else tune
    # Held-out rows: tune when judge exists, otherwise the evaluation slice itself. They never take
    # part in training, so they can also judge whether the concept structure may grow block by block.
    calibration = (tune if (judge and tune) else (evaluation or None)) if config.get('concept_network_growth', True) else None
    eval_batch = None

    if previous:
        model, state = load_tabular_checkpoint(previous)
        start = int(state.get('step') or 0)
        state['network_trace'] = _clean_saved_trace(state.get('network_trace'), step_tokens, max_step=start)
        with store.db() as db:
            db.execute('DELETE FROM metrics WHERE job=? AND step>?', (identifier, start))
        if model is not None and evaluation:
            eval_batch = model.prepare_eval_batch(evaluation, limit=2048)
    else:
        model, start = None, 0
        if config.get('warm_start'):
            src_cp = previous_checkpoint(store, job)
            if src_cp is not None and (Path(src_cp) / 'model.pkl').is_file():
                warm_model, _ = load_tabular_checkpoint(src_cp)
                if getattr(warm_model, 'vocabulary', 0) == vocab_size and getattr(warm_model, 'eos', 0) == eos:
                    model = warm_model
                    if evaluation:
                        eval_batch = model.prepare_eval_batch(evaluation, limit=2048)

        if model is not None:
            init_nll = (
                model.eval_batch_nll(eval_batch, kinds=kinds)
                if eval_batch is not None
                else _measure_nll(model, evaluation, kinds=kinds)
            )
        else:
            init_nll = float(math.log(max(vocab_size, 2)))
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
            best_validation_nll=init_nll if model is not None else None,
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
        if model is not None:
            state.update(model.describe(decode=tokenizer.decode))
            if eval_batch is not None:
                model.eval_batch_nll(eval_batch, kinds=kinds, state=state)
            else:
                _measure_nll(model, evaluation, kinds=kinds, state=state)

    state.update(
        tabular_next=True,
        total_steps=steps,
        reading=dict(profile=config['routing_profile'], vocabulary=vocab_size),
    )
    store.update(identifier, status='running', progress=state, error=None)
    if start == 0:
        store.record(identifier, 0, {k: v for k, v in state.items() if k not in ('structure', 'network_graph')}, progress=state)

    save_steps = max(1, int(config.get('save_steps') or 10))
    save_seconds = max(10, int(config.get('save_seconds') or 300))
    milestone_steps = int(config.get('milestone_steps') or 0)
    max_rows_opt = int(config.get('tabular_max_rows') or 0) or None
    last_save_time = time.monotonic()

    if config.get('architecture') == 'tabular-next' and model is None:
        return _fit_whole_corpus(store, identifier, config, directory, identity, train, bundles, bundle_offsets,
                                 total, eos, max_context, vocab_size, calibration, evaluation, state, steps,
                                 tokenizer, kinds, pause_requested)

    for step in range(start + 1, steps + 1):
        if pause_requested():
            if model is not None and state.get('step', 0) > 0:
                _save_tabular_checkpoint(store, identifier, model, state, directory, identity, milestone_steps)
            state.pop('structure', None)
            store.update(identifier, status='paused', progress=state)
            return model, state

        start_at, end_at = (step - 1) * step_tokens, min(step * step_tokens, total)
        raw_piece = piece_from_bundles(train, bundles, bundle_offsets, start_at, end_at)
        docs = _documents(raw_piece, eos, max_context, None)
        if not docs:
            continue

        piece_len = sum(len(d) - 1 for d in docs)
        # Measure prequential training NLL on a sample of the unread piece before learning it
        pre_train_nll = _measure_nll(model, docs[:16], limit=512) if model is not None else float(state['baseline_nll'])

        # Split large steps into balanced sub-blocks for smooth live progress and intra-step NLL trace
        n_subs = 1 if (piece_len < 60_000 or len(docs) < 4) else min(4, max(2, piece_len // 60_000))
        doc_splits = [list(chunk) for chunk in np.array_split(np.arange(len(docs)), n_subs) if len(chunk)]
        sub_total = len(doc_splits)

        step_t0 = time.perf_counter()
        done_in_step = 0
        base_trained = int(state.get('tokens_trained') or 0)
        live_nll = state.get('validation_nll')

        for sub_idx, idx_arr in enumerate(doc_splits, start=1):
            if pause_requested() and model is not None and sub_idx > 1:
                break
            sub_docs = [docs[int(i)] for i in idx_arr]
            sub_tokens = sum(len(d) - 1 for d in sub_docs)

            def report(event, _done=done_in_step, _sub=sub_idx):
                elapsed = max(time.perf_counter() - step_t0, 1e-3)
                cur_done = _done + int(event.get('rows') or 0)
                spd = cur_done / elapsed if cur_done > 0 else state.get('tokens_per_second')
                state['structure'] = dict(
                    phase='network',
                    done=min(cur_done, piece_len),
                    piece=piece_len,
                    learned=base_trained + min(cur_done, piece_len),
                    sub_step=_sub,
                    sub_total=sub_total,
                    speed=spd,
                    live_nll=live_nll,
                    seconds=elapsed,
                    concepts=event.get('concepts'),
                )
                store.update(identifier, progress=state)

            if model is None:
                model = train_tabular_next_token(
                    sub_docs,
                    vocab_size,
                    embed_dim=int(config.get('tabular_start_dim', config.get('concept_start_dim', 32)) or 32),
                    semantic=True,
                    eos=eos,
                    max_concepts=int(config.get('tabular_max_concepts', config.get('concept_max_concepts', 4096)) or 4096),
                    seed=seed,
                    decode_temperature=float(config.get('tabular_decode_temperature', 1.0) or 1.0),
                    growth_every=int(config.get('tabular_growth_every', 200_000) or 0),
                    symbol_keys=int(config.get('tabular_symbol_keys', 3) or 0),
                    covariance=bool(config.get('tabular_covariance', False)),
                    episodic=bool(config.get('tabular_episodic', True)),
                    max_rows=max_rows_opt,
                    progress=report,
                    calibration_sequences=calibration,
                    space_sequences=docs,
                )
                if evaluation:
                    eval_batch = model.prepare_eval_batch(evaluation, limit=2048)
            else:
                model.partial_fit(
                    sub_docs,
                    max_rows=max_rows_opt,
                    progress=report,
                    calibration_sequences=calibration,
                )

            done_in_step += sub_tokens
            elapsed = max(time.perf_counter() - step_t0, 1e-3)
            spd = done_in_step / elapsed
            if sub_idx < sub_total and evaluation:
                live_nll = (
                    model.eval_batch_nll(eval_batch)
                    if eval_batch is not None
                    else _measure_nll(model, evaluation, limit=2048)
                )
                frac_step = round(float(step - 1) + min(0.995, float(done_in_step) / float(max(piece_len, 1))), 4)
                trace = list(state.get('network_trace') or [])
                trace.append([frac_step, round(live_nll, 4)])
                state['network_trace'] = trace[-512:]
            desc_live = model.describe()
            morph_note = (desc_live['network_races'][-1]['choice'] if desc_live.get('network_races') else None)
            state['structure'] = dict(
                phase='network',
                done=done_in_step,
                piece=piece_len,
                learned=base_trained + done_in_step,
                sub_step=sub_idx,
                sub_total=sub_total,
                speed=spd,
                live_nll=live_nll,
                seconds=elapsed,
                morph_note=morph_note,
                network=desc_live.get('network'),
            )
            store.update(identifier, progress=state)

        step_elapsed = max(time.perf_counter() - step_t0, 1e-3)
        speed = done_in_step / step_elapsed

        nll = (
            model.eval_batch_nll(eval_batch, kinds=kinds, state=state)
            if eval_batch is not None
            else _measure_nll(model, evaluation, kinds=kinds, state=state)
        )
        ppl = float(math.exp(min(nll, 700.0)))
        best_prev = state.get('best_validation_nll')
        best_nll = nll if best_prev is None else min(nll, float(best_prev))
        mem_b, mem_kib = _rss_bytes()

        desc = model.describe(decode=tokenizer.decode)
        graph = model.graph(top=64, decode=tokenizer.decode)
        if graph and graph.get('nodes'):
            state['network_graph'] = graph
            state['has_graph'] = True

        new_total_tokens = base_trained + done_in_step
        trace = list(state.get('network_trace') or [])
        trace.append([float(step), round(nll, 4)])

        state.update(
            step=step,
            tokens_trained=new_total_tokens,
            training_nll=pre_train_nll,
            validation_nll=nll,
            validation_perplexity=ppl,
            best_validation_nll=best_nll,
            tokens_per_second=speed,
            memory_peak_bytes=max(int(state.get('memory_peak_bytes') or 0), mem_b),
            process_peak_rss_kib=max(int(state.get('process_peak_rss_kib') or 0), mem_kib),
            network_trace=trace[-512:],
            **desc,
        )
        if state.get('baseline_nll') is None:
            state['baseline_nll'] = nll
        state.pop('structure', None)
        store.update(identifier, progress=state)
        store.record(
            identifier,
            step,
            {key: value for key, value in state.items() if key not in ('structure', 'network_graph')},
            progress=state,
        )

        due_time = (time.monotonic() - last_save_time) >= save_seconds
        if step % save_steps == 0 or due_time or step == steps:
            _save_tabular_checkpoint(store, identifier, model, state, directory, identity, milestone_steps)
            last_save_time = time.monotonic()
            if config.get('chat_probes'):
                record_answers(directory, model, tokenizer, state, config.get('probe_prompts') or None)

    state['step'] = steps
    store.update(identifier, status='completed', progress=state, error=None)
    return model, state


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
