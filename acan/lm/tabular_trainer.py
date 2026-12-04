"""Trainer, checkpoint and generation for the pure tabular next-token architecture.

This is the new runtime path (``architecture='tabular-next'``): the old
``UnifiedConceptLM`` remains only for reading existing checkpoints.
"""

import json
import math
import os
import shutil
import time
import uuid
from pathlib import Path

import numpy as np

from . import checkpoints
from .store import atomic_json, digest_file, sync_directory
from .tabular_lm import TabularNextTokenModel, train_tabular_next_token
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


def _nll(model, docs, limit=2048):
    losses = []
    for doc in docs:
        if len(doc) < 2:
            continue
        steps = min(int(limit), len(doc) - 1)
        positions = np.unique(np.linspace(1, len(doc) - 1, steps).round().astype(np.int64))
        losses.append(model.logp(doc, positions))
    return float(np.concatenate(losses).mean()) if losses else float(math.log(max(model.encoder.vocabulary, 2)))


def _save_tabular_checkpoint(store, identifier, model, state, directory, identity):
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
    state['network']['bytes'] = int(os.path.getsize(final / 'model.pkl'))
    store.update(identifier, checkpoint=name, progress=state, status='running', error=None)
    return name


def run_tabular_training(store, identifier, job, config, directory, tokenizer, blocks, train, tune, judge,
                         piece, budget, identity, previous=None):
    """Learn the pure tabular model one piece at a time, continuing from the last checkpoint."""
    eos = tokenizer.eos_token_id
    max_context = int(config.get('tabular_context', config.get('concept_context', 1_048_576)) or 1_048_576)
    total = len(train)
    budget_tokens = int(config.get('tabular_max_tokens') or 0) or total
    total = min(total, budget_tokens)
    step_tokens = min(int(piece), int(config.get('tabular_step_rows') or 200_000))
    step_tokens = max(1, step_tokens)
    steps = max(1, math.ceil(total / step_tokens))
    if int(config.get('total_steps') or 0) != steps or int(config.get('concept_piece') or 0) != step_tokens:
        config['total_steps'] = steps
        config['concept_piece'] = step_tokens
        store.set_config(identifier, config)
    if previous:
        model, state = load_tabular_checkpoint(previous)
        start = int(state.get('step') or 0)
    else:
        model, state, start = None, dict(
            step=0, tokens_trained=0, device='cpu', identity=identity,
            model_contract='concept-pairs-v1/1', profile=config['routing_profile'],
            reading=dict(profile=config['routing_profile'], vocabulary=len(tokenizer)), dataset={},
            baseline_nll=None, validation_nll=None, best_validation_nll=None,
            budget_bytes=int(budget), network=dict(bytes=0, parameters=0, layers=0, groups=[]),
            concepts_per_level=[], concepts_used=[], layer_gates=[], tabular_next=True,
        ), 0
    state.update(tabular_next=True, total_steps=steps,
                 reading=dict(profile=config['routing_profile'], vocabulary=len(tokenizer)))
    store.update(identifier, status='running', progress=state, error=None)
    store.record(identifier, 0, {key: value for key, value in state.items() if key != 'structure'}, progress=state)
    save_steps = max(1, int(config.get('save_steps') or 10))

    for step in range(start + 1, steps + 1):
        if store.job(identifier)['pause']:
            if model is not None:
                _save_tabular_checkpoint(store, identifier, model, state, directory, identity)
            store.update(identifier, status='paused', progress=state)
            return model, state
        start_at, end_at = (step - 1) * step_tokens, min(step * step_tokens, total)
        docs = _documents(np.asarray(train[start_at:end_at], np.int64), eos, max_context, None)
        if not docs:
            continue

        def report(event):
            phase = event.get('phase', 'learning')
            state['structure'] = dict(phase=phase,
                                      done=int(event.get('concepts') if phase == 'levels' else (event.get('rows') or 0)),
                                      piece=0 if phase == 'levels' else int(event.get('total') or len(train)),
                                      concepts=event.get('concepts'))
            store.update(identifier, progress=state)

        if model is None:
            model = train_tabular_next_token(
                docs, len(tokenizer), embed_dim=int(config.get('tabular_start_dim', config.get('concept_start_dim', 32)) or 32),
                semantic=True, segments=int(config.get('tabular_feature_segments', config.get('concept_feature_segments', 32)) or 32),
                window=max_context, eos=eos, max_concepts=int(config.get('tabular_max_concepts', config.get('concept_max_concepts', 4096)) or 4096),
                seed=int(config.get('seed', 42)), decode_temperature=float(config.get('tabular_decode_temperature', 1.0) or 1.0),
                max_rows=None, progress=report,
            )
        else:
            model.partial_fit(docs, max_rows=None,
                              step=float(config.get('tabular_update_step', 0.5)), progress=report)
        evaluation = judge if judge else tune
        graph = model.graph(top=64) if hasattr(model, 'graph') else None
        if graph and graph.get('nodes'):
            state['network_graph'] = graph
            state['has_graph'] = True
        nll = _nll(model, evaluation)
        state.update(step=step, tokens_trained=int(state.get('tokens_trained') or 0) + int(sum(len(doc) - 1 for doc in docs)),
                     validation_nll=nll, best_validation_nll=min(nll, state.get('best_validation_nll') or nll))
        if state.get('baseline_nll') is None:
            state['baseline_nll'] = nll
        state.pop('structure', None)
        store.update(identifier, progress=state)
        store.record(identifier, step, {key: value for key, value in state.items() if key not in ('structure', 'network_graph')}, progress=state)
        if step % save_steps == 0 or step == steps:
            _save_tabular_checkpoint(store, identifier, model, state, directory, identity)
    state['step'] = steps
    store.update(identifier, status='completed', progress=state, error=None)
    return model, state



def load_tabular_checkpoint(directory):
    directory = Path(directory)
    model = TabularNextTokenModel.load(directory / 'model.pkl')
    state = json.loads((directory / 'state.json').read_text())
    return model, state


def generate_tabular(store, job, request, directory):
    """Generate text with a pure tabular checkpoint."""
    from transformers import AutoTokenizer
    from .media import readable
    from .probes import chat_prompt, stop_tokens
    model, state = load_tabular_checkpoint(directory)
    tokenizer = AutoTokenizer.from_pretrained(str(store.directory('jobs', job['id']) / 'tokenizer'),
                                              local_files_only=True, trust_remote_code=False)
    chat = request.get('chat', False)
    ids = tokenizer(chat_prompt(request['prompt']) if chat else request['prompt'])['input_ids']
    if not ids:
        raise ValueError('Prompt vuoto.')
    tokenizer_stop = set(stop_tokens(tokenizer)) if chat else (set() if request.get('full_length') else {tokenizer.eos_token_id})
    started = time.perf_counter()
    produced = model.generate(ids, request['max_new_tokens'])
    elapsed = time.perf_counter() - started
    size = int(os.path.getsize(Path(directory) / 'model.pkl'))
    return dict(text=readable(tokenizer, produced), checkpoint=request['checkpoint'], step=state['step'],
                generated_tokens=len(produced), seconds=elapsed,
                tokens_per_second=len(produced) / max(elapsed, 1e-6),
                cache_dense_layers_bytes=0, cache_acan_layers_bytes=size, cache_total_bytes=size,
                dense_gqa_reference_bytes=None, cache_reduction_fraction=None,
                cache_tokens=len(ids) + len(produced), explanations=[], layer_inspection=None,
                gpu_peak_bytes=None, concept_model=False, concepts_per_level=[])
