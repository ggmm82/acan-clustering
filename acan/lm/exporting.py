"""Standalone and Hugging Face Hub export of the unified ACAN 15.0 tabular next-token model (ConceptModel)."""
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import uuid
import zipfile

from . import checkpoints
from .store import digest_file


WEIGHTS_FILENAME = 'model.safetensors'

TABULAR_RUNTIME = (
    'concept_algebra.py',
    'core/scan.py',
    'core/category_table.py',
    'core/category_pairs.py',
    'core/conditional.py',
    'core/innovation.py',
    'core/perspectives.py',
    'core/discriminative.py',
    'core/concepts.py',
    'core/composition.py',
    'lm/tabular_text.py',
    'lm/tabular_lm.py',
)

TABULAR_GENERATE = '''"""Standalone next-token runtime for an ACAN 15.0 unified tabular checkpoint (safetensors)."""
import argparse
from pathlib import Path

from transformers import AutoTokenizer

from acan.lm.tabular_lm import TabularNextTokenModel


def main():
    parser = argparse.ArgumentParser(description='Continue a prompt with this ACAN 15.0 tabular model.')
    parser.add_argument('prompt', help='text to continue')
    parser.add_argument('--tokens', type=int, default=64, help='maximum new tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.6, help='sampling temperature (0 = greedy)')
    parser.add_argument('--seed', type=int, default=0, help='random seed for sampling')
    parser.add_argument('--chat', action='store_true', help='wrap prompt in the ACAN dialogue turn format')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    weights = root / 'model.safetensors'
    model = TabularNextTokenModel.load(weights)
    tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    text = f'<|im_start|>user\\n{args.prompt}<|im_end|>\\n<|im_start|>assistant\\n' if args.chat else args.prompt
    ids = tokenizer(text)['input_ids']
    if not ids:
        raise SystemExit('The prompt is empty.')
    stop = {tokenizer.eos_token_id}
    if args.chat:
        im_end = tokenizer.convert_tokens_to_ids('<|im_end|>')
        if isinstance(im_end, int) and im_end >= 0:
            stop.add(im_end)
    produced = model.generate(ids, args.tokens, stop=stop, temperature=args.temperature, seed=args.seed)
    print(tokenizer.decode(produced, skip_special_tokens=True))


if __name__ == '__main__':
    main()
'''


def queue_provenance(store, job):
    """The texts the model learned (the whole queue up to this one) with their sources and licences, when recorded."""
    series = job['config'].get('series') or {}
    members = [job]
    if series.get('id'):
        members = sorted((other for other in store.jobs(job['owner']) if (other['config'].get('series') or {}).get('id') == series.get('id')
                          and other['config']['series']['order'] <= series.get('order', 0)),
                         key=lambda other: other['config']['series']['order'])
    texts = []
    for member in members:
        corpus = store.corpus(member['config']['corpus_id'], job['owner'])
        recorded = store.directory('corpora', corpus['id']) / 'dialogue-source.json'
        sources = json.loads(recorded.read_text()).get('sources', {}) if recorded.exists() else None
        texts.append(dict(name=corpus['name'], sources=sources))
    return texts


def weights_license(texts):
    """A licence for the weights compatible with the data: share-alike if a source asks for it; «other» when unknown."""
    if any(text['sources'] is None for text in texts):
        return 'other'
    licences = ' '.join(source['license'] for text in texts for source in text['sources'].values())
    return 'cc-by-sa-4.0' if 'SA' in licences else 'cc-by-4.0'


def recorded_languages(texts):
    """Extract ISO language codes recorded in dialogue-source metadata, if available."""
    langs = []
    for text in texts:
        for source in (text.get('sources') or {}).values():
            for lang in (source.get('languages') or ()):
                code = str(lang).strip().lower()
                if code in ('it', 'en', 'fr', 'de', 'es', 'pt') and code not in langs:
                    langs.append(code)
    return langs


def test_error(store, job, model, tokenizer_dir, limit=64):
    """The error on the test documents of the text (never read, never used to decide), overall and by kind of token."""
    import numpy as np
    from transformers import AutoTokenizer
    from .corpus_data import Blocks
    from .media import error_by_kind, token_kinds
    folder = store.directory('jobs', job['id'])
    blocks = Blocks(folder, job['config']['sequence_length'], job['config']['seed'], job['config']['validation_batches'])
    pieces = (np.asarray(blocks._block('test', index), np.int64)
              for index in blocks.evaluation_indices('test', limit))
    values, targets = [], []
    for logp, y in model.score_documents(pieces):
        values.append(logp)
        targets.append(y)
    if not values:
        return None
    every = np.concatenate(values)
    kinds = token_kinds(AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True))
    return dict(nll=float(-every.mean()), tokens=int(len(every)), by_kind=error_by_kind(every, np.concatenate(targets), kinds))


def tabular_runtime_files():
    """The source files the checkpoint needs, so the exported folder runs without the ACAN package installed."""
    root = Path(__file__).resolve().parents[1]
    files = {'acan/__init__.py': b'"""Standalone ACAN 15.0 tabular runtime."""\n',
             'acan/core/__init__.py': b'', 'acan/lm/__init__.py': b''}
    files.update({'acan/' + name: (root / name).read_bytes() for name in TABULAR_RUNTIME})
    return files


def _fmt_size(nbytes):
    if not nbytes:
        return '—'
    for unit in ('B', 'KB', 'MB', 'GB'):
        if nbytes < 1024 or unit == 'GB':
            return f'{nbytes:.2f} {unit}' if unit != 'B' else f'{int(nbytes)} B'
        nbytes /= 1024.0
    return f'{nbytes:.2f} GB'


def tabular_card(job, state, config, texts, licence, test):
    """Canonical Hugging Face Model Card (README.md): YAML metadata, architecture, metrics, usage and provenance."""
    nll = state.get('validation_nll')
    levels = config.get('concepts_per_level') or []
    langs = recorded_languages(texts)
    disc_k = int(config.get('disc_concepts') or 0)
    disc_lv = int(config.get('disc_level') if config.get('disc_level') is not None else -1)
    disc_txt = (f'{disc_k:,} concepts (layer {disc_lv + 1})'
                if disc_k > 0 and disc_lv >= 0 else (f'{disc_k:,} concepts' if disc_k > 0 else 'disabled'))
    st_layers = int(config.get('state_layers') or 0)
    st_heads = int(config.get('state_heads') or 0)
    st_win = int(config.get('win_size') or 0)
    st_txt = (f'{st_layers} layers · {st_heads} heads (sliding window W={st_win} + unbounded gated state)'
              if st_layers > 0 else '—')

    lines = [
        '---',
        f'license: {licence}',
        'pipeline_tag: text-generation',
        'library_name: acan-tabular',
    ]
    if langs:
        lines.append('language:')
        lines.extend(f'- {code}' for code in langs)
    lines += [
        'tags:',
        '- acan',
        '- tabular-next',
        '- concept-model',
        '- safetensors',
        '- cpu',
        '---',
        '',
        '# ACAN 15.0 · Unified Tabular Concept Language Model (`ConceptModel`)',
        '',
        'This repository contains a standalone **ACAN 15.0** (`acan-unified-tabular-concept-model`) '
        'language model stored in pure **`model.safetensors`** format (zero pickle).',
        '',
        '## Architecture',
        '',
        'ACAN 15.0 unifies relational tabular learning and autoregressive language modeling in a **single** '
        'algebraic CPU engine (`ConceptModel`, pure NumPy/SciPy, no PyTorch autodiff required, no quadratic attention, '
        'no n-gram tables, no episodic copy cache):',
        '',
        '1. **Causal text-to-table encoding (`CausalTabularTextEncoder`):** maps each token position to a numeric '
        'causal row combining dual-role deviance coordinates, local lags, salience-gated multi-scale exponential '
        'traces, the unbounded whole-prefix mean, an autonomous cohesive **ConceptBank** (zero cross-concept decay), '
        'and frozen dual-orthogonal relational bindings.',
        '2. **Multi-layer hierarchical concept DAG:** discovers nested concept partitions online via Bayesian splits '
        'and paired 1-SE validation, accumulating exact additive sufficient statistics and sparse CSR category counts.',
        '3. **Multi-concept hierarchical & orthogonal readings:** combines hierarchical Dirichlet-smoothed leaf '
        'distributions with closed-form empirical-Bayes within-concept linear operators and complementary '
        'orthogonal conceptual perspectives.',
        '4. **Linear-time Hybrid Concept-State Attention + SwiGLU Concept-FiLM:** stacks `O(T)`-time, `O(1)`-memory '
        'Hybrid Concept-State layers (causal depthwise conv + exact sliding-window softmax heads with ALiBi slopes '
        '+ unbounded gated linear concept-state heads) fused with the multi-concept bank tail and modulated by the '
        'richest stable graph layer (`2..64` concepts) in a single vocabulary normalization via convex Newton-Fisher calibration.',
        '5. **Constant-memory streaming inference:** generation runs via an exact `O(1)`-memory causal cursor with '
        'floating-point parity to bulk evaluation across arbitrary document lengths.',
        '',
        '## Model Specifications',
        '',
        '| Property | Value |',
        '|---|---|',
        f"| Architecture | `ACAN 15.0` (`tabular-next`, `ConceptModel`) |",
        f"| Checkpoint format | `{config.get('checkpoint_format', 'acan-unified-tabular-concept-model/v11')}` (`{WEIGHTS_FILENAME}`) |",
        f"| Vocabulary size | {config.get('vocabulary', 0):,} tokens |",
        f"| Semantic target width (`L`) | {config.get('tabular_start_dim', 0)} columns ({config.get('table_columns', 0):,} total causal columns/row) |",
        f"| Causal horizons | {', '.join(config.get('horizon_names') or []) or '—'} |",
        f"| Multi-concept bank (`ConceptBank`) | {config.get('bank_slots', 0)} cohesive slots ({config.get('bank_width', 0)} cols) · relational binding {config.get('relation_width', 0)} cols |",
        f"| Hybrid Concept-State stack | {st_txt} |",
        f"| Hierarchical layers ({len(levels)}) | {' → '.join(f'{k:,}' for k in levels) if levels else '—'} |",
        f"| Total discovered concepts | {config.get('total_concepts', 0):,} |",
        f"| Conditional operator (`K_cond`) | {config.get('cond_concepts', 0):,} concepts |",
        f"| Concept-FiLM modulation | {disc_txt}"
        + (' · SwiGLU' if config.get('use_swiglu') else '')
        + (f" · frozen salient traces {tuple(config['sal_horizons'])}" if config.get('sal_horizons') else '')
        + ' |',
        f"| Total parameters | {config.get('parameters', 0):,} |",
        f"| Weights file size | {_fmt_size(config.get('weights_bytes', 0))} |",
        f"| Training tokens | {state.get('tokens_trained', 0):,} |",
        f"| Document context limit | {config.get('tabular_context', 0):,} tokens |",
        '',
        '## Evaluation Metrics',
        '',
        '| Split | NLL (nat/token) | Perplexity (PPL) | Notes |',
        '|---|---:|---:|---|',
    ]
    if nll is not None:
        lines.append(f'| Validation (reference) | {nll:.4f} | {math.exp(min(float(nll), 700.0)):.2f} | Final checkpoint reading |')
    if test:
        lines.append(f"| Held-out Test | {test['nll']:.4f} | {math.exp(min(float(test['nll']), 700.0)):.2f} | {test['tokens']:,} unseen tokens |")
    if test and test.get('by_kind'):
        lines += ['', '**Held-out Test NLL by token kind:**', '']
        for kind_name, info in test['by_kind'].items():
            lines.append(f"- `{kind_name}`: {info['nll']:.4f} nat/token ({100.0 * float(info.get('share', 0.0)):.1f}% of tokens)")

    lines += [
        '',
        '## Usage',
        '',
        '> **Note:** ACAN 15.0 is a custom pure-CPU algebraic model (`library_name: acan-tabular`), not a PyTorch '
        '`transformers` architecture, so it does not use `AutoModelForCausalLM`. The self-contained `acan/` runtime '
        'is bundled directly inside this repository.',
        '',
        '### Command Line',
        '',
        '```sh',
        'python -m pip install -r requirements.txt',
        'python generate.py "Ciao! Chi sei?" --tokens 64 --temperature 0.6 --seed 0 --chat',
        '```',
        '',
        '### Python API (Batch & Constant-Memory Streaming Cursor)',
        '',
        '```python',
        'from transformers import AutoTokenizer',
        'from acan.lm.tabular_lm import TabularNextTokenModel',
        '',
        f'model = TabularNextTokenModel.load("{WEIGHTS_FILENAME}")',
        'tokenizer = AutoTokenizer.from_pretrained(".", local_files_only=True)',
        'ids = tokenizer("Ciao, come stai?")["input_ids"]',
        'out_ids = model.generate(ids, max_new_tokens=64, temperature=0.6, seed=0)',
        'print(tokenizer.decode(out_ids, skip_special_tokens=True))',
        '```',
        '',
        '## Repository Files',
        '',
        f'- `{WEIGHTS_FILENAME}`: pure safetensors weights, concept statistics, CSR counts, perspectives and Concept-FiLM parameters (zero pickle).',
        '- `config.json`: structured model configuration and discovered hierarchy metadata.',
        '- `tokenizer.json` (and tokenizer metadata files): BPE tokenizer trained on the project corpus.',
        '- `acan/`: standalone ACAN 15.0 runtime modules (NumPy/SciPy).',
        '- `generate.py`: command-line inference script (`--tokens`, `--temperature`, `--seed`, `--chat`).',
        '- `requirements.txt`: Python dependencies (`numpy`, `scipy`, `pandas`, `safetensors`, `transformers`).',
        '- `export-manifest.json`: SHA-256 digest of every exported file for integrity verification.',
        '- `LICENSE-code`: MIT license for the bundled runtime code.',
        '',
        '## Training Data & Provenance',
        '',
    ]
    for text in texts:
        srcs = text.get('sources')
        if srcs:
            details = ', '.join(f"{name} ({info.get('license', 'unknown')})" for name, info in srcs.items())
            lines.append(f"- **{text['name']}**: {details}")
        else:
            lines.append(f"- **{text['name']}**: custom corpus (licence not recorded in project metadata)")
    lines += [
        '',
        '## Limitations & Intended Use',
        '',
        'This is a research algebraic concept language model trained on the corpora listed above. '
        'It has not undergone instruction RLHF or safety filtering and may generate inaccurate statements '
        'or reproduce fragments of its training data. Verify outputs before any downstream use.',
        '',
    ]
    return '\n'.join(lines)


def _checkpoint_format(model_path):
    """Inspect the format version string recorded inside the safetensors metadata tensor without loading weights."""
    from safetensors import safe_open
    try:
        with safe_open(str(model_path), framework='np') as handle:
            keys = set(handle.keys())
            key = 'tabular_concept_model.meta' if 'tabular_concept_model.meta' in keys else ('meta' if 'meta' in keys else None)
            if key is not None:
                return str(json.loads(handle.get_tensor(key).tobytes().decode('utf-8')).get('format') or '')
    except Exception:
        pass
    return 'acan-unified-tabular-concept-model/v11'


def _tabular_huggingface(store, job, name, snapshot, directory, exports, destination):
    """The tabular checkpoint as a canonical standalone / Hugging Face Hub zip archive."""
    from .tabular_trainer import load_tabular_checkpoint
    model_path = snapshot / 'model.pkl'
    model, state = load_tabular_checkpoint(snapshot)
    texts = queue_provenance(store, job)
    licence = weights_license(texts)
    test = test_error(store, job, model, directory / 'tokenizer')
    desc = model.describe() if hasattr(model, 'describe') else {}
    net = desc.get('network') or {}
    enc = getattr(model, 'encoder', None)
    target_dim = int(net.get('dim') or getattr(enc, 'target_dim', 0) or (model.embeddings.shape[1] if model.embeddings is not None else 0))
    c_levels = list(model.concepts())
    weights_bytes = int(model_path.stat().st_size)
    config = dict(
        model_type='acan-tabular',
        architectures=['TabularNextTokenModel'],
        acan_version='15.0.0',
        format='tabular-next',
        checkpoint_format=_checkpoint_format(model_path),
        weights_file=WEIGHTS_FILENAME,
        runtime='standalone',
        vocabulary=int(getattr(model, 'vocabulary', getattr(enc, 'vocabulary', 0))),
        eos_token_id=int(getattr(model, 'eos', 0)),
        tabular_context=int(job['config'].get('tabular_context', 1_048_576)),
        tabular_start_dim=target_dim,
        predictor_columns=int(net.get('predictor_columns') or 0),
        table_columns=int(net.get('table_columns') or 0),
        tabular_max_concepts=int(model.max_concepts),
        total_concepts=int(sum(c_levels)),
        concepts_per_level=c_levels,
        cond_concepts=int(net.get('cond_concepts') or 0),
        disc_concepts=int(net.get('disc_concepts') or 0),
        disc_level=int(net.get('disc_level') if net.get('disc_level') is not None else -1),
        use_swiglu=bool(net.get('use_swiglu', False)),
        sal_horizons=list(net.get('sal_horizons') or []),
        state_layers=int(net.get('state_layers') or 0),
        state_heads=int(net.get('state_heads') or 0),
        win_size=int(net.get('win_size') or 0),
        bank_slots=int(net.get('bank_slots') or 0),
        bank_width=int(net.get('bank_width') or 0),
        relation_width=int(net.get('relation_width') or 0),
        parameters=int(net.get('parameters') or 0),
        weights_bytes=weights_bytes,
        horizon_names=list(desc.get('horizon_names') or []),
        multiview=True,
    )
    del model, enc
    gc.collect()
    card = tabular_card(job, state, config, texts, licence, test)
    payloads = {'config.json': json.dumps(config, indent=2).encode(),
                'README.md': card.encode(),
                'generate.py': TABULAR_GENERATE.encode(),
                'requirements.txt': b'numpy>=1.24\nscipy>=1.10\npandas>=2.0\nsafetensors>=0.4\ntransformers>=4.40\n',
                'LICENSE-code': b'MIT License: the runtime in acan/ and generate.py.\n'}
    payloads.update(tabular_runtime_files())
    for item in sorted((directory / 'tokenizer').iterdir()):
        payloads[item.name] = item.read_bytes()
    files_sha256 = {WEIGHTS_FILENAME: digest_file(model_path)}
    files_sha256.update({key: hashlib.sha256(value).hexdigest() for key, value in payloads.items()})
    manifest = dict(format=1, checkpoint=name, files_sha256=files_sha256)
    temporary = exports / (uuid.uuid4().hex + '.tmp')
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            archive.write(model_path, WEIGHTS_FILENAME)
            for key, value in payloads.items():
                archive.writestr(key, value)
            archive.writestr('export-manifest.json', json.dumps(manifest, indent=2))
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def export_bundle(store, job, name):
    """Export a verified ACAN 15.0 unified tabular checkpoint as a standalone zip archive."""
    from .manager import snapshots
    if name not in {item['name'] for item in snapshots(store, job)}:
        raise ValueError('Checkpoint non disponibile: aggiorna la lista.')
    directory = store.directory('jobs', job['id'])
    snapshot = directory / 'checkpoints' / name
    checkpoints.verify(snapshot)
    if job['config'].get('architecture') != 'tabular-next':
        raise ValueError('Questo progetto usa un modello che non fa più parte di ACAN 15.0: non si può esportare.')
    exports = directory / 'exports'
    exports.mkdir(exist_ok=True)
    destination = exports / (name + '.zip')
    if destination.exists():
        return destination
    return _tabular_huggingface(store, job, name, snapshot, directory, exports, destination)


def export_huggingface(store, job, name):
    """Export a verified ACAN 15.0 unified tabular checkpoint for the Hugging Face Hub."""
    from .manager import snapshots
    if job['config'].get('architecture') != 'tabular-next':
        raise ValueError('La pubblicazione per Hugging Face è disponibile per il modello tabellare unificato ACAN 15.0.')
    if name not in {item['name'] for item in snapshots(store, job)}:
        raise ValueError('Checkpoint non disponibile: aggiorna la lista.')
    directory = store.directory('jobs', job['id'])
    snapshot = directory / 'checkpoints' / name
    checkpoints.verify(snapshot)
    exports = directory / 'exports'
    exports.mkdir(exist_ok=True)
    destination = exports / (name + '-huggingface.zip')
    if destination.exists():
        return destination
    return _tabular_huggingface(store, job, name, snapshot, directory, exports, destination)
