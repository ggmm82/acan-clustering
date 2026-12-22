"""Standalone and Hub export of the unified ACAN 13 tabular next-token model (ConceptModel)."""
import hashlib
import json
import os
from pathlib import Path
import uuid
import zipfile

from . import checkpoints


TABULAR_RUNTIME = (
    'concept_algebra.py',
    'core/scan.py',
    'core/category_table.py',
    'core/category_pairs.py',
    'core/conditional.py',
    'core/concepts.py',
    'lm/tabular_text.py',
    'lm/tabular_lm.py',
)

TABULAR_GENERATE = '''"""Standalone next-token runtime for an ACAN 13 unified tabular checkpoint."""
import argparse
from pathlib import Path

from transformers import AutoTokenizer

from acan.lm.tabular_lm import TabularNextTokenModel


def main():
    parser = argparse.ArgumentParser(description='Continue a prompt with this ACAN 13 tabular model.')
    parser.add_argument('prompt', help='text to continue')
    parser.add_argument('--tokens', type=int, default=64, help='new tokens to write')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    model = TabularNextTokenModel.load(root / 'model.pkl')
    tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    ids = tokenizer(args.prompt)['input_ids']
    if not ids:
        raise SystemExit('The prompt is empty.')
    print(tokenizer.decode(model.generate(ids, args.tokens), skip_special_tokens=True))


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


def test_error(store, job, model, tokenizer_dir, limit=64):
    """The error on the test documents of the text (never read, never used to decide), overall and by kind of token."""
    import numpy as np
    from transformers import AutoTokenizer
    from .corpus_data import Blocks
    from .media import error_by_kind, token_kinds
    folder = store.directory('jobs', job['id'])
    blocks = Blocks(folder, job['config']['sequence_length'], job['config']['seed'], job['config']['validation_batches'])
    values, targets = [], []
    for index in blocks.evaluation_indices('test', limit):
        piece = np.asarray(blocks._block('test', index), np.int64)
        values.append(model.logp(piece, np.arange(1, len(piece))))
        targets.append(piece[1:])
    if not values:
        return None
    every = np.concatenate(values)
    kinds = token_kinds(AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True))
    return dict(nll=float(-every.mean()), tokens=int(len(every)), by_kind=error_by_kind(every, np.concatenate(targets), kinds))


def tabular_runtime_files():
    """The source files the checkpoint needs, so the exported folder runs without the ACAN package installed."""
    root = Path(__file__).resolve().parents[1]
    files = {'acan/__init__.py': b'"""Standalone ACAN 13 tabular runtime."""\n',
             'acan/core/__init__.py': b'', 'acan/lm/__init__.py': b''}
    files.update({'acan/' + name: (root / name).read_bytes() for name in TABULAR_RUNTIME})
    return files


def tabular_card(job, state, config, texts, licence, test):
    """README.md for the standalone tabular package: files, use, measures, sources and limits."""
    nll = state.get('validation_nll')
    levels = config.get('concepts_per_level') or []
    lines = ['---', f'license: {licence}', 'library_name: acan-tabular', 'tags:', '- acan', '- tabular-next', '---', '',
             '# ACAN 13.1 unified tabular next-token model (ConceptModel)', '',
             'A unified tabular language model: every text position is encoded solely as a pure numeric causal tabular row',
             '(exact dual-role PMI-vMF local lags, salience-weighted temporal traces, and unbounded document prefix)',
             'whose target basis is the bounded unit-sphere PMI-vMF vector of the next token, learned directly by',
             'ACAN ConceptModel as a multi-layer directed acyclic graph of general and fine concepts with closed-form',
             'within-concept conditional operators.', '',
             '## Files', '', '- `model.pkl`: the fitted ConceptModel tabular checkpoint (safetensors).',
             '- `tokenizer/`: the tokenizer learned on the training text.',
             '- `acan/`: the standalone ACAN tabular runtime modules.',
             '- `generate.py`: the command-line runtime.', '- `requirements.txt`: numpy, scipy, pandas, safetensors, transformers.', '',
             '## Run', '', '```sh', 'python -m pip install -r requirements.txt',
             'python generate.py "Ciao, come stai?" --tokens 64', '```', '',
             'The same code can be imported:', '', '```python', 'from acan.lm.tabular_lm import TabularNextTokenModel',
             'model = TabularNextTokenModel.load("model.pkl")', '```', '',
             '## Model', '', f"- vocabulary {config.get('vocabulary', '?'):,} tokens",
             f"- semantic target width L = {config.get('tabular_start_dim', '?')} columns, {config.get('total_concepts', config.get('tabular_max_concepts', '?')):,} discovered concepts",
             *([f"- hierarchical ConceptModel layers ({len(levels)}): {' -> '.join(str(k) for k in levels)}"] if levels else []),
             f"- trained on {state.get('tokens_trained', 0):,} tokens"]
    if nll is not None:
        lines.append(f'- validation NLL {nll:.4f} nats/token')
    if test:
        lines.append(f"- test NLL {test['nll']:.4f} nats/token on {test['tokens']:,} tokens")
    lines += ['', '## Training text and licence', '']
    for text in texts:
        lines.append(f"- {text['name']}: licence {text.get('sources') and 'recorded in the project' or 'not recorded'}")
    lines += ['', '## Limits', '', 'Research tabular ConceptModel language model learned on the texts listed above;',
              'it can reproduce pieces of its training text and was not filtered for safety.', '']
    return '\n'.join(lines)


def _tabular_huggingface(store, job, name, snapshot, directory, exports, destination):
    """The tabular checkpoint as a standalone/Hub zip: weights, tokenizer, config, runtime and model card."""
    from .tabular_trainer import load_tabular_checkpoint
    model, state = load_tabular_checkpoint(snapshot)
    texts = queue_provenance(store, job)
    licence = weights_license(texts)
    test = test_error(store, job, model, directory / 'tokenizer')
    desc = model.describe() if hasattr(model, 'describe') else {}
    net = desc.get('network') or {}
    enc = getattr(model, 'encoder', None)
    target_dim = int(net.get('dim') or getattr(enc, 'target_dim', 0) or (model.embeddings.shape[1] if model.embeddings is not None else 0))
    c_levels = list(model.concepts())
    config = dict(
        format='tabular-next',
        runtime='standalone',
        vocabulary=int(getattr(model, 'vocabulary', getattr(enc, 'vocabulary', 0))),
        tabular_context=int(job['config'].get('tabular_context', 1_048_576)),
        tabular_start_dim=target_dim,
        tabular_max_concepts=int(model.max_concepts),
        total_concepts=int(sum(c_levels)),
        concepts_per_level=c_levels,
        horizon_names=list(desc.get('horizon_names') or []),
        multiview=True,
    )
    card = tabular_card(job, state, config, texts, licence, test)
    payloads = {'model.pkl': (snapshot / 'model.pkl').read_bytes(),
                'config.json': json.dumps(config, indent=2).encode(),
                'README.md': card.encode(),
                'generate.py': TABULAR_GENERATE.encode(),
                'requirements.txt': b'numpy>=1.24\nscipy>=1.10\npandas>=2.0\nsafetensors>=0.4\ntransformers>=4.40\n',
                'LICENSE-code': b'MIT License: the runtime in acan/ and generate.py.\n'}
    payloads.update(tabular_runtime_files())
    for item in sorted((directory / 'tokenizer').iterdir()):
        payloads[item.name] = item.read_bytes()
    manifest = dict(format=1, checkpoint=name, files_sha256={key: hashlib.sha256(value).hexdigest()
                                                             for key, value in payloads.items()})
    temporary = exports / (uuid.uuid4().hex + '.tmp')
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for key, value in payloads.items():
                archive.writestr(key, value)
            archive.writestr('export-manifest.json', json.dumps(manifest, indent=2))
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def export_bundle(store, job, name):
    """Export a verified ACAN 13 unified tabular checkpoint as a standalone zip archive."""
    from .manager import snapshots
    if name not in {item['name'] for item in snapshots(store, job)}:
        raise ValueError('Checkpoint non disponibile: aggiorna la lista.')
    directory = store.directory('jobs', job['id'])
    snapshot = directory / 'checkpoints' / name
    checkpoints.verify(snapshot)
    if job['config'].get('architecture') != 'tabular-next':
        raise ValueError('Questo progetto usa un modello che non fa più parte di ACAN 13: non si può esportare.')
    exports = directory / 'exports'
    exports.mkdir(exist_ok=True)
    destination = exports / (name + '.zip')
    if destination.exists():
        return destination
    return _tabular_huggingface(store, job, name, snapshot, directory, exports, destination)


def export_huggingface(store, job, name):
    """Export a verified ACAN 13 unified tabular checkpoint for the Hugging Face Hub."""
    from .manager import snapshots
    if job['config'].get('architecture') != 'tabular-next':
        raise ValueError('La pubblicazione per Hugging Face è disponibile per il modello tabellare unificato ACAN 13.')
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
