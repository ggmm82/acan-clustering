"""Verified checkpoints: their contract, their identity and the checksum of every file (acan/lm/concept_lm.py writes them)."""
import hashlib
import json
from pathlib import Path
import shutil

from .store import digest_file, sync_directory


# The contract of the checkpoint format. It was the digest of the files that wrote and read the checkpoints of the
# networks grafted into language models (attention, grafting, trainer, data and this file); those networks are no
# longer part of the product, and the value stays the one every checkpoint saved so far carries, so that they keep
# being read. A change of the format is a new value here, on purpose.
CONTRACT = 'b43c8db4a1027a352ab8bf8a3b896116247b6a784e9989b18dfc7d00d17b2365'


def contract():
    return CONTRACT


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def verify(directory, expected=None):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest.get('format') != 1 or manifest.get('contract') != contract():
        raise ValueError('Checkpoint di un’altra versione: usare l’immagine worker che lo ha creato.')
    if expected is not None and manifest['identity'] != expected:
        raise ValueError('Checkpoint incompatibile con base, corpus, tokenizer o configurazione del training.')
    for name, checksum in manifest['sha256'].items():
        if Path(name).name != name or digest_file(directory / name) != checksum:
            raise ValueError('Checkpoint corrotto o incompleto: ' + name)
    if set(manifest['sha256']) not in ({'trainables.safetensors', 'optimizer.pt', 'state.json', 'rng.pt'}, {'model.pkl', 'state.json'}):
        raise ValueError('Elenco file checkpoint non valido.')
    return manifest


def latest(root, identity):
    candidates = sorted(Path(root).glob('step-*'), reverse=True)
    if not candidates:
        return None
    # Never silently fall back from a corrupt latest complete checkpoint.
    verify(candidates[0], identity)
    return candidates[0]


def retain(root, keep=3):
    directories = sorted(Path(root).glob('step-*'), reverse=True)
    for directory in directories[keep:]:
        shutil.rmtree(directory)
    sync_directory(root)


def for_resume(root, identity, saved_name=None, completed_steps=0):
    root = Path(root)
    if saved_name and (Path(saved_name).name != saved_name or not (root / saved_name).is_dir()):
        raise ValueError('Checkpoint registrato assente: ripristinare il backup. Non avvio un nuovo training da zero.')
    checkpoint = latest(root, identity)
    if checkpoint is None and (saved_name or completed_steps):
        raise ValueError('Stato appreso senza checkpoint disponibile: ripristinare il backup prima di continuare.')
    return checkpoint
