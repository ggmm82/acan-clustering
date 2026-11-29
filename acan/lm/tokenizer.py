"""The tokenizer of a queue of the concept network.

It is learned on an equal share of every text of the queue (byte-level BPE, so any character can be written), with
the tokens of the conversation format (``<|endoftext|>``, ``<|im_start|>``, ``<|im_end|>``) and those of images,
sounds and videos (acan/lm/media.py). Learned on Italian, English and code together, none of them pays the extra
tokens of a tokenizer built for another.
"""
import hashlib
import json
from pathlib import Path
import shutil

SPECIAL = ['<|endoftext|>', '<|im_start|>', '<|im_end|>']
SAMPLE_BYTES = 200*1024*1024


def _texts(path, limit=SAMPLE_BYTES):
    """Up to ``limit`` bytes of text of a corpus (JSONL ``text`` fields or plain text), media tokens left out."""
    import re
    read = 0
    with open(path, encoding='utf-8', errors='replace') as stream:
        for line in stream:
            read += len(line)
            if read > limit:
                break
            text = line
            if line.startswith('{'):
                try:
                    record = json.loads(line)
                    text = record.get('text', '') if isinstance(record, dict) else ''
                except ValueError:
                    pass
            text = re.sub(r'<\|[a-z/]{1,6}\d{0,3}\|>', ' ', text)      # pixels and samples are tokens of their own
            if text.strip():
                yield text


def _training_texts(path, name, limit):
    """Use the same document boundaries, deduplication and split as the token files."""
    from .research_data import document
    seen = set()
    with open(path, 'rb') as stream:
        while stream.tell() < limit:
            item = document(stream, name.lower().endswith('.jsonl'))
            if item is None:
                return
            text, role = item
            digest = hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            if role == 'train' or (role is None and int(digest[:8], 16)%100 < 80):
                yield text


def train_tokenizer(corpora, directory, vocabulary=32000, training_names=None):
    """Byte-level BPE learned on an equal share of every corpus; saved so that ``AutoTokenizer`` loads it.

    ``corpora`` is a path or a list of paths: with Italian, English and code in the first texts of a
    queue, each gets its own frequent pieces. The conversation markers and the media tokens
    (acan/lm/media.py) are added whole.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    from .media import TOKENS
    paths = [corpora] if isinstance(corpora, (str, Path)) else list(corpora)
    share = SAMPLE_BYTES//max(len(paths), 1)

    def texts():
        for i, path in enumerate(paths):
            yield from (_training_texts(path, training_names[i], share) if training_names else _texts(path, share))
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocabulary, special_tokens=SPECIAL+TOKENS, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator(texts(), trainer=trainer)
    wrapped = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token='<|endoftext|>', pad_token='<|endoftext|>',
                                      additional_special_tokens=SPECIAL[1:]+TOKENS)
    directory = Path(directory)
    temporary = directory.with_name(directory.name+'.tmp')
    shutil.rmtree(temporary, ignore_errors=True)
    wrapped.save_pretrained(temporary)
    shutil.rmtree(directory, ignore_errors=True)
    temporary.rename(directory)
    return directory


def _hashes(directory):
    return {item.name: hashlib.sha256(item.read_bytes()).hexdigest() for item in sorted(Path(directory).iterdir()) if item.is_file()}


def resolve(store, job, options):
    """The tokenizer of a queue: learned on its texts, or the one of the previous item of the queue."""
    from .store import atomic_json
    directory = store.directory('jobs', job['id'])
    folder, recorded = directory/'tokenizer', directory/'base.json'
    if recorded.exists() and folder.exists():
        base = json.loads(recorded.read_text())
        if _hashes(folder) != base['files_sha256']:
            raise ValueError('Tokenizer del progetto modificato: ripristinare il backup.')
        return str(folder), base
    if options.get('warm_start'):
        from .concept_trainer import previous_checkpoint
        source = previous_checkpoint(store, job).parent.parent/'tokenizer'
        if not source.exists():
            raise ValueError('Il testo precedente della coda non ha un tokenizer: ripristinare il backup.')
        shutil.copytree(source, folder, dirs_exist_ok=True)
    else:
        # Learned on every text of the queue known now, an equal share each (only its own text otherwise).
        series = options.get('series') or {}
        ids = [options['corpus_id']]
        if series.get('id'):
            members = sorted((other for other in store.jobs(job['owner']) if (other['config'].get('series') or {}).get('id') == series['id']),
                             key=lambda other: other['config']['series']['order'])
            ids = list(dict.fromkeys(other['config']['corpus_id'] for other in members)) or ids
        corpora = [store.corpus(identifier, job['owner'], ready=True) for identifier in ids]
        paths = [store.directory('corpora', item['id'])/'corpus' for item in corpora]
        names = [item['name'] for item in corpora]                  # the training part of each text only
        train_tokenizer(paths, folder, options.get('vocabulary', 32000), training_names=names)
    hashes = _hashes(folder)
    # recorded as by the earlier versions, so that the checkpoints of a queue keep their identity
    base = dict(repo='acan-native', revision='tokenizer-'+hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16],
                native=True, size=options.get('native_size'), files_sha256=hashes)
    atomic_json(recorded, base)
    return str(folder), base
