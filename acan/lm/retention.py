"""Keep the best immutable checkpoint outside the rolling latest-three window.

This changes retention only; the attention/trainer/checkpoint format and their
existing compatibility contract remain untouched.
"""
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import uuid
from .store import atomic_json, sync_directory


def _link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def protect(root, name):
    root = Path(root)
    if not name or Path(name).name != name:
        raise ValueError('Checkpoint non valido.')
    source = root / name
    if not (source / 'manifest.json').is_file() or not (source / 'state.json').is_file():
        return None
    try:
        state = json.loads((source / 'state.json').read_text())
    except FileNotFoundError:
        return None  # rolling retention removed a stale scan entry
    loss = state.get('validation_nll')
    if not isinstance(loss, (int, float)) or not math.isfinite(loss):
        return None
    with (root / '.best.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pointer = root / 'best.json'
        previous = json.loads(pointer.read_text()) if pointer.exists() else None
        if previous and previous['validation_nll'] <= loss and (root/previous['name']/'manifest.json').exists():
            return previous
        from .checkpoints import verify
        try:
            verify(source)
        except FileNotFoundError:
            return previous
        temporary = root / ('.best-'+uuid.uuid4().hex+'.tmp')
        destination = root / ('best-'+uuid.uuid4().hex)
        try:
            shutil.copytree(source, temporary, copy_function=_link_or_copy)
            sync_directory(temporary)
            os.replace(temporary, destination)
            sync_directory(root)
            value = dict(name=destination.name, source=name, step=state['step'], validation_nll=float(loss))
            atomic_json(pointer, value)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        for old in root.glob('best-*'):
            if old.is_dir() and old != destination:
                shutil.rmtree(old)
        sync_directory(root)
        return value


def protect_available(root):
    root = Path(root)
    # For older projects, recover the best of the checkpoints that still exist.
    # A checkpoint already deleted by a previous release cannot be recovered.
    for directory in sorted(root.glob('step-*')):
        if (directory/'manifest.json').exists():
            try:
                protect(root,directory.name)
            except (FileNotFoundError,ValueError):
                # An incompatible historical checkpoint remains listed for
                # inspection; it must not break the entire workspace listing.
                continue


def retain_with_milestones(root, keep=3, milestone=0):
    """The latest ``keep`` checkpoints stay; with ``milestone``, one every that many steps is kept for good.

    Kept here, not in checkpoints.py: that file is part of the contract every checkpoint is verified
    against, and changing it would make every saved project unreadable.
    """
    from . import checkpoints
    root = Path(root)
    if milestone:
        for directory in sorted(root.glob('step-*'), reverse=True)[keep:]:
            step = int(directory.name.split('-')[1])
            if step and step % milestone == 0:
                os.replace(directory, directory.with_name('milestone-'+directory.name[len('step-'):]))
    checkpoints.retain(root, keep)


def prune(root, keep=1, milestones=False, current=None):
    """Give back the space of the copies a project no longer needs: the best and the newest stay.

    The best copy (``best-*``) is never touched and the newest ``keep`` copies ``step-*`` stay, as
    the checkpoint in use (``current``). Unless ``milestones`` asks to keep them, the
    ``milestone-*`` copies go too, and they are the many. A project at work is not pruned here:
    the caller checks that it is paused or finished. Returns what was removed and its bytes.
    """
    root = Path(root)
    keep = max(int(keep), 1)

    def size(path):
        return sum(item.stat().st_size for item in path.rglob('*') if item.is_file())

    removed, freed = [], 0
    newer = sorted((path for path in root.glob('step-*') if path.is_dir()), reverse=True)
    for directory in newer[keep:]:
        if directory.name == current:
            continue
        freed += size(directory)
        shutil.rmtree(directory, ignore_errors=True)
        removed.append(directory.name)
    if not milestones:
        for directory in root.glob('milestone-*'):
            if directory.is_dir() and directory.name != current:
                freed += size(directory)
                shutil.rmtree(directory, ignore_errors=True)
                removed.append(directory.name)
    if removed:
        sync_directory(root)
    return dict(removed=removed, bytes=freed)
