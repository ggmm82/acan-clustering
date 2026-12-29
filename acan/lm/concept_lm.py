"""Memory budget helpers and retired-checkpoint guard for the ACAN 15.0 generative worker."""
from pathlib import Path

OLD_CHECKPOINT = ('Questo checkpoint è stato salvato con un modello generativo precedente '
                  '(contatore di suffissi, rete a concetti o modello a coppie) che non fa più parte '
                  'del prodotto. Riaddestra il progetto con il modello tabellare unificato ACAN 15.0.')


def memory_limit():
    """Bytes the process may use: the memory of the machine, or the limit of its container if lower."""
    import os
    try:
        total = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    except (ValueError, OSError, AttributeError):
        total = 4 << 30
    for name in ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
        try:
            value = Path(name).read_text().strip()
        except OSError:
            continue
        if value.isdigit():
            total = min(total, int(value))
    return total


def default_budget():
    """Bytes for the statistics: a quarter of the memory the process may use, scaling with hardware RAM without a fixed cap."""
    return max(256 << 20, int(memory_limit() // 4))


def from_checkpoint_arrays(arrays, budget_bytes=None):
    """Refuse retired pre-ACAN-13 safetensors checkpoints with a clear migration message."""
    raise ValueError(OLD_CHECKPOINT)


def load(directory, expected=None, budget_bytes=None):
    """Load a verified unified ACAN 15.0 checkpoint or refuse retired legacy checkpoints."""
    from . import checkpoints
    directory = Path(directory)
    checkpoints.verify(directory, expected)
    if (directory / 'model.pkl').is_file():
        from .tabular_trainer import load_tabular_checkpoint
        return load_tabular_checkpoint(directory)
    raise ValueError(OLD_CHECKPOINT)
