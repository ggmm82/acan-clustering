"""Owned subprocess CLI; a signal requests a checkpointed pause, never a reset."""
import argparse
import os
import signal
import threading
from pathlib import Path


def _effective_cpu_quota():
    """Return container cgroup v2/v1 CPU quota if bounded, else host os.cpu_count()."""
    try:
        raw = Path('/sys/fs/cgroup/cpu.max').read_text().strip().split()
        if len(raw) >= 2 and raw[0] != 'max':
            quota, period = int(raw[0]), max(int(raw[1]), 1)
            if quota > 0:
                return max(1, int(round(quota / period)))
    except OSError:
        pass
    try:
        quota = int(Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').read_text().strip())
        period = max(int(Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us').read_text().strip()), 1)
        if quota > 0:
            return max(1, int(round(quota / period)))
    except OSError:
        pass
    return max(1, int(os.cpu_count() or 1))


def _configure_blas_threads():
    """Set BLAS/OpenMP/PyTorch threads from ACAN_LM_THREADS or cgroup CPU quota (capped at 32) before NumPy/Torch load."""
    explicit = os.environ.get('ACAN_LM_THREADS', '').strip()
    if explicit.isdigit() and int(explicit) > 0:
        threads = str(min(int(explicit), 64))
        for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
            os.environ[var] = threads
        return int(threads)
    threads = str(max(1, min(_effective_cpu_quota(), 32)))
    for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(var, threads)
    return int(threads)


def training_architecture(architecture):
    """The unified ACAN 15.0 architecture supported by the training worker."""
    return architecture == 'tabular-next'


def main():
    _configure_blas_threads()
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--job', required=True)
    parser.add_argument('--lease-fd', type=int, required=True)
    parser.add_argument('--kind', choices=['train','generate','evaluate','build'], default='train')
    parser.add_argument('--generation')
    args = parser.parse_args()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    try:
        if args.kind == 'train':
            from .store import Store
            options=Store(args.root).job(args.job)['config']
            if not training_architecture(options.get('architecture')):     # a project of a model that is no longer part of the product
                Store(args.root).update(args.job,status='failed',pause=0,
                                        error='Questo progetto usa un modello che non fa più parte del prodotto: crea una coda nuova.')
                return
            from .concept_trainer import run_training
            run_training(args.root, args.job, stop)
            os.close(args.lease_fd)                             # free the worker before the next project of a series
            args.lease_fd = None
            from .manager import continue_series
            from .store import Store
            continue_series(Store(args.root), args.job)
        elif args.kind=='build':
            from .dialogue_data import run_in_worker
            run_in_worker(args.root, args.generation, stop)
        elif args.kind=='evaluate':
            from .evaluation import evaluate_checkpoint
            evaluate_checkpoint(args.root,args.generation,stop)
        else:
            from .generation import generate
            generate(args.root, args.generation)
    finally:
        if args.lease_fd is not None:
            os.close(args.lease_fd)


if __name__ == '__main__':
    main()
