"""Owned subprocess CLI; a signal requests a checkpointed pause, never a reset."""
import argparse
import os
import signal
import threading


def training_architecture(architecture):
    """The architectures the training worker knows: the tabular model and the saved concept model."""
    return architecture in ('concepts', 'tabular-next')


def main():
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
