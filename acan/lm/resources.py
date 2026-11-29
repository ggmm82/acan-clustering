"""Whether the worker can learn on the GPU."""


import logging
from functools import lru_cache


@lru_cache(maxsize=1)
def cuda_usable():
    """Confirm that PyTorch can execute a kernel on the default GPU."""
    import torch

    if not torch.cuda.is_available():
        return False
    try:
        torch.ones(1, device='cuda').cpu()
    except RuntimeError as exc:
        logging.getLogger(__name__).warning('CUDA unavailable for training: %s', exc)
        return False
    return True
