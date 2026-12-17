"""Whether the worker can learn on the GPU and how much memory it can use."""

import logging
import os
from functools import lru_cache


@lru_cache(maxsize=1)
def memory_mb():
    """Physical memory visible to the worker, in MiB (0 when it cannot be read)."""
    try:
        with open('/proc/meminfo', encoding='ascii') as stream:
            for line in stream:
                if line.startswith('MemTotal:'):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    try:
        return int(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') // (1 << 20))
    except (ValueError, OSError, AttributeError):
        return 0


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
