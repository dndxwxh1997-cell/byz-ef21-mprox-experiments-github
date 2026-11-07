"""Shared numerical timing and buffer helpers; the original MNIST CNN has no BN."""

from contextlib import contextmanager
import torch
from torch import nn


def sync_device(device):
    """Synchronize CUDA before/after wall-time intervals; CPU is a no-op."""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@contextmanager
def preserve_bn_buffers(model):
    """Restore only persistent BN buffers, including on failed forward/backward.

    This does not freeze normalization, affine gradients, or the train/eval
    flag. The caller explicitly calls model.train() for stochastic gradients.
    """
    snapshots = []
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            for name in ("running_mean", "running_var", "num_batches_tracked"):
                value = getattr(module, name)
                snapshots.append((module, name, None if value is None else value.detach().clone()))
    try:
        yield
    finally:
        with torch.no_grad():
            for module, name, saved in snapshots:
                current = getattr(module, name)
                if saved is None:
                    module._buffers[name] = None
                elif current is None:
                    module._buffers[name] = saved
                else:
                    current.copy_(saved)
