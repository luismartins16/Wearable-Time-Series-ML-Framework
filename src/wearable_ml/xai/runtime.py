from contextlib import nullcontext

import torch
from torch import nn


def requires_native_recurrent_backward(model: nn.Module, device: torch.device) -> bool:
    """Return whether eval-mode recurrent gradients require the native backend."""

    return bool(
        device.type == "cuda" and any(isinstance(module, nn.RNNBase) for module in model.modules())
    )


def gradient_backend_context(model: nn.Module, device: torch.device):
    """Preserve eval semantics while allowing recurrent input gradients on CUDA."""

    if requires_native_recurrent_backward(model, device):
        return torch.backends.cudnn.flags(enabled=False)
    return nullcontext()


def resolve_device(policy: str) -> torch.device:
    if policy == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA XAI requested but unavailable")
        return torch.device("cuda")
    if policy == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
