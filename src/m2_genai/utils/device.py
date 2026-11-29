"""Compute device selection for PyTorch."""

import torch


def get_torch_device(preferred: str | None = None) -> torch.device:
    """Return the best available PyTorch device (CUDA -> MPS -> CPU) unless overridden."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
