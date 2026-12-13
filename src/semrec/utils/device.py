"""Device selection and hardware description."""

from __future__ import annotations

import platform

import torch


def pick_device(preferred: str = "auto") -> torch.device:
    """Resolve ``auto`` to cuda > mps > cpu; otherwise honour the explicit choice."""
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_hardware() -> dict[str, str]:
    """Hardware string recorded next to every latency number (§9.2)."""
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available():
        info["gpu"] = "Apple MPS"
    else:
        info["gpu"] = "none (CPU)"
    info["torch"] = torch.__version__
    return info
