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


def use_autocast(amp: bool, device: torch.device) -> bool:
    """Whether to run bf16 autocast: requested, on an accelerator, and native to the GPU.

    Older NVIDIA GPUs (Colab's and Kaggle's T4) only emulate bf16, so they run in fp32 instead.
    """
    if not amp or device.type == "cpu":
        return False
    return device.type != "cuda" or bool(torch.cuda.is_bf16_supported(including_emulation=False))


def describe_hardware() -> dict[str, str]:
    """Hardware string recorded next to every latency number."""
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
