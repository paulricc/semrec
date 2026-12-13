"""Global seeding.

Why: every stochastic stage (k-means init, RQ-VAE, LLM fine-tuning, sampling) must be
repeatable from the config seed alone. Remaining non-determinism is documented in
``docs/architecture.md`` (MPS/CUDA atomics, bf16 reductions).
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and torch (CPU, CUDA, MPS) and request deterministic kernels."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # warn_only: some ops (e.g. index_add on CUDA) have no deterministic variant.
        torch.use_deterministic_algorithms(True, warn_only=True)
