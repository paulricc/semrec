"""Random code assignment: the control that isolates the value of *semantic* structure."""

from __future__ import annotations

import numpy as np


def random_codes(n_items: int, levels: int, k: int, seed: int) -> np.ndarray:
    """Uniform random (n_items, levels) codes with the same shape/vocab as learned SIDs.

    Collisions are handled by the shared dedup step, exactly like learned codes.
    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, k, size=(n_items, levels), dtype=np.int64)
