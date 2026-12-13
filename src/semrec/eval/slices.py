"""User slices by target/history properties (§9.2)."""

from __future__ import annotations

import numpy as np


def slice_masks(
    targets: np.ndarray,
    history_lens: np.ndarray,
    train_pop: np.ndarray,
    cold_threshold: int = 5,
    head_fraction: float = 0.2,
    short_len: int = 5,
) -> dict[str, np.ndarray]:
    """Boolean user masks: cold target, head vs tail target, short vs long history.

    Head = top ``head_fraction`` of the catalog by train popularity; everything else is tail.
    """
    n_head = max(1, int(len(train_pop) * head_fraction))
    head_items = set(np.argsort(-train_pop, kind="stable")[:n_head].tolist())
    is_head = np.array([t in head_items for t in targets.tolist()], dtype=bool)
    return {
        "cold_target": train_pop[targets] <= cold_threshold,
        "head_target": is_head,
        "tail_target": ~is_head,
        "short_history": history_lens <= short_len,
        "long_history": history_lens > short_len,
    }
