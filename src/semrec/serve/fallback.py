"""Popularity fallback used when generation is impossible or too slow."""

from __future__ import annotations

import numpy as np


class PopularityFallback:
    """Most popular training items, skipping a given set of seen item indices."""

    def __init__(self, train_pop: list[int] | np.ndarray) -> None:
        self.order = np.argsort(-np.asarray(train_pop), kind="stable")
        self.pop = np.asarray(train_pop, dtype=np.float64)

    def top(self, k: int, exclude: set[int]) -> list[tuple[int, float]]:
        """(item index, normalised popularity score) pairs."""
        total = max(float(self.pop.sum()), 1.0)
        out: list[tuple[int, float]] = []
        for i in self.order.tolist():
            if i in exclude:
                continue
            out.append((i, float(self.pop[i]) / total))
            if len(out) == k:
                break
        return out
