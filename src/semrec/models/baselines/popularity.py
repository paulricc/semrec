"""Popularity baseline: the most-interacted training items, minus what the user has seen."""

from __future__ import annotations

import numpy as np

from semrec.eval.metrics import topk_from_scores


class Popularity:
    """Non-personalised floor every model must beat."""

    name = "popularity"

    def __init__(self, train_pop: np.ndarray) -> None:
        self.pop = train_pop.astype(np.float64)

    def scores(self, histories: list[list[int]]) -> np.ndarray:
        """Popularity score matrix with history items masked to -inf."""
        s = np.tile(self.pop, (len(histories), 1))
        for i, h in enumerate(histories):
            s[i, h] = -np.inf
        return s

    def recommend(self, histories: list[list[int]], k: int) -> np.ndarray:
        """Top-k unseen items by popularity."""
        return topk_from_scores(self.scores(histories), k)
