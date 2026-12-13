"""EASE (Steck, 2019): closed-form item-item linear autoencoder.

B = I - P / diag(P) with P = (X'X + lambda I)^-1 and zero diagonal. When the catalog exceeds
``max_items`` the model is restricted to the most popular items (other items score -inf);
this is documented in docs/evaluation.md.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp

from semrec.eval.metrics import topk_from_scores
from semrec.eval.protocol import EvalSet, evaluate


class EASE:
    """Dense EASE over an item subset."""

    name = "ease"

    def __init__(self, n_items: int, lam: float, max_items: int = 20000) -> None:
        self.n_items = n_items
        self.lam = lam
        self.max_items = max_items
        self.kept = np.arange(n_items)
        self.B: np.ndarray | None = None

    def fit(self, train: pl.DataFrame) -> EASE:
        """Fit B in closed form on binary user-item training interactions."""
        users = train["user_id"].to_numpy()
        items = train["item_id"].to_numpy()
        pop = np.bincount(items, minlength=self.n_items)
        if self.n_items > self.max_items:
            self.kept = np.sort(np.argsort(-pop, kind="stable")[: self.max_items])
        remap = -np.ones(self.n_items, dtype=np.int64)
        remap[self.kept] = np.arange(len(self.kept))
        keep = remap[items] >= 0
        x = sp.csr_matrix(
            (np.ones(keep.sum(), dtype=np.float32), (users[keep], remap[items[keep]])),
            shape=(int(users.max()) + 1, len(self.kept)),
        )
        g = (x.T @ x).toarray().astype(np.float64)
        g[np.diag_indices_from(g)] += self.lam
        p = np.linalg.inv(g)
        b = -p / np.diag(p)
        b[np.diag_indices_from(b)] = 0.0
        self.B = b.astype(np.float32)
        return self

    def scores(self, histories: list[list[int]]) -> np.ndarray:
        """Full-catalog scores with history and dropped items masked."""
        assert self.B is not None, "call fit() first"
        remap = -np.ones(self.n_items, dtype=np.int64)
        remap[self.kept] = np.arange(len(self.kept))
        x = np.zeros((len(histories), len(self.kept)), dtype=np.float32)
        for i, h in enumerate(histories):
            idx = remap[np.asarray(h, dtype=np.int64)] if h else np.array([], dtype=np.int64)
            x[i, idx[idx >= 0]] = 1.0
        out = np.full((len(histories), self.n_items), -np.inf, dtype=np.float32)
        out[:, self.kept] = x @ self.B
        for i, h in enumerate(histories):
            out[i, h] = -np.inf
        return out

    def recommend(self, histories: list[list[int]], k: int) -> np.ndarray:
        """Top-k unseen items."""
        return topk_from_scores(self.scores(histories), k)


def tune_ease(
    train: pl.DataFrame, n_items: int, val_set: EvalSet, lambdas: list[float], max_items: int
) -> tuple[EASE, dict[float, float]]:
    """Pick lambda by validation NDCG@10 only (never test). Returns the model and the grid."""
    best: tuple[float, EASE] | None = None
    grid: dict[float, float] = {}
    for lam in lambdas:
        m = EASE(n_items, lam, max_items).fit(train)
        score = float(evaluate(m, val_set).per_user["ndcg@10"].mean())
        grid[lam] = score
        if best is None or score > best[0]:
            best = (score, m)
    assert best is not None
    return best[1], grid
