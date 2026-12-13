"""Ranking metrics for a single held-out target per user.

All functions work on ``ranked`` (n_users x K item ids, best first, ``-1`` padding) and
``targets`` (n_users,). With one relevant item, Recall@k equals HitRate@k.
"""

from __future__ import annotations

import numpy as np

PAD = -1


def topk_from_scores(scores: np.ndarray, k: int) -> np.ndarray:
    """Deterministic top-k per row: higher score first, ties broken by lower item id.

    ``k`` larger than the catalog is clipped and the remainder padded with ``-1`` so the
    output always has ``k`` columns.
    """
    n, m = scores.shape
    kk = min(k, m)
    # lexsort: last key is primary. -scores ascending == scores descending; item id breaks ties.
    ids = np.arange(m)
    out = np.full((n, k), PAD, dtype=np.int64)
    for i in range(n):
        order = np.lexsort((ids, -scores[i]))[:kk]
        row = order[np.isfinite(scores[i][order])]  # -inf marks masked items
        out[i, : len(row)] = row
    return out


def target_ranks(ranked: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """0-based rank of each target in its list, or ``-1`` when absent from the top-K."""
    hit = ranked == targets[:, None]
    found = hit.any(axis=1)
    return np.where(found, hit.argmax(axis=1), -1)


def per_user_metrics(ranked: np.ndarray, targets: np.ndarray, ks: list[int]) -> dict[str, np.ndarray]:
    """Per-user Recall@k, NDCG@k and MRR (MRR is truncated at the list length K)."""
    r = target_ranks(ranked, targets)
    found = r >= 0
    out: dict[str, np.ndarray] = {}
    for k in ks:
        in_k = found & (r < k)
        out[f"recall@{k}"] = in_k.astype(np.float64)
        out[f"ndcg@{k}"] = np.where(in_k, 1.0 / np.log2(np.where(found, r, 0) + 2), 0.0)
    out["mrr"] = np.where(found, 1.0 / (np.where(found, r, 0) + 1), 0.0)
    return out


def gini_index(counts: np.ndarray) -> float:
    """Gini of recommendation frequency across the catalog (0 even, ->1 concentrated)."""
    v = np.sort(counts.astype(np.float64))
    n = len(v)
    total = v.sum()
    if n == 0 or total == 0:
        return 0.0
    return float((2 * np.sum((np.arange(1, n + 1)) * v) / (n * total)) - (n + 1) / n)


def beyond_accuracy(ranked: np.ndarray, n_items: int, train_pop: np.ndarray, k: int = 10) -> dict[str, float]:
    """Catalog coverage@k, mean train popularity of recommended items, Gini of exposure."""
    top = ranked[:, :k]
    valid = top[top >= 0]
    counts = np.bincount(valid, minlength=n_items)
    return {
        f"coverage@{k}": float((counts > 0).sum() / n_items),
        f"avg_pop@{k}": float(train_pop[valid].mean()) if len(valid) else 0.0,
        f"gini@{k}": gini_index(counts),
    }
