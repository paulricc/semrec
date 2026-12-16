"""SID quality metrics: utilisation, perplexity, collisions, semantic coherence."""

from __future__ import annotations

import numpy as np
import polars as pl


def level_stats(codes: np.ndarray, k: int) -> dict[str, float]:
    """Per-level codebook utilisation (fraction of codes used) and perplexity exp(H)."""
    out: dict[str, float] = {}
    for lvl in range(codes.shape[1]):
        counts = np.bincount(codes[:, lvl], minlength=k).astype(np.float64)
        p = counts / counts.sum()
        nz = p[p > 0]
        out[f"utilization_l{lvl + 1}"] = float((counts > 0).sum() / k)
        out[f"perplexity_l{lvl + 1}"] = float(np.exp(-(nz * np.log(nz)).sum()))
    return out


def _jaccard(a: set[str], b: set[str]) -> float:
    u = a | b
    return len(a & b) / len(u) if u else 0.0


def semantic_coherence(
    codes: np.ndarray, genres: list[list[str]], seed: int, n_pairs: int = 20000, prefix_len: int = 1
) -> dict[str, float]:
    """Mean genre Jaccard of item pairs sharing a code prefix vs random pairs.

    A coherent SID puts genre-similar items under the same prefix, so ``same_prefix`` should
    clearly exceed ``random``. Genres are item *content*, so this check does not use
    interaction data.
    """
    rng = np.random.default_rng(seed)
    gs = [set(g) for g in genres]
    n = len(gs)
    prefixes = [tuple(r[:prefix_len]) for r in codes.tolist()]
    by_prefix: dict[tuple[int, ...], list[int]] = {}
    for i, p in enumerate(prefixes):
        by_prefix.setdefault(p, []).append(i)
    pools = [m for m in by_prefix.values() if len(m) >= 2]
    same = []
    if pools:
        sizes = np.array([len(m) for m in pools], dtype=np.float64)
        for gi in rng.choice(len(pools), size=n_pairs, p=sizes / sizes.sum()):
            a, b = rng.choice(pools[gi], size=2, replace=False)
            same.append(_jaccard(gs[a], gs[b]))
    rand = []
    for _ in range(n_pairs):
        a, b = rng.choice(n, size=2, replace=False)
        rand.append(_jaccard(gs[a], gs[b]))
    return {
        f"coherence_same_prefix{prefix_len}": float(np.mean(same)) if same else float("nan"),
        "coherence_random_pairs": float(np.mean(rand)),
    }


def sid_quality(
    codes3: np.ndarray,
    k: int,
    items: pl.DataFrame,
    dedup_stats: dict[str, float],
    recon: dict[str, float],
    seed: int,
) -> dict[str, float]:
    """All SID quality metrics merged into one flat dict."""
    genres = items.sort("item_id")["genres"].to_list()
    out: dict[str, float] = {}
    out.update(level_stats(codes3, k))
    out.update(dedup_stats)
    out.update(recon)
    out.update(semantic_coherence(codes3, genres, seed, prefix_len=1))
    if codes3.shape[1] >= 2:
        out.update(semantic_coherence(codes3, genres, seed, prefix_len=2))
    return out
