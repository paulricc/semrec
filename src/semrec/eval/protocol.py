"""The one evaluation protocol shared by every model (§9.1).

Full ranking over the whole catalog, no sampled negatives (Krichene & Rendle, 2020);
history items are excluded for every model; all models see the same users, histories and
targets. If a model needs special handling to look good, that is a bug in the model, not here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import polars as pl

from semrec.eval.bootstrap import CI, bootstrap_indices, mean_ci
from semrec.eval.metrics import PAD, beyond_accuracy, per_user_metrics
from semrec.eval.slices import slice_masks


class Recommender(Protocol):
    """Anything that can rank items for a batch of histories."""

    name: str

    def recommend(self, histories: list[list[int]], k: int) -> np.ndarray:
        """Return (n, k) item ids, best first, never containing history items; ``-1`` pads."""
        ...


@dataclass
class EvalSet:
    """A fixed set of eval users: identical for every model."""

    user_ids: np.ndarray
    histories: list[list[int]]
    targets: np.ndarray
    n_items: int
    train_pop: np.ndarray
    ks: list[int]
    slices: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def max_k(self) -> int:
        """Length of every ranked list."""
        return max(self.ks)


def build_eval_set(
    examples: pl.DataFrame,
    n_items: int,
    train_pop: np.ndarray,
    ks: list[int],
    max_users: int | None,
    seed: int,
    cold_threshold: int = 5,
    head_fraction: float = 0.2,
) -> EvalSet:
    """Seeded, order-independent user cap; same output for every model by construction."""
    ex = examples.sort("user_id")
    if max_users is not None and ex.height > max_users:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(ex.height, size=max_users, replace=False))
        ex = ex[keep.tolist()]
    histories = [list(h) for h in ex["history"].to_list()]
    targets = ex["target"].to_numpy().astype(np.int64)
    es = EvalSet(ex["user_id"].to_numpy().astype(np.int64), histories, targets, n_items, train_pop, ks)
    es.slices = slice_masks(targets, np.array([len(h) for h in histories]), train_pop, cold_threshold, head_fraction)
    return es


@dataclass
class EvalResult:
    """Ranked lists plus per-user metric vectors for one model."""

    name: str
    ranked: np.ndarray
    per_user: dict[str, np.ndarray]
    beyond: dict[str, float]
    invalid_rate: float

    def summary(self, idx: np.ndarray) -> dict[str, CI]:
        """Mean and bootstrap CI for each accuracy metric."""
        return {m: mean_ci(v, idx) for m, v in self.per_user.items()}


def validate_ranked(ranked: np.ndarray, histories: list[list[int]], n_items: int) -> float:
    """Check protocol invariants; return the invalid-output rate (out-of-catalog or repeated ids).

    History leakage is a hard error: the protocol excludes history for every model.
    """
    invalid = 0
    total = 0
    for row, hist in zip(ranked, histories, strict=True):
        valid = row[row != PAD]
        total += len(valid)
        bad = (valid < 0) | (valid >= n_items)
        invalid += int(bad.sum()) + (len(valid) - len(set(valid.tolist())))
        if set(valid.tolist()) & set(hist):
            raise ValueError("model returned items from the user's history; protocol forbids this")
    return invalid / max(total, 1)


def evaluate(model: Recommender, es: EvalSet) -> EvalResult:
    """Run ``model`` on the shared eval set and compute per-user metrics."""
    ranked = np.asarray(model.recommend(es.histories, es.max_k))
    if ranked.shape != (len(es.histories), es.max_k):
        raise ValueError(f"expected ranked shape {(len(es.histories), es.max_k)}, got {ranked.shape}")
    invalid = validate_ranked(ranked, es.histories, es.n_items)
    return result_from_ranked(model.name, ranked, es, invalid)


def result_from_ranked(name: str, ranked: np.ndarray, es: EvalSet, invalid_rate: float = 0.0) -> EvalResult:
    """Build an :class:`EvalResult` from already-computed ranked lists."""
    pu = per_user_metrics(ranked, es.targets, es.ks)
    return EvalResult(name, ranked, pu, beyond_accuracy(ranked, es.n_items, es.train_pop, 10), invalid_rate)


def bootstrap_for(es: EvalSet, resamples: int, seed: int) -> np.ndarray:
    """Shared bootstrap indices for an eval set."""
    return bootstrap_indices(len(es.targets), resamples, seed)
