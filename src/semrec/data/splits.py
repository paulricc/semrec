"""Leave-last-out and global-temporal splits (§6.3).

Both return ``Split``: a training interaction table plus per-user val/test examples of
``(user_id, history, target)``. Leakage rules are enforced by property tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass
class Split:
    """Train interactions and val/test eval examples."""

    train: pl.DataFrame
    val: pl.DataFrame
    test: pl.DataFrame


def _sequences(df: pl.DataFrame) -> dict[int, tuple[list[int], list[int]]]:
    """user -> (items, timestamps), sorted by (timestamp, item_id)."""
    ordered = df.sort(["user_id", "timestamp", "item_id"])
    grouped = ordered.group_by("user_id", maintain_order=True).agg(
        pl.col("item_id"), pl.col("timestamp")
    )
    return {
        int(u): (items, ts)
        for u, items, ts in zip(
            grouped["user_id"], grouped["item_id"].to_list(), grouped["timestamp"].to_list(), strict=True
        )
    }


def _examples(rows: list[tuple[int, list[int], int]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"user_id": pl.Int64, "history": pl.List(pl.Int64), "target": pl.Int64},
        orient="row",
    )


def leave_last_out(df: pl.DataFrame, max_history: int) -> Split:
    """Last item = test target, second-to-last = val target; history truncated to the tail."""
    train_rows: list[tuple[int, int, int, float]] = []
    val: list[tuple[int, list[int], int]] = []
    test: list[tuple[int, list[int], int]] = []
    ratings = {(u, i): r for u, i, r in df.select("user_id", "item_id", "rating").iter_rows()}
    for u, (items, ts) in _sequences(df).items():
        if len(items) < 3:
            continue
        for i, t in zip(items[:-2], ts[:-2], strict=True):
            train_rows.append((u, i, t, ratings[(u, i)]))
        val.append((u, items[:-2][-max_history:], items[-2]))
        test.append((u, items[:-1][-max_history:], items[-1]))
    train = pl.DataFrame(
        train_rows,
        schema={"user_id": pl.Int64, "item_id": pl.Int64, "timestamp": pl.Int64, "rating": pl.Float64},
        orient="row",
    )
    return Split(train, _examples(val), _examples(test))


def global_temporal(df: pl.DataFrame, max_history: int, q_val: float = 0.8, q_test: float = 0.9) -> Split:
    """Cutoffs at global timestamp quantiles; target = user's first interaction after a cutoff.

    Validation targets must fall before ``T_test`` so val and test periods never overlap;
    training uses only interactions strictly before ``T_val``.
    """
    ts_all = df["timestamp"].to_numpy()
    t_val = float(np.quantile(ts_all, q_val))
    t_test = float(np.quantile(ts_all, q_test))
    train = df.filter(pl.col("timestamp") < t_val).sort(["user_id", "timestamp", "item_id"])
    val: list[tuple[int, list[int], int]] = []
    test: list[tuple[int, list[int], int]] = []
    for u, (items, ts) in _sequences(df).items():
        for cutoff, hi, out in ((t_val, t_test, val), (t_test, None, test)):
            idx = next((k for k, t in enumerate(ts) if t >= cutoff), None)
            if idx is None or idx == 0:
                continue
            if hi is not None and ts[idx] >= hi:
                continue
            out.append((u, items[:idx][-max_history:], items[idx]))
    return Split(train, _examples(val), _examples(test))


def make_split(df: pl.DataFrame, method: str, max_history: int) -> Split:
    """Dispatch by name (``loo`` or ``temporal``)."""
    if method == "loo":
        return leave_last_out(df, max_history)
    if method == "temporal":
        return global_temporal(df, max_history)
    raise ValueError(f"unknown split {method!r}")
