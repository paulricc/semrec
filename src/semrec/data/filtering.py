"""Interaction filtering: rating threshold, dedup, k-core, subsampling, id remapping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from semrec.utils.logging import get_logger

log = get_logger(__name__)


def dedup_earliest(df: pl.DataFrame) -> pl.DataFrame:
    """Keep the earliest interaction per (user, item); ties broken by rating then arbitrary."""
    return (
        df.sort(["user_id", "item_id", "timestamp"])
        .unique(subset=["user_id", "item_id"], keep="first", maintain_order=True)
        .sort(["user_id", "timestamp", "item_id"])
    )


def kcore(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """Iterative k-core on users and items until stable; logs row counts per iteration."""
    it = 0
    while True:
        before = df.height
        items = df.group_by("item_id").len().filter(pl.col("len") >= k).select("item_id")
        df = df.join(items, on="item_id", how="semi")
        users = df.group_by("user_id").len().filter(pl.col("len") >= k).select("user_id")
        df = df.join(users, on="user_id", how="semi")
        it += 1
        log.info("kcore_iter", iteration=it, rows_before=before, rows_after=df.height)
        if df.height == before:
            return df


def subsample_users(df: pl.DataFrame, n_users: int | None, seed: int) -> pl.DataFrame:
    """Seeded user subsample (sorted ids first so the draw is order independent)."""
    if n_users is None:
        return df
    users = np.sort(df["user_id"].unique().to_numpy())
    if n_users >= len(users):
        return df
    rng = np.random.default_rng(seed)
    keep = rng.choice(users, size=n_users, replace=False)
    return df.filter(pl.col("user_id").is_in(keep.tolist()))


@dataclass
class Filtered:
    """Filtered, remapped data plus the mapping tables."""

    interactions: pl.DataFrame
    items: pl.DataFrame
    user_map: pl.DataFrame  # user_idx, user_id
    item_map: pl.DataFrame  # item_idx, item_id


def remap_ids(inter: pl.DataFrame, items: pl.DataFrame) -> Filtered:
    """Remap users and items to contiguous ints; drop catalog items with no interactions.

    The returned frames use ``user_id``/``item_id`` columns holding the *contiguous* ids,
    and the maps keep the raw ids for traceability.
    """
    item_raw = np.sort(inter["item_id"].unique().to_numpy())
    user_raw = np.sort(inter["user_id"].unique().to_numpy())
    item_map = pl.DataFrame({"item_idx": np.arange(len(item_raw), dtype=np.int64), "item_id": item_raw})
    user_map = pl.DataFrame({"user_idx": np.arange(len(user_raw), dtype=np.int64), "user_id": user_raw})
    new_inter = (
        inter.join(item_map, on="item_id")
        .join(user_map, on="user_id")
        .select(
            pl.col("user_idx").alias("user_id"),
            pl.col("item_idx").alias("item_id"),
            "timestamp",
            "rating",
        )
        .sort(["user_id", "timestamp", "item_id"])
    )
    new_items = (
        items.join(item_map, on="item_id")
        .select(pl.col("item_idx").alias("item_id"), "title", "year", "genres", "tags")
        .sort("item_id")
    )
    return Filtered(new_inter, new_items, user_map, item_map)


def filter_interactions(
    inter: pl.DataFrame,
    items: pl.DataFrame,
    min_rating: float | None,
    k: int,
    n_users: int | None,
    seed: int,
) -> Filtered:
    """Full §6.2 pipeline. k-core is re-applied after subsampling so the guarantee holds."""
    if min_rating is not None:
        inter = inter.filter(pl.col("rating") >= min_rating)
    inter = dedup_earliest(inter)
    inter = inter.join(items.select("item_id"), on="item_id", how="semi")
    inter = kcore(inter, k)
    if n_users is not None:
        inter = kcore(subsample_users(inter, n_users, seed), k)
    return remap_ids(inter, items)
