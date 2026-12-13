"""Collision handling: identical code tuples get a trailing disambiguation code."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def dedup_codes(codes: np.ndarray, codebook_size: int) -> tuple[np.ndarray, dict[str, float]]:
    """Append a level-``L+1`` code so every item's SID is unique.

    ``codes`` is (n_items, L). Items sharing a tuple are numbered 0..n-1 in item order.
    Fails loudly if a collision group exceeds ``codebook_size`` (the extra level could not
    disambiguate it with the same vocabulary budget).
    """
    groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for i, row in enumerate(codes.tolist()):
        groups[tuple(row)].append(i)
    extra = np.zeros(len(codes), dtype=np.int64)
    max_group = 1
    colliding = 0
    for members in groups.values():
        max_group = max(max_group, len(members))
        if len(members) > 1:
            colliding += len(members)
        if len(members) > codebook_size:
            raise ValueError(
                f"collision group of {len(members)} items exceeds codebook size {codebook_size}; "
                "the semantic codes are collapsing - fix training instead of widening the dedup level"
            )
        for j, item in enumerate(members):
            extra[item] = j
    out = np.concatenate([codes, extra[:, None]], axis=1)
    stats = {
        "collision_rate_before_dedup": colliding / len(codes),
        "max_collision_group": float(max_group),
        "n_collision_groups": float(sum(len(m) > 1 for m in groups.values())),
    }
    return out, stats
