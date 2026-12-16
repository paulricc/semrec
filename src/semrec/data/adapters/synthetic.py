"""Deterministic synthetic dataset with latent structure.

Why: tests and CI need real signal (so "beats Popularity" is a meaningful gate) but no
network. Items belong to latent clusters; users prefer 1-2 clusters and walk through a
cluster's items in a loose order, so both collaborative and sequential models can win.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from semrec.config.schema import DataConfig

_GENRES = [
    "Action", "Comedy", "Drama", "Horror", "Sci-Fi", "Romance", "Thriller", "Animation",
    "Documentary", "Fantasy", "Western", "Mystery",
]  # fmt: skip
_TAGS = [
    "twist", "classic", "visual", "slow burn", "feel good", "dark", "family", "cult", "epic",
    "quirky", "gritty", "romantic", "space", "heist", "road trip", "ensemble",
]  # fmt: skip


class SyntheticAdapter:
    """No-network adapter; everything derives from ``seed``."""

    name = "synthetic"

    def __init__(self, cfg: DataConfig, seed: int) -> None:
        self.cfg = cfg
        self.seed = seed
        self._items: pl.DataFrame | None = None
        self._inter: pl.DataFrame | None = None

    def download(self, dest: Path) -> None:
        """Nothing to download."""
        return None

    def _generate(self) -> None:
        c = self.cfg
        rng = np.random.default_rng(self.seed)
        n_items, n_clusters = c.syn_items, c.syn_clusters
        cluster_of = np.arange(n_items) % n_clusters
        rows = []
        for i in range(n_items):
            cl = int(cluster_of[i])
            genres = sorted({_GENRES[cl % len(_GENRES)], _GENRES[(cl * 3 + 1) % len(_GENRES)]})
            tags = [_TAGS[(cl * 2) % len(_TAGS)], _TAGS[(cl * 2 + 1 + (i // n_clusters) % 3) % len(_TAGS)]]
            rows.append(
                {
                    "item_id": 1000 + i,
                    "title": f"{_GENRES[cl % len(_GENRES)]} Story {i}",
                    "year": 1980 + (i * 7) % 40,
                    "genres": genres,
                    "tags": tags,
                }
            )
        self._items = pl.DataFrame(
            rows,
            schema={"item_id": pl.Int64, "title": pl.String, "year": pl.Int64,
                    "genres": pl.List(pl.String), "tags": pl.List(pl.String)},
        )  # fmt: skip
        members = [np.where(cluster_of == k)[0] for k in range(n_clusters)]
        pop = 1.0 / (1.0 + np.arange(n_items)) ** 0.6
        out = []
        for u in range(c.syn_users):
            fav = rng.choice(n_clusters, size=2, replace=False)
            length = int(rng.integers(c.syn_len_min, c.syn_len_max + 1))
            t = int(rng.integers(0, 10_000))
            cur = int(rng.choice(members[fav[0]]))
            for _ in range(length):
                if rng.random() < c.syn_noise:
                    item = int(rng.choice(n_items, p=pop / pop.sum()))
                else:
                    cl = int(fav[int(rng.random() < 0.3)])
                    mem = members[cl]
                    step = 1 if rng.random() < 0.6 else int(rng.integers(1, 4))
                    pos = int(np.searchsorted(mem, cur)) if cluster_of[cur] == cl else 0
                    item = int(mem[(pos + step) % len(mem)])
                cur = item
                t += int(rng.integers(1, 5_000))
                out.append((u + 1, 1000 + item, 1_000_000 + t, float(rng.integers(3, 6))))
        self._inter = pl.DataFrame(
            out,
            schema={"user_id": pl.Int64, "item_id": pl.Int64, "timestamp": pl.Int64, "rating": pl.Float64},
            orient="row",
        )

    def load_interactions(self) -> pl.DataFrame:
        """Seeded interactions with per-user increasing timestamps."""
        if self._inter is None:
            self._generate()
        assert self._inter is not None
        return self._inter

    def load_items(self) -> pl.DataFrame:
        """Seeded item table with cluster-derived genres and tags."""
        if self._items is None:
            self._generate()
        assert self._items is not None
        return self._items
