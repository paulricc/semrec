"""Dataset adapters behind a single protocol."""

from __future__ import annotations

from pathlib import Path

from semrec.config.schema import DataConfig
from semrec.data.adapters.base import DatasetAdapter
from semrec.data.adapters.movielens import MovieLensAdapter
from semrec.data.adapters.synthetic import SyntheticAdapter

__all__ = ["DatasetAdapter", "MovieLensAdapter", "SyntheticAdapter", "make_adapter"]


def make_adapter(cfg: DataConfig, seed: int) -> DatasetAdapter:
    """Build the adapter named in the config."""
    if cfg.adapter == "synthetic":
        return SyntheticAdapter(cfg, seed)
    return MovieLensAdapter(cfg, Path(cfg.raw_dir))
