"""Adapter protocol (§6.1). New datasets implement only this."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import polars as pl


class DatasetAdapter(Protocol):
    """Loads raw interactions and item metadata in the canonical schema."""

    name: str

    def download(self, dest: Path) -> None:
        """Fetch raw data into ``dest`` and verify its SHA256."""
        ...

    def load_interactions(self) -> pl.DataFrame:
        """Columns: user_id, item_id, timestamp, rating."""
        ...

    def load_items(self) -> pl.DataFrame:
        """Columns: item_id, title, year, genres, tags."""
        ...
