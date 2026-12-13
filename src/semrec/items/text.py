"""Deterministic item text from content fields only.

Leakage rule (§6.3): the text must never include interaction statistics (counts, ratings,
popularity), otherwise semantic IDs would smuggle collaborative signal into "content".
"""

from __future__ import annotations

import polars as pl


def item_text(title: str, year: int | None, genres: list[str], tags: list[str], template: str) -> str:
    """Render one item with the versioned template."""
    return template.format(
        title=title,
        year="unknown" if year is None else year,
        genres=", ".join(genres) if genres else "none",
        tags=", ".join(tags) if tags else "none",
    )


def build_item_texts(items: pl.DataFrame, template: str) -> list[str]:
    """Texts in ``item_id`` order (items are already remapped to 0..N-1)."""
    df = items.sort("item_id")
    return [
        item_text(t, y, list(g), list(tg), template)
        for t, y, g, tg in zip(df["title"], df["year"], df["genres"], df["tags"], strict=True)
    ]
