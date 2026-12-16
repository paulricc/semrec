"""Pandera schemas enforced at stage boundaries.

Why: silent schema drift (a nullable timestamp, a duplicated item row) corrupts every
downstream metric without raising. Validating at the boundary makes it loud.
"""

from __future__ import annotations

from typing import cast

import pandera.polars as pa
import polars as pl

INTERACTIONS = pa.DataFrameSchema(
    {
        "user_id": pa.Column(pl.Int64, nullable=False),
        "item_id": pa.Column(pl.Int64, nullable=False),
        "timestamp": pa.Column(pl.Int64, nullable=False),
        "rating": pa.Column(pl.Float64, nullable=False),
    },
    strict=True,
)

ITEMS = pa.DataFrameSchema(
    {
        "item_id": pa.Column(pl.Int64, nullable=False, unique=True),
        "title": pa.Column(pl.String, nullable=False),
        "year": pa.Column(pl.Int64, nullable=True),
        "genres": pa.Column(pl.List(pl.String), nullable=False),
        "tags": pa.Column(pl.List(pl.String), nullable=False),
    },
    strict=True,
)

EVAL_EXAMPLES = pa.DataFrameSchema(
    {
        "user_id": pa.Column(pl.Int64, nullable=False, unique=True),
        "history": pa.Column(pl.List(pl.Int64), nullable=False),
        "target": pa.Column(pl.Int64, nullable=False),
    },
    strict=True,
)


def validate_interactions(df: pl.DataFrame) -> pl.DataFrame:
    """Validate and return an interactions frame (raises ``SchemaError`` on violation)."""
    return cast(pl.DataFrame, INTERACTIONS.validate(df))


def validate_items(df: pl.DataFrame) -> pl.DataFrame:
    """Validate and return an items frame."""
    return cast(pl.DataFrame, ITEMS.validate(df))


def validate_eval_examples(df: pl.DataFrame) -> pl.DataFrame:
    """Validate a val/test frame: unique user, non-null target, list history."""
    return cast(pl.DataFrame, EVAL_EXAMPLES.validate(df))
