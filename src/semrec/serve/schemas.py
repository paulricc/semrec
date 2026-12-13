"""Request/response models for ``/v1``."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_HISTORY = 200


class RecommendRequest(BaseModel):
    """Exactly one of ``user_id`` and ``history`` must be provided."""

    model_config = ConfigDict(extra="forbid")

    user_id: str | None = None
    history: list[int] | None = Field(None, max_length=MAX_HISTORY)
    k: int = Field(10, ge=1, le=100)
    exclude_seen: bool = True

    @model_validator(mode="after")
    def _exactly_one(self) -> RecommendRequest:
        if (self.user_id is None) == (self.history is None):
            raise ValueError("provide exactly one of user_id and history")
        return self


class RecommendedItem(BaseModel):
    """One ranked item."""

    item_id: int
    title: str
    score: float
    sid: list[int]


class RecommendResponse(BaseModel):
    """Ranked list plus provenance."""

    items: list[RecommendedItem]
    model_version: str
    fallback_used: bool
    latency_ms: float


class ItemResponse(BaseModel):
    """Catalog entry."""

    item_id: int
    title: str
    year: int | None
    genres: list[str]
    sid: list[int]
