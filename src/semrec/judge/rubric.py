"""Judge prompts. Versioned: a rubric change invalidates cached verdicts.

Design notes (see docs/evaluation.md): the judge sees only content (titles, years, genres),
never interaction statistics or the held-out target; pairwise comparisons are run in both
orders to cancel position bias; temperature is 0.
"""

from __future__ import annotations

from dataclasses import dataclass

RUBRIC_VERSION = "v1"

SYSTEM = (
    "You are a careful evaluator of movie recommendations. You are given a user's recent "
    "viewing history and a list of recommended movies. Judge only from the movie titles, years "
    "and genres shown. Respond with a single JSON object and nothing else."
)


@dataclass(frozen=True)
class ItemView:
    """What the judge may see about an item."""

    title: str
    year: int | None
    genres: tuple[str, ...]

    def line(self) -> str:
        """``Title (1999) - Drama, Thriller``."""
        y = "" if self.year is None else f" ({self.year})"
        g = ", ".join(self.genres) if self.genres else "no genres"
        return f"{self.title}{y} - {g}"


def _numbered(items: list[ItemView]) -> str:
    return "\n".join(f"{i + 1}. {it.line()}" for i, it in enumerate(items))


def pointwise_prompt(history: list[ItemView], recs: list[ItemView]) -> str:
    """Score one list on relevance, diversity and overall quality (1-5 each)."""
    return (
        f"User's recent history (oldest to newest):\n{_numbered(history)}\n\n"
        f"Recommended list:\n{_numbered(recs)}\n\n"
        "Rate the recommended list from 1 (poor) to 5 (excellent):\n"
        "- relevance: how well the movies match the tastes shown in the history\n"
        "- diversity: variety within the list without losing relevance\n"
        "- overall: how good the list is as a whole for this user\n"
        'Respond as JSON: {"relevance": int, "diversity": int, "overall": int, "reason": "<one short sentence>"}'
    )


def pairwise_prompt(history: list[ItemView], a: list[ItemView], b: list[ItemView]) -> str:
    """Ask which of two lists serves the user better (or tie)."""
    return (
        f"User's recent history (oldest to newest):\n{_numbered(history)}\n\n"
        f"List A:\n{_numbered(a)}\n\nList B:\n{_numbered(b)}\n\n"
        "Which list would this user enjoy more? Do not prefer a list because of its position.\n"
        'Respond as JSON: {"winner": "A" | "B" | "tie", "reason": "<one short sentence>"}'
    )
