"""Versioned prompt builders. Changing any format requires bumping ``PROMPT_VERSION`` and
updating the golden files in ``tests/unit/golden/``.

Plain completion format (no chat template): the base models used here are not instruction
tuned for this task and a template would only add tokens the loss never sees.
"""

from __future__ import annotations

from semrec.models.generative.tokenizer_ext import sid_to_string

PROMPT_VERSION = "v1"
HISTORY_PREFIX = "User history (oldest to newest): "


def title_to_sid_prompt(item_text: str) -> str:
    """Phase 1: item text -> SID (prompt side)."""
    return f"Item: {item_text}\nSemantic ID:"


def sid_to_title_prompt(sid: list[int]) -> str:
    """Phase 1: SID -> title (prompt side)."""
    return f"Semantic ID: {sid_to_string(sid)}\nTitle:"


def sid_target(sid: list[int]) -> str:
    """Target text for any SID generation."""
    return sid_to_string(sid)


def title_target(title: str, year: int | None) -> str:
    """Target text for SID -> title."""
    return f" {title}" + ("" if year is None else f" ({year})")


def history_prompt(history_sids: list[list[int]], titles: list[str] | None = None) -> str:
    """Phase 2 prompt. ``titles`` (same length) are interleaved when the ablation is on."""
    if titles is None:
        body = " ".join(sid_to_string(s) for s in history_sids)
    else:
        body = " ".join(f"{sid_to_string(s)} ({t})" for s, t in zip(history_sids, titles, strict=True))
    return f"{HISTORY_PREFIX}{body}\nNext item:"


def history_sequence_prompt(history_sids: list[list[int]]) -> str:
    """Phase 2 prompt with ``loss_on_history``: the next SID directly continues the sequence, so
    one text holds a prediction target at every item."""
    return HISTORY_PREFIX + "".join(sid_to_string(s) for s in history_sids)
