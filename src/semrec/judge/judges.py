"""Judges: an LLM-backed judge and a deterministic heuristic judge for CI/offline use."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field, ValidationError

from semrec.judge import rubric
from semrec.judge.backends import Backend
from semrec.judge.rubric import ItemView


class Pointwise(BaseModel):
    """Parsed pointwise verdict (1-5 scale)."""

    relevance: int = Field(ge=1, le=5)
    diversity: int = Field(ge=1, le=5)
    overall: int = Field(ge=1, le=5)
    reason: str = ""


class Pairwise(BaseModel):
    """Parsed pairwise verdict."""

    winner: str
    reason: str = ""


class Judge(Protocol):
    """Anything that can grade a list or compare two."""

    name: str
    failures: int

    def pointwise(self, history: list[ItemView], recs: list[ItemView]) -> Pointwise | None: ...
    def pairwise(self, history: list[ItemView], a: list[ItemView], b: list[ItemView]) -> str | None: ...


_JSON = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_object(text: str) -> dict[str, object] | None:
    """Extract the first JSON object from model output; None if absent or invalid."""
    m = _JSON.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


class LLMJudge:
    """Prompts a backend, parses/validates JSON, retries on malformed output, caches on disk."""

    def __init__(self, backend: Backend, max_retries: int = 2, cache_path: Path | None = None) -> None:
        self.backend, self.max_retries = backend, max_retries
        self.name = backend.name
        self.failures = 0
        self.calls = 0
        self.cache_path = cache_path
        self.cache: dict[str, str] = {}
        if cache_path is not None and cache_path.exists():
            for line in cache_path.read_text().splitlines():
                rec = json.loads(line)
                self.cache[rec["k"]] = rec["v"]

    def _ask(self, prompt: str) -> str:
        key = hashlib.sha256(f"{self.name}|{rubric.RUBRIC_VERSION}|{prompt}".encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        self.calls += 1
        out = self.backend.complete(rubric.SYSTEM, prompt)
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a") as f:
                f.write(json.dumps({"k": key, "v": out}) + "\n")
        self.cache[key] = out
        return out

    def _structured(self, prompt: str) -> dict[str, object] | None:
        for attempt in range(self.max_retries + 1):
            text = self._ask(prompt if attempt == 0 else prompt + "\nReturn valid JSON only.")
            obj = parse_json_object(text)
            if obj is not None:
                return obj
        self.failures += 1
        return None

    def pointwise(self, history: list[ItemView], recs: list[ItemView]) -> Pointwise | None:
        """Validated 1-5 scores, or None after exhausting retries."""
        obj = self._structured(rubric.pointwise_prompt(history, recs))
        if obj is None:
            return None
        try:
            return Pointwise.model_validate(obj)
        except ValidationError:
            self.failures += 1
            return None

    def pairwise(self, history: list[ItemView], a: list[ItemView], b: list[ItemView]) -> str | None:
        """``A``, ``B`` or ``tie``; None if unparseable."""
        obj = self._structured(rubric.pairwise_prompt(history, a, b))
        if obj is None:
            return None
        w = str(obj.get("winner", "")).strip().upper()
        if w in ("A", "B"):
            return w
        if w == "TIE":
            return "tie"
        self.failures += 1
        return None


def _jaccard(a: set[str], b: set[str]) -> float:
    u = a | b
    return len(a & b) / len(u) if u else 0.0


def _to5(x: float) -> int:
    """Map [0, 1] to the 1-5 rating scale."""
    return int(min(5, max(1, round(1 + 4 * x))))


class HeuristicJudge:
    """Deterministic content-based judge: genre overlap with the history (relevance) and genre
    spread (diversity). Not an LLM; it exists so CI exercises the whole judging pipeline
    offline and so the LLM judge has a transparent reference to be compared against."""

    name = "heuristic:genre-overlap"
    failures = 0

    def _scores(self, history: list[ItemView], recs: list[ItemView]) -> Pointwise:
        hist_g: dict[str, int] = {}
        for h in history:
            for g in h.genres:
                hist_g[g] = hist_g.get(g, 0) + 1
        top = {g for g, _ in sorted(hist_g.items(), key=lambda kv: -kv[1])[:3]}
        rel = sum(_jaccard(set(r.genres), top) for r in recs) / max(len(recs), 1)
        spread = len({g for r in recs for g in r.genres}) / max(len(recs), 1)
        relevance, diversity = _to5(rel * 2), _to5(min(1.0, spread / 3))
        return Pointwise(
            relevance=relevance,
            diversity=diversity,
            overall=round(0.7 * relevance + 0.3 * diversity),
        )

    def pointwise(self, history: list[ItemView], recs: list[ItemView]) -> Pointwise | None:
        """Genre-overlap scores."""
        return self._scores(history, recs)

    def pairwise(self, history: list[ItemView], a: list[ItemView], b: list[ItemView]) -> str | None:
        """Higher overall wins; equal is a tie."""
        sa, sb = self._scores(history, a).overall, self._scores(history, b).overall
        return "A" if sa > sb else "B" if sb > sa else "tie"
