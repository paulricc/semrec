"""Tracker protocol: the only surface pipeline code uses for experiment logging."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol


class Tracker(Protocol):
    """Backend-agnostic tracker (MLflow today, W&B tomorrow)."""

    def run(self, name: str, nested: bool = False, tags: Mapping[str, str] | None = None) -> Any:
        """Context manager opening a (possibly nested) run."""
        ...

    def log_params(self, params: Mapping[str, Any]) -> None: ...
    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None: ...
    def log_artifact(self, path: Path) -> None: ...
    def run_url(self) -> str | None: ...


class NoopTracker:
    """Tracker used in tests: records nothing, never touches disk or network."""

    def __init__(self) -> None:
        self.params: dict[str, Any] = {}
        self.metrics: list[tuple[str, float, int | None]] = []

    @contextmanager
    def run(self, name: str, nested: bool = False, tags: Mapping[str, str] | None = None) -> Iterator[None]:
        yield

    def log_params(self, params: Mapping[str, Any]) -> None:
        self.params.update(params)

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        self.metrics.extend((k, float(v), step) for k, v in metrics.items())

    def log_artifact(self, path: Path) -> None:
        return None

    def run_url(self) -> str | None:
        return None
