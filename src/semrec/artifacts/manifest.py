"""Run manifest written next to every stage's outputs."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_TRACKED = ["torch", "transformers", "peft", "polars", "numpy", "sentence-transformers", "pydantic"]


def git_sha() -> str:
    """Current git SHA, or ``unknown`` outside a repo. ``+dirty`` marks uncommitted changes."""
    try:
        root = Path(__file__).resolve().parents[3]
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"


def package_versions() -> dict[str, str]:
    """Versions of the packages that matter for reproducibility."""
    out: dict[str, str] = {}
    for p in _TRACKED:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = "missing"
    return out


class Manifest(BaseModel):
    """What a stage consumed and produced."""

    stage: str
    hash: str
    config: dict[str, Any]
    inputs: dict[str, str] = Field(default_factory=dict)
    outputs: list[str] = Field(default_factory=list)
    git_sha: str = Field(default_factory=git_sha)
    started_at: str = ""
    finished_at: str = ""
    python: str = Field(default_factory=platform.python_version)
    packages: dict[str, str] = Field(default_factory=package_versions)
    metrics: dict[str, Any] = Field(default_factory=dict)

    @staticmethod
    def now() -> str:
        """UTC timestamp in ISO format."""
        return datetime.now(UTC).isoformat(timespec="seconds")

    def write(self, directory: Path) -> None:
        """Write ``manifest.json`` into ``directory``."""
        (directory / "manifest.json").write_text(json.dumps(self.model_dump(), indent=2, default=str))

    @classmethod
    def read(cls, directory: Path) -> Manifest:
        """Read a manifest back."""
        return cls.model_validate_json((directory / "manifest.json").read_text())
