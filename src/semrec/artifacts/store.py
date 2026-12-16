"""Content-addressed stage outputs: ``artifacts/<stage>/<hash>/``.

The hash covers the resolved stage config, upstream artifact hashes and the code version,
so an unchanged hash means a re-run is a no-op (unless ``force``).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from semrec import __version__
from semrec.artifacts.manifest import Manifest
from semrec.utils.logging import get_logger

log = get_logger(__name__)


def stage_hash(stage: str, config: Mapping[str, Any], upstream: Mapping[str, str]) -> str:
    """Stable 12-char hash of (stage, config, upstream hashes, code version)."""
    payload = json.dumps(
        {"stage": stage, "config": config, "upstream": dict(sorted(upstream.items())), "code": __version__},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class StageResult:
    """Where a stage's outputs live and whether they were reused."""

    stage: str
    hash: str
    path: Path
    cached: bool


class ArtifactStore:
    """Filesystem store with idempotent stage execution."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def path_for(self, stage: str, h: str) -> Path:
        """Directory of a stage hash."""
        return self.root / stage / h

    def run_stage(
        self,
        stage: str,
        config: Mapping[str, Any],
        upstream: Mapping[str, str],
        fn: Callable[[Path], dict[str, Any] | None],
        force: bool = False,
    ) -> StageResult:
        """Run ``fn(out_dir)`` unless a finished artifact with the same hash exists.

        Outputs are written to a temp dir and renamed so a crash never leaves a half-written
        artifact that later looks complete.
        """
        h = stage_hash(stage, config, upstream)
        final = self.path_for(stage, h)
        if (final / "manifest.json").exists() and not force:
            log.info("stage_cached", stage=stage, hash=h)
            return StageResult(stage, h, final, cached=True)
        tmp = final.with_name(h + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        manifest = Manifest(stage=stage, hash=h, config=dict(config), inputs=dict(upstream), started_at=Manifest.now())
        log.info("stage_start", stage=stage, hash=h)
        metrics = fn(tmp) or {}
        manifest.metrics = metrics
        manifest.finished_at = Manifest.now()
        manifest.outputs = sorted(p.name for p in tmp.iterdir())
        manifest.write(tmp)
        if final.exists():
            shutil.rmtree(final)
        tmp.rename(final)
        log.info("stage_done", stage=stage, hash=h)
        return StageResult(stage, h, final, cached=False)
