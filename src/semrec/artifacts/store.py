"""Content-addressed stage outputs: ``artifacts/<stage>/<hash>/``.

The hash covers the resolved stage config, upstream artifact hashes and the code version,
so an unchanged hash means a re-run is a no-op (unless ``force``).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from semrec import __version__
from semrec.artifacts.manifest import Manifest
from semrec.utils.logging import get_logger

log = get_logger(__name__)

RESUME_DIR = "resume"
"""Subdirectory of a stage's output that survives a crash, for checkpoints. Removed on success."""


def stage_hash(stage: str, config: Mapping[str, Any], upstream: Mapping[str, str]) -> str:
    """Stable 12-char hash of (stage, config, upstream hashes, code version)."""
    payload = json.dumps(
        {"stage": stage, "config": config, "upstream": dict(sorted(upstream.items())), "code": __version__},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _copy_dir(src: Path, dst: Path) -> None:
    """Copy a directory so that ``dst`` only ever appears complete."""
    part = dst.with_name(dst.name + ".partial")
    shutil.rmtree(part, ignore_errors=True)
    shutil.copytree(src, part)
    if dst.exists():
        shutil.rmtree(dst)
    part.rename(dst)


def _clear(tmp: Path, keep_resume: bool) -> None:
    """Empty (or create) a stage's temp dir, optionally sparing its checkpoints."""
    tmp.mkdir(parents=True, exist_ok=True)
    for p in tmp.iterdir():
        if keep_resume and p.name == RESUME_DIR:
            continue
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()


class ResumeMirror:
    """One copy of a stage's ``RESUME_DIR`` on the mirror: ``<mirror>/<stage>/<hash>.resume.tar``.

    The file is overwritten in place rather than replaced or deleted, because a mounted Google Drive
    moves deleted files to the bin, where multi-GB checkpoints keep counting against the quota.
    """

    EVERY_S = 600.0
    """Least time between two copies: each one writes a few GB."""
    _END = "complete"

    def __init__(self, path: Path) -> None:
        self.path = path
        self._last = time.monotonic()

    @classmethod
    def for_output(cls, mirror: Path, out: Path) -> ResumeMirror:
        """The mirror file for a stage's temporary output directory ``<root>/<stage>/<hash>.tmp``."""
        return cls(mirror / out.parent.name / (out.name.removesuffix(".tmp") + ".resume.tar"))

    def save(self, resume: Path, force: bool = False) -> bool:
        """Copy ``resume`` if the last copy is old enough. A failure is logged, never raised:
        a full Drive must not stop the training it is meant to protect."""
        if not force and time.monotonic() - self._last < self.EVERY_S:
            return False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("wb") as f, tarfile.open(fileobj=f, mode="w") as tar:
                for p in sorted(resume.iterdir()):
                    tar.add(p, arcname=p.name)
                tar.addfile(tarfile.TarInfo(self._END))  # last member: marks an uncut file
        except OSError as e:
            log.warning("checkpoint_not_mirrored", path=str(self.path), error=str(e))
            return False
        finally:
            self._last = time.monotonic()
        log.info("checkpoint_mirrored", path=str(self.path))
        return True

    def restore(self, resume: Path) -> bool:
        """Unpack into ``resume``; False (and nothing left behind) when absent or damaged."""
        if not self.path.exists():
            return False
        part = resume.with_name(resume.name + ".partial")
        shutil.rmtree(part, ignore_errors=True)
        try:
            with tarfile.open(self.path) as tar:
                tar.extractall(part, filter="data")
            (part / self._END).unlink()
        except (OSError, tarfile.TarError) as e:
            log.warning("mirrored_checkpoint_unusable", path=str(self.path), error=str(e))
            shutil.rmtree(part, ignore_errors=True)
            return False
        part.rename(resume)
        log.info("checkpoint_restored", path=str(self.path))
        return True

    def discard(self) -> None:
        """Delete the copy, emptied first so that the bin holds no large file."""
        if self.path.exists():
            self.path.write_bytes(b"")
            self.path.unlink()


@dataclass(frozen=True)
class StageResult:
    """Where a stage's outputs live and whether they were reused."""

    stage: str
    hash: str
    path: Path
    cached: bool


class ArtifactStore:
    """Filesystem store with idempotent stage execution.

    ``mirror`` is an optional second root (e.g. a mounted Google Drive). Finished stages are
    copied to it and restored from it, so they outlive a machine that can disappear. Stages that
    write checkpoints can copy those too, see :class:`ResumeMirror`.
    """

    def __init__(self, root: Path, mirror: Path | None = None) -> None:
        self.root = root
        self.mirror = mirror

    def path_for(self, stage: str, h: str) -> Path:
        """Directory of a stage hash."""
        return self.root / stage / h

    def _restore(self, stage: str, h: str) -> bool:
        """Copy a finished stage back from the mirror; False when it is absent or incomplete."""
        if self.mirror is None:
            return False
        src = self.mirror / stage / h
        if not (src / "manifest.json").exists():
            return False
        missing = [o for o in Manifest.read(src).outputs if not (src / o).exists()]
        if missing:
            log.warning("mirror_incomplete", stage=stage, hash=h, missing=missing)
            return False
        _copy_dir(src, self.path_for(stage, h))
        log.info("stage_restored", stage=stage, hash=h)
        return True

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
        artifact that later looks complete. A re-run after a crash starts from an empty temp dir
        except for ``RESUME_DIR``, which ``fn`` may use to continue where it stopped.
        """
        h = stage_hash(stage, config, upstream)
        final = self.path_for(stage, h)
        if (final / "manifest.json").exists() and not force:
            log.info("stage_cached", stage=stage, hash=h)
            return StageResult(stage, h, final, cached=True)
        if not force and self._restore(stage, h):
            return StageResult(stage, h, final, cached=True)
        tmp = final.with_name(h + ".tmp")
        _clear(tmp, keep_resume=not force)
        resume = ResumeMirror.for_output(self.mirror, tmp) if self.mirror is not None else None
        if resume is not None and not force and not (tmp / RESUME_DIR).exists():
            resume.restore(tmp / RESUME_DIR)
        manifest = Manifest(stage=stage, hash=h, config=dict(config), inputs=dict(upstream), started_at=Manifest.now())
        log.info("stage_start", stage=stage, hash=h)
        metrics = fn(tmp) or {}
        shutil.rmtree(tmp / RESUME_DIR, ignore_errors=True)
        manifest.metrics = metrics
        manifest.finished_at = Manifest.now()
        manifest.outputs = sorted(p.name for p in tmp.iterdir())
        manifest.write(tmp)
        if final.exists():
            shutil.rmtree(final)
        tmp.rename(final)
        if self.mirror is not None:
            _copy_dir(final, self.mirror / stage / h)
        if resume is not None:
            resume.discard()
        log.info("stage_done", stage=stage, hash=h)
        return StageResult(stage, h, final, cached=False)
