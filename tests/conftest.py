"""Shared fixtures. Tests never touch the network."""

from __future__ import annotations

from pathlib import Path

import pytest

from semrec import stages
from semrec.config import load_config
from semrec.config.schema import Config
from semrec.pipeline import Pipeline, finish
from semrec.tracking import NoopTracker


@pytest.fixture(scope="session")
def smoke_cfg(tmp_path_factory: pytest.TempPathFactory) -> Config:
    """Smoke profile with outputs redirected into a temp dir."""
    root = tmp_path_factory.mktemp("semrec")
    return load_config("smoke", [f"artifacts_dir={root / 'artifacts'}", f"reports_dir={root / 'reports'}"])


@pytest.fixture(scope="session")
def smoke_run(smoke_cfg: Config) -> tuple[Pipeline, dict]:
    """Run the whole smoke pipeline once per session (CPU, synthetic, tiny LM)."""
    p = Pipeline(smoke_cfg, NoopTracker())
    p.run(ablations=False)
    result = finish(p, "smoke")
    return p, result


@pytest.fixture(scope="session")
def smoke_bundle(smoke_run: tuple[Pipeline, dict]) -> stages.DataBundle:
    """Loaded data artifact of the smoke run."""
    p, _ = smoke_run
    return stages.load_data(p.runs["data"].path, p.cfg.eval.split)


@pytest.fixture
def golden_dir() -> Path:
    """Directory of golden files."""
    return Path(__file__).parent / "unit" / "golden"
