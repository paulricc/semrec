"""MLflow implementation of :class:`Tracker` (local file store by default)."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class MLflowTracker:
    """Wraps MLflow. The import is lazy so tests and the API never pay for it."""

    def __init__(self, experiment: str, tracking_uri: str | None = None) -> None:
        # MLflow >= 3 gates the plain file store behind this flag; the spec asks for a local file store.
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        import mlflow

        uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or "file:./mlruns"
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment)
        self._mlflow = mlflow

    @contextmanager
    def run(self, name: str, nested: bool = False, tags: Mapping[str, str] | None = None) -> Iterator[Any]:
        with self._mlflow.start_run(run_name=name, nested=nested, tags=dict(tags or {})) as r:
            yield r

    def log_params(self, params: Mapping[str, Any]) -> None:
        flat = {k: str(v)[:500] for k, v in params.items()}
        for i in range(0, len(flat), 90):  # MLflow caps 100 params per batch
            self._mlflow.log_params(dict(list(flat.items())[i : i + 90]))

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        clean = {k.replace("@", "_at_"): float(v) for k, v in metrics.items()}
        self._mlflow.log_metrics(clean, step=step)

    def log_artifact(self, path: Path) -> None:
        if path.exists():
            self._mlflow.log_artifact(str(path))

    def run_url(self) -> str | None:
        run = self._mlflow.active_run()
        return None if run is None else f"{self._mlflow.get_tracking_uri()}#/runs/{run.info.run_id}"
