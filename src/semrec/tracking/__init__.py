"""Experiment tracking behind a small protocol."""

from semrec.tracking.base import NoopTracker, Tracker
from semrec.tracking.mlflow_tracker import MLflowTracker

__all__ = ["MLflowTracker", "NoopTracker", "Tracker", "make_tracker"]


def make_tracker(kind: str, experiment: str, tracking_uri: str | None = None) -> Tracker:
    """Factory: ``mlflow`` or ``noop``. W&B can be added behind the same protocol."""
    if kind == "mlflow":
        return MLflowTracker(experiment, tracking_uri)
    return NoopTracker()
