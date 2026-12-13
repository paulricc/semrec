"""Timing helpers used for latency and throughput reporting."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class Timer:
    """Wall-clock timer result in seconds."""

    seconds: float = 0.0


@contextmanager
def timed() -> Iterator[Timer]:
    """Context manager measuring wall-clock time with a monotonic clock."""
    t = Timer()
    start = time.perf_counter()
    try:
        yield t
    finally:
        t.seconds = time.perf_counter() - start
