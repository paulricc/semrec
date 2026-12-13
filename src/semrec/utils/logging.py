"""Structured logging via structlog. Never use ``print`` in library code."""

from __future__ import annotations

import logging
import os
import sys
from typing import Any

import structlog


def configure_logging(level: str | None = None, json_logs: bool | None = None) -> None:
    """Configure structlog once. JSON output when ``SEMREC_LOG_JSON=1`` (serving)."""
    lvl = (level or os.environ.get("SEMREC_LOG_LEVEL", "INFO")).upper()
    use_json = json_logs if json_logs is not None else os.environ.get("SEMREC_LOG_JSON") == "1"
    logging.basicConfig(stream=sys.stderr, level=getattr(logging, lvl, logging.INFO), format="%(message)s")
    renderer: Any = structlog.processors.JSONRenderer() if use_json else structlog.dev.ConsoleRenderer()
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(getattr(logging, lvl, logging.INFO)),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str = "semrec") -> Any:
    """Return a bound structlog logger."""
    return structlog.get_logger(name)
