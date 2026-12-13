"""Prometheus metrics and request-scoped structured logging."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.5, 5.0)


class Telemetry:
    """Per-app registry so tests can create many apps without duplicate-metric errors."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter("semrec_requests_total", "Recommend requests", ["status"], registry=self.registry)
        self.latency = Histogram(
            "semrec_request_latency_seconds",
            "Recommend latency",
            buckets=BUCKETS,
            registry=self.registry,
        )
        self.fallbacks = Counter("semrec_fallback_total", "Popularity fallbacks", ["reason"], registry=self.registry)
        self.errors = Counter("semrec_errors_total", "Errors by type", ["type"], registry=self.registry)

    def render(self) -> bytes:
        """Prometheus text exposition."""
        return bytes(generate_latest(self.registry))
