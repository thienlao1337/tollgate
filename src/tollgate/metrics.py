"""Prometheus metrics. Each app instance owns its registry, so tests can build many apps."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "tollgate_requests", "Chat requests by route and outcome", ["key", "route", "status"], registry=r
        )
        self.request_seconds = Histogram(
            "tollgate_request_duration_seconds",
            "Time to full response (or first chunk for streams)",
            ["route", "stream"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.upstream = Counter(
            "tollgate_upstream_calls", "Calls to providers by outcome", ["provider", "outcome"], registry=r
        )
        self.upstream_seconds = Histogram(
            "tollgate_upstream_duration_seconds", "Provider latency", ["provider"], buckets=LATENCY_BUCKETS, registry=r
        )
        self.fallbacks = Counter(
            "tollgate_fallbacks", "Requests served by a target other than the first", ["route"], registry=r
        )
        self.tokens = Counter("tollgate_tokens", "Tokens processed", ["key", "model", "kind"], registry=r)
        self.cost = Counter("tollgate_cost_usd", "Spend in USD", ["key", "model"], registry=r)
        self.cache = Counter("tollgate_cache", "Cache lookups", ["result"], registry=r)
        self.rejected = Counter("tollgate_rejected", "Requests refused by a limit", ["key", "reason"], registry=r)
        self.breaker_open = Gauge(
            "tollgate_breaker_open", "1 while a provider's circuit breaker is open", ["provider"], registry=r
        )
