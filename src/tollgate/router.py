"""Picks a provider for each request: retries, circuit breakers, fallbacks."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from tollgate.config import RouteConfig, Settings, Target
from tollgate.errors import bad_request, upstream_unavailable
from tollgate.metrics import Metrics
from tollgate.providers.base import Completion, Provider, ProviderError
from tollgate.resilience import BreakerState, CircuitBreaker, backoff_delay
from tollgate.schemas import ChatRequest, Usage


@dataclass
class Attempt:
    provider: str
    model: str
    outcome: str  # ok | error | breaker_open | client_error
    detail: str = ""


@dataclass
class Routed:
    target: Target
    attempts: list[Attempt] = field(default_factory=list)


@dataclass
class RoutedCompletion(Routed):
    completion: Completion | None = None


@dataclass
class RoutedStream(Routed):
    first_chunk: dict[str, Any] | None = None
    rest: AsyncIterator[dict[str, Any]] | None = None
    usage: Usage = field(default_factory=Usage)
    breaker: CircuitBreaker | None = None


class Router:
    def __init__(
        self,
        settings: Settings,
        providers: dict[str, Provider],
        metrics: Metrics,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self._settings = settings
        self._providers = providers
        self._metrics = metrics
        self._sleep = sleep
        self.breakers = {
            name: CircuitBreaker(settings.breaker.failure_threshold, settings.breaker.cooldown_s) for name in providers
        }

    def _update_breaker_gauge(self, provider: str) -> None:
        is_open = self.breakers[provider].state is BreakerState.OPEN
        self._metrics.breaker_open.labels(provider).set(1 if is_open else 0)

    async def _run(self, route_name: str, route: RouteConfig, call: Callable[[Provider, Target], Awaitable[Any]]):
        """Try each target in order; returns (result, Routed-attempts, target) or raises GatewayError."""
        retry = self._settings.retry
        attempts: list[Attempt] = []
        for target in route.targets:
            provider = self._providers[target.provider]
            breaker = self.breakers[target.provider]
            for attempt_no in range(1, retry.attempts_per_target + 1):
                if not breaker.allow():
                    attempts.append(Attempt(target.provider, target.model, "breaker_open"))
                    self._metrics.upstream.labels(target.provider, "breaker_open").inc()
                    break
                started = time.perf_counter()
                try:
                    result = await call(provider, target)
                except ProviderError as exc:
                    self._metrics.upstream_seconds.labels(target.provider).observe(time.perf_counter() - started)
                    if exc.client_error:
                        # The provider is healthy; the request is what's wrong. Falling back would just
                        # repeat the same mistake on another bill.
                        breaker.record_success()
                        self._metrics.upstream.labels(target.provider, "client_error").inc()
                        raise bad_request(str(exc), code="upstream_rejected_request") from exc
                    breaker.record_failure()
                    self._update_breaker_gauge(target.provider)
                    self._metrics.upstream.labels(target.provider, "error").inc()
                    attempts.append(Attempt(target.provider, target.model, "error", str(exc)))
                    if not exc.retryable or attempt_no == retry.attempts_per_target:
                        break
                    await self._sleep(
                        backoff_delay(attempt_no, retry.base_delay_s, retry.max_delay_s, exc.retry_after_s)
                    )
                    continue
                except asyncio.CancelledError:
                    breaker.abandon()  # the client went away; that says nothing about the provider
                    raise
                except Exception as exc:  # malformed upstream response or an adapter bug: try the next target
                    breaker.record_failure()
                    self._update_breaker_gauge(target.provider)
                    self._metrics.upstream.labels(target.provider, "error").inc()
                    attempts.append(Attempt(target.provider, target.model, "error", f"{type(exc).__name__}: {exc}"))
                    break
                self._metrics.upstream_seconds.labels(target.provider).observe(time.perf_counter() - started)
                self._metrics.upstream.labels(target.provider, "ok").inc()
                breaker.record_success()
                self._update_breaker_gauge(target.provider)
                attempts.append(Attempt(target.provider, target.model, "ok"))
                if target is not route.targets[0]:  # a retry that succeeded on the same target isn't a fallback
                    self._metrics.fallbacks.labels(route_name).inc()
                return result, attempts, target
        summary = "; ".join(f"{a.provider}/{a.model}: {a.detail or a.outcome}" for a in attempts)
        raise upstream_unavailable(f"All providers for '{route_name}' failed. {summary}")

    async def complete(self, route_name: str, route: RouteConfig, request: ChatRequest) -> RoutedCompletion:
        async def call(provider: Provider, target: Target) -> Completion:
            return await provider.complete(request, target.model, route.default_max_tokens)

        completion, attempts, target = await self._run(route_name, route, call)
        return RoutedCompletion(target=target, attempts=attempts, completion=completion)

    async def open_stream(self, route_name: str, route: RouteConfig, request: ChatRequest) -> RoutedStream:
        """Start a stream and wait for its first chunk.

        Fallback is only possible until the first byte reaches the client, so the first chunk is
        pulled here, inside the retry loop. Errors after that point end the stream instead.
        """

        async def call(provider: Provider, target: Target) -> tuple[dict[str, Any] | None, Any, Usage]:
            usage = Usage()
            stream = provider.stream(request, target.model, route.default_max_tokens, usage)
            try:
                first = await anext(stream)
            except StopAsyncIteration:
                first = None
            except BaseException:
                await stream.aclose()
                raise
            return first, stream, usage

        (first, stream, usage), attempts, target = await self._run(route_name, route, call)
        return RoutedStream(
            target=target,
            attempts=attempts,
            first_chunk=first,
            rest=stream,
            usage=usage,
            breaker=self.breakers[target.provider],
        )
