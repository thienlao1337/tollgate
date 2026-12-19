"""HTTP API: an OpenAI-compatible surface in front of the router."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import ValidationError
from redis.asyncio import Redis

from tollgate import errors
from tollgate.cache import ResponseCache, cache_key, is_cacheable
from tollgate.config import KeyConfig, Settings
from tollgate.limits import Limiter, Reservation
from tollgate.metrics import Metrics
from tollgate.pricing import MICRO, cost_micro_usd, to_usd, worst_case_micro_usd
from tollgate.providers.anthropic import AnthropicProvider
from tollgate.providers.base import Provider, ProviderError
from tollgate.providers.mock import MockProvider
from tollgate.providers.openai import OpenAIProvider
from tollgate.router import Routed, Router
from tollgate.schemas import ChatRequest, Usage
from tollgate.tokens import estimate_prompt_tokens

log = logging.getLogger("tollgate")


def build_providers(settings: Settings, client: httpx.AsyncClient) -> dict[str, Provider]:
    providers: dict[str, Provider] = {}
    for name, cfg in settings.providers.items():
        if cfg.type == "openai":
            providers[name] = OpenAIProvider(name, cfg.base_url, cfg.api_key, client, cfg.timeout_s)
        elif cfg.type == "anthropic":
            providers[name] = AnthropicProvider(name, cfg.base_url, cfg.api_key, client, cfg.timeout_s)
        else:
            providers[name] = MockProvider(
                name,
                cfg.latency_ms,
                cfg.fail_with_status,
                latency_jitter_ms=cfg.latency_jitter_ms,
                fail_rate=cfg.fail_rate,
            )
    return providers


def _seconds_until_utc_midnight() -> float:
    now = datetime.now(UTC)
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return (tomorrow - now).total_seconds()


def _sse(data: dict[str, Any] | str) -> bytes:
    payload = data if isinstance(data, str) else json.dumps(data, separators=(",", ":"))
    return f"data: {payload}\n\n".encode()


class Gateway:
    """Request handling, kept separate from FastAPI wiring so the logic reads top to bottom."""

    def __init__(self, settings: Settings, redis: Redis, router: Router, metrics: Metrics):
        self.settings = settings
        self.redis = redis
        self.router = router
        self.metrics = metrics
        self.limiter = Limiter(redis)
        self.cache = ResponseCache(redis, settings.cache.ttl_s)
        self._keys = {k.key_sha256: k for k in settings.keys}

    # ------------------------------------------------------------ auth

    def authenticate(self, request: Request) -> KeyConfig:
        header = request.headers.get("authorization", "")
        token = header[7:].strip() if header.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
        if not token:
            raise errors.unauthorized("Missing API key. Send it as 'Authorization: Bearer <key>'.")
        key = self._keys.get(hashlib.sha256(token.encode()).hexdigest())
        if key is None:
            raise errors.unauthorized()
        return key

    def allowed_routes(self, key: KeyConfig) -> list[str]:
        return [r for r in self.settings.routes if key.routes is None or r in key.routes]

    # ------------------------------------------------------------ chat

    async def chat(self, request: Request, request_id: str) -> Response:
        key = self.authenticate(request)
        request.state.key_label = key.name
        try:
            body = await request.json()
            # JSON may carry lone surrogates ("\ud83d") that no upstream can encode. Caught later,
            # the encoding error would count as a provider failure, and a few such requests from
            # one client would open the breaker for every key. UnicodeEncodeError is a ValueError.
            json.dumps(body, ensure_ascii=False).encode("utf-8")
            chat = ChatRequest.model_validate(body)
        except (ValidationError, ValueError) as exc:
            raise errors.bad_request(f"Invalid request body: {exc}") from exc

        route = self.settings.routes.get(chat.model)
        # Only known route names become metric labels, so arbitrary input can't create new series.
        request.state.route_label = chat.model if route is not None else "unknown"
        if route is None:
            available = ", ".join(self.allowed_routes(key)) or "none"
            raise errors.not_found(f"Unknown model '{chat.model}'. Models available to this key: {available}.")
        if key.routes is not None and chat.model not in key.routes:
            raise errors.forbidden(f"This key may not use '{chat.model}'.")

        decision = await self.limiter.take(key.name, key.rpm)
        if not decision.allowed:
            self.metrics.rejected.labels(key.name, "rate_limit").inc()
            raise errors.rate_limited(
                f"Rate limit of {key.rpm} requests per minute reached.", "rate_limited", decision.retry_after_s
            )
        headers = {"x-request-id": request_id, "x-ratelimit-remaining-requests": str(decision.remaining)}

        cache_id = None
        if self.settings.cache.enabled and is_cacheable(chat):
            scope = "shared" if self.settings.cache.shared_between_keys else key.name
            cache_id = cache_key(chat, scope)
            cached = await self.cache.get(cache_id)
            if cached is not None:
                self.metrics.cache.labels("hit").inc()
                return JSONResponse(cached, headers={**headers, "x-tollgate-cache": "hit"})
            self.metrics.cache.labels("miss").inc()

        reservation = await self._reserve_budget(
            key, route_models=[t.model for t in route.targets], chat=chat, default_cap=route.default_max_tokens
        )
        try:
            if chat.stream:
                return await self._stream(key, chat, route, reservation, headers)
            return await self._complete(key, chat, route, reservation, headers, cache_id)
        except BaseException:
            if reservation is not None:
                await self.limiter.settle(reservation, 0)  # nothing was spent: give the hold back
            raise

    async def _reserve_budget(
        self, key: KeyConfig, route_models: list[str], chat: ChatRequest, default_cap: int
    ) -> Reservation | None:
        if key.daily_budget_usd is None:
            return None
        worst_case = worst_case_micro_usd(
            self.settings.prices, route_models, estimate_prompt_tokens(chat), chat.output_cap(default_cap)
        )
        limit = int(key.daily_budget_usd * MICRO)
        reservation = await self.limiter.reserve(key.name, limit, worst_case)
        if reservation is None:
            self.metrics.rejected.labels(key.name, "budget").inc()
            spent = to_usd(await self.limiter.spent_today(key.name))
            raise errors.rate_limited(
                f"Daily budget of ${key.daily_budget_usd:.2f} would be exceeded "
                f"(spent ${spent:.4f}, this request may cost up to ${to_usd(worst_case):.4f}). Resets at 00:00 UTC.",
                "budget_exceeded",
                _seconds_until_utc_midnight(),
            )
        return reservation

    async def _charge(self, key: KeyConfig, model: str, usage: Usage, reservation: Reservation | None) -> int:
        cost = cost_micro_usd(self.settings.prices, model, usage)
        if reservation is not None:
            await self.limiter.settle(reservation, cost)
        else:
            await self.limiter.record(key.name, cost)
        self.metrics.tokens.labels(key.name, model, "prompt").inc(usage.prompt_tokens)
        self.metrics.tokens.labels(key.name, model, "completion").inc(usage.completion_tokens)
        self.metrics.cost.labels(key.name, model).inc(to_usd(cost))
        return cost

    @staticmethod
    def _routing_headers(routed: Routed) -> dict[str, str]:
        return {
            "x-tollgate-provider": routed.target.provider,
            "x-tollgate-model": routed.target.model,
            "x-tollgate-attempts": str(len(routed.attempts)),
        }

    async def _complete(self, key, chat, route, reservation, headers, cache_id) -> Response:
        started = time.perf_counter()
        routed = await self.router.complete(chat.model, route, chat)
        self.metrics.request_seconds.labels(chat.model, "false").observe(time.perf_counter() - started)
        assert routed.completion is not None
        body = routed.completion.body
        body["model"] = routed.target.model
        cost = await self._charge(key, routed.target.model, routed.completion.usage, reservation)
        if cache_id is not None:
            await self.cache.put(cache_id, body)
        return JSONResponse(
            body,
            headers={
                **headers,
                **self._routing_headers(routed),
                "x-tollgate-cost-usd": f"{to_usd(cost):.6f}",
                **({"x-tollgate-cache": "miss"} if cache_id else {}),
            },
        )

    async def _stream(self, key, chat, route, reservation, headers) -> Response:
        started = time.perf_counter()
        routed = await self.router.open_stream(chat.model, route, chat)
        self.metrics.request_seconds.labels(chat.model, "true").observe(time.perf_counter() - started)
        include_usage = bool((chat.model_extra.get("stream_options") or {}).get("include_usage"))
        model = routed.target.model

        async def body() -> AsyncIterator[bytes]:
            last: dict[str, Any] | None = None
            try:
                chunk = routed.first_chunk
                if chunk is not None:
                    chunk["model"] = model
                    last = chunk
                    yield _sse(chunk)
                assert routed.rest is not None
                async for chunk in routed.rest:
                    chunk["model"] = model
                    last = chunk
                    yield _sse(chunk)
                if include_usage and last is not None:
                    yield _sse({**last, "choices": [], "usage": routed.usage.as_openai()})
                yield _sse("[DONE]")
            except ProviderError as exc:
                # Headers are already sent, so the only way to report this is inside the stream.
                if routed.breaker is not None:
                    routed.breaker.record_failure()
                log.warning("stream from %s broke off: %s", routed.target.provider, exc)
                yield _sse({"error": {"message": str(exc), "type": "api_error", "code": "upstream_stream_error"}})
                yield _sse("[DONE]")
            finally:
                await self._charge(key, model, routed.usage, reservation)

        return StreamingResponse(
            body(),
            media_type="text/event-stream",
            headers={**headers, **self._routing_headers(routed), "cache-control": "no-cache"},
        )

    # ------------------------------------------------------------ other endpoints

    async def usage(self, request: Request) -> dict[str, Any]:
        key = self.authenticate(request)
        spent = to_usd(await self.limiter.spent_today(key.name))
        budget = key.daily_budget_usd
        return {
            "key": key.name,
            "date": datetime.now(UTC).strftime("%Y-%m-%d"),
            "spent_usd": round(spent, 6),
            "daily_budget_usd": budget,
            "remaining_usd": None if budget is None else round(max(0.0, budget - spent), 6),
            "requests_per_minute": key.rpm,
        }


def create_app(
    settings: Settings,
    *,
    redis: Redis | None = None,
    http_client: httpx.AsyncClient | None = None,
    providers: dict[str, Provider] | None = None,
) -> FastAPI:
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        own_redis = redis is None
        own_client = http_client is None
        r = redis or Redis.from_url(settings.redis_url, decode_responses=True)
        client = http_client or httpx.AsyncClient(
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50)
        )
        router = Router(settings, providers or build_providers(settings, client), metrics)
        app.state.gateway = Gateway(settings, r, router, metrics)
        try:
            yield
        finally:
            if own_client:
                await client.aclose()
            if own_redis:
                await r.aclose()

    app = FastAPI(title="tollgate", version="0.1.0", lifespan=lifespan, docs_url=None, redoc_url=None)

    def gateway(request: Request) -> Gateway:
        return request.app.state.gateway

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        gw = gateway(request)
        status = 500
        try:
            response = await gw.chat(request, request_id)
            status = response.status_code
            return response
        except errors.GatewayError as exc:
            status = exc.status
            return exc.response(request_id)
        finally:
            key_label = getattr(request.state, "key_label", "unknown")
            route_label = getattr(request.state, "route_label", "unknown")
            gw.metrics.requests.labels(key_label, route_label, str(status)).inc()

    @app.get("/v1/models", response_model=None)
    async def models(request: Request) -> dict[str, Any] | JSONResponse:
        gw = gateway(request)
        try:
            key = gw.authenticate(request)
        except errors.GatewayError as exc:
            return exc.response("")
        return {
            "object": "list",
            "data": [
                {"id": r, "object": "model", "created": 0, "owned_by": "tollgate"} for r in gw.allowed_routes(key)
            ],
        }

    @app.get("/v1/usage")
    async def usage(request: Request) -> Any:
        try:
            return await gateway(request).usage(request)
        except errors.GatewayError as exc:
            return exc.response("")

    @app.get("/healthz")
    async def healthz(request: Request) -> Response:
        try:
            await gateway(request).redis.ping()
        except Exception as exc:  # report any Redis problem as unhealthy instead of a 500
            return JSONResponse({"status": "unhealthy", "redis": str(exc)}, status_code=503)
        return JSONResponse({"status": "ok"})

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app
