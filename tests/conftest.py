"""Shared fixtures.

Tests run against a real Redis: the rate limiter and budgets are Lua scripts, and a fake Redis
would test the fake. Set REDIS_URL to use an existing server; otherwise a throwaway
`redis-server` is started on a free port.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from redis.asyncio import Redis

from tollgate.app import create_app
from tollgate.config import Settings


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def redis_url() -> Iterator[str]:
    if os.environ.get("REDIS_URL"):
        yield os.environ["REDIS_URL"]
        return
    if not shutil.which("redis-server"):
        pytest.skip("needs redis-server on PATH or REDIS_URL")
    port = _free_port()
    proc = subprocess.Popen(
        ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 5
    while time.time() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.05)
    yield f"redis://127.0.0.1:{port}/15"
    proc.terminate()
    proc.wait(timeout=5)


@pytest.fixture
async def redis(redis_url: str) -> AsyncIterator[Redis]:
    client = Redis.from_url(redis_url, decode_responses=True)
    await client.flushdb()
    yield client
    await client.aclose()


# ---------------------------------------------------------------- fake upstream providers

API_KEY = "tg-test-key"
OTHER_KEY = "tg-other-key"


def sha(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode()).hexdigest()


class Upstream:
    """Scripted responses for fake provider hosts, plus a log of what the gateway sent."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._scripts: dict[str, list[Callable[[dict[str, Any]], httpx.Response]]] = {}
        self._default: dict[str, Callable[[dict[str, Any]], httpx.Response]] = {}

    def script(self, host: str, *responders: Callable[[dict[str, Any]], httpx.Response]) -> None:
        """Responses for the next calls to `host`, in order."""
        self._scripts.setdefault(host, []).extend(responders)

    def always(self, host: str, responder: Callable[[dict[str, Any]], httpx.Response]) -> None:
        self._default[host] = responder

    def calls_to(self, host: str) -> list[dict[str, Any]]:
        return [body for h, body in self.calls if h == host]

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        host = request.url.host
        self.calls.append((host, body))
        queue = self._scripts.get(host)
        if queue:
            return queue.pop(0)(body)
        if host in self._default:
            return self._default[host](body)
        return httpx.Response(500, json={"error": {"message": f"no script for {host}"}})


def openai_ok(text: str = "Hello!", prompt: int = 10, completion: int = 5) -> Callable[[dict], httpx.Response]:
    def respond(body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-upstream",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "total_tokens": prompt + completion,
                },
            },
        )

    return respond


def anthropic_ok(text: str = "Hi from Claude", inp: int = 12, out: int = 4) -> Callable[[dict], httpx.Response]:
    def respond(body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": inp, "output_tokens": out},
            },
        )

    return respond


def status(code: int, message: str = "upstream error", headers: dict[str, str] | None = None):
    def respond(_body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(code, json={"error": {"message": message}}, headers=headers or {})

    return respond


def sse(*events: dict[str, Any] | str, named: bool = False) -> Callable[[dict], httpx.Response]:
    """A streamed response. Anthropic-style when `named` (event: + data:), OpenAI-style otherwise."""

    def respond(_body: dict[str, Any]) -> httpx.Response:
        lines = []
        for event in events:
            if isinstance(event, str):
                lines.append(f"data: {event}\n\n")
            elif named:
                lines.append(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n")
            else:
                lines.append(f"data: {json.dumps(event)}\n\n")
        return httpx.Response(200, content="".join(lines).encode(), headers={"content-type": "text/event-stream"})

    return respond


# ---------------------------------------------------------------- settings and app


def base_settings(redis_url: str, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "redis_url": redis_url,
        "providers": {
            "openai": {"type": "openai", "base_url": "https://openai.test/v1", "api_key": "sk-up"},
            "backup": {"type": "openai", "base_url": "https://backup.test/v1", "api_key": "sk-up2"},
            "anthropic": {"type": "anthropic", "base_url": "https://anthropic.test", "api_key": "sk-ant"},
            "local": {"type": "mock"},
        },
        "routes": {
            "fast": {"targets": [{"provider": "openai", "model": "gpt-test"}]},
            "smart": {
                "targets": [
                    {"provider": "openai", "model": "gpt-test"},
                    {"provider": "backup", "model": "backup-model"},
                ]
            },
            "claude": {"targets": [{"provider": "anthropic", "model": "claude-test"}], "default_max_tokens": 256},
            "demo": {"targets": [{"provider": "local", "model": "echo"}]},
        },
        "keys": [
            {"name": "team", "key_sha256": sha(API_KEY), "rpm": 1000},
            {"name": "intern", "key_sha256": sha(OTHER_KEY), "rpm": 1000, "routes": ["demo"]},
        ],
        "prices": {
            "gpt-test": {"input": 1.0, "output": 2.0},
            "backup-model": {"input": 1.0, "output": 2.0},
            "claude-test": {"input": 3.0, "output": 15.0},
        },
        "retry": {"attempts_per_target": 2, "base_delay_s": 0, "max_delay_s": 0},
        "breaker": {"failure_threshold": 3, "cooldown_s": 60},
    }
    for key, value in overrides.items():
        data[key] = value
    return Settings.model_validate(data)


@pytest.fixture
def upstream() -> Upstream:
    return Upstream()


@pytest.fixture
def gateway(redis: Redis, redis_url: str, upstream: Upstream):
    """Factory: `async with gateway(**overrides) as (client, app):`."""

    @asynccontextmanager
    async def make(**overrides: Any):
        settings = base_settings(redis_url, **overrides)
        upstream_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream.handler))
        app = create_app(settings, redis=redis, http_client=upstream_client)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://gateway", headers={"authorization": f"Bearer {API_KEY}"}
            ) as client:
                yield client, app
        await upstream_client.aclose()

    return make


def chat(model: str = "fast", content: str = "Hello", **extra: Any) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "user", "content": content}], **extra}


def parse_sse(text: str) -> list[dict[str, Any] | str]:
    out: list[dict[str, Any] | str] = []
    for block in text.strip().split("\n\n"):
        data = block.removeprefix("data: ")
        out.append(data if data == "[DONE]" else json.loads(data))
    return out
