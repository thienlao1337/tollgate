"""A local provider for demos, load tests and failure drills. No network, deterministic output."""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncGenerator
from typing import Any

from tollgate.providers.base import RETRYABLE_STATUSES, Completion, ProviderError
from tollgate.schemas import ChatRequest, Usage, completion_id, now
from tollgate.tokens import estimate_prompt_tokens


class MockProvider:
    def __init__(
        self,
        name: str,
        latency_ms: int = 0,
        fail_with_status: int | None = None,
        *,
        latency_jitter_ms: int = 0,
        fail_rate: float = 0.0,
        rng: random.Random | None = None,
    ):
        self.name = name
        self.latency_s = latency_ms / 1000
        self.jitter_s = latency_jitter_ms / 1000
        self.fail_with_status = fail_with_status
        self.fail_rate = fail_rate
        self._rng = rng or random.Random()

    def _reply(self, request: ChatRequest) -> str:
        last_user = next((m for m in reversed(request.messages) if m.role == "user"), None)
        text = last_user.content if last_user and isinstance(last_user.content, str) else "..."
        return f"Echo from {self.name}: {text}"

    async def _wait_or_fail(self) -> None:
        delay = self.latency_s + self._rng.uniform(-self.jitter_s, self.jitter_s)
        if delay > 0:
            await asyncio.sleep(delay)
        status = self.fail_with_status
        if status is None and self.fail_rate and self._rng.random() < self.fail_rate:
            status = 503
        if status:
            raise ProviderError(
                f"{self.name} configured to fail with HTTP {status}",
                status=status,
                retryable=status in RETRYABLE_STATUSES,
            )

    async def complete(self, request: ChatRequest, model: str, default_max_tokens: int) -> Completion:
        await self._wait_or_fail()
        reply = self._reply(request)
        usage = Usage(prompt_tokens=estimate_prompt_tokens(request), completion_tokens=len(reply.split()))
        body = {
            "id": completion_id(),
            "object": "chat.completion",
            "created": now(),
            "model": request.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
            "usage": usage.as_openai(),
        }
        return Completion(body=body, usage=usage)

    async def stream(
        self, request: ChatRequest, model: str, default_max_tokens: int, usage: Usage
    ) -> AsyncGenerator[dict[str, Any], None]:
        await self._wait_or_fail()
        words = self._reply(request).split()
        usage.prompt_tokens = estimate_prompt_tokens(request)
        chunk_id, created = completion_id(), now()

        def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
            return {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": request.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        yield chunk({"role": "assistant", "content": ""})
        for i, word in enumerate(words):
            usage.completion_tokens = i + 1
            yield chunk({"content": word if i == 0 else " " + word})
        yield chunk({}, "stop")
