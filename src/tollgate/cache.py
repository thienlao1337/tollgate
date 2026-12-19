"""Exact-match response cache for deterministic requests.

Only non-streaming requests with an explicit `temperature: 0` are cached: for anything else a
repeated prompt is supposed to produce a different answer.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from redis.asyncio import Redis

from tollgate.schemas import ChatRequest

# Fields that don't change the answer.
_IGNORED_FIELDS = {"stream", "stream_options", "user", "metadata"}


def is_cacheable(request: ChatRequest) -> bool:
    return not request.stream and request.temperature == 0 and (request.model_extra or {}).get("n", 1) == 1


def cache_key(request: ChatRequest, scope: str) -> str:
    body = request.model_dump(exclude_none=True, exclude=_IGNORED_FIELDS)
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    return f"tollgate:cache:{scope}:{digest}"


class ResponseCache:
    def __init__(self, redis: Redis, ttl_s: int):
        self._redis = redis
        self._ttl = ttl_s

    async def get(self, key: str) -> dict[str, Any] | None:
        raw = await self._redis.get(key)
        return json.loads(raw) if raw else None

    async def put(self, key: str, body: dict[str, Any]) -> None:
        await self._redis.set(key, json.dumps(body), ex=self._ttl)
