"""OpenAI and any OpenAI-compatible API (Azure OpenAI proxies, Groq, Together, vLLM, Ollama...)."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from tollgate.providers.base import Completion, ProviderError, iter_sse
from tollgate.schemas import ChatRequest, Usage


class OpenAIProvider:
    def __init__(self, name: str, base_url: str, api_key: str, client: httpx.AsyncClient, timeout_s: float):
        self.name = name
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client
        self._timeout = timeout_s

    async def complete(self, request: ChatRequest, model: str, default_max_tokens: int) -> Completion:
        body = request.upstream_body(model)
        body.pop("stream", None)
        body.pop("stream_options", None)
        try:
            response = await self._client.post(self._url, json=body, headers=self._headers, timeout=self._timeout)
        except httpx.TransportError as exc:
            raise ProviderError.from_transport(self.name, exc) from exc
        if response.status_code != 200:
            raise ProviderError.from_response(self.name, response)
        data = response.json()
        usage = data.get("usage") or {}
        return Completion(
            body=data,
            usage=Usage(
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
            ),
        )

    async def stream(
        self, request: ChatRequest, model: str, default_max_tokens: int, usage: Usage
    ) -> AsyncGenerator[dict[str, Any], None]:
        body = request.upstream_body(model)
        body["stream"] = True
        # Always ask for usage so budgets are charged correctly; the gateway decides whether
        # the client sees the usage chunk.
        body["stream_options"] = {"include_usage": True}
        try:
            async with self._client.stream(
                "POST", self._url, json=body, headers=self._headers, timeout=self._timeout
            ) as response:
                if response.status_code != 200:
                    await response.aread()
                    raise ProviderError.from_response(self.name, response)
                async for _event, data in iter_sse(response):
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if chunk.get("usage"):
                        usage.prompt_tokens = chunk["usage"].get("prompt_tokens", 0)
                        usage.completion_tokens = chunk["usage"].get("completion_tokens", 0)
                    if chunk.get("choices"):
                        chunk.pop("usage", None)
                        yield chunk
        except httpx.TransportError as exc:
            raise ProviderError.from_transport(self.name, exc) from exc
