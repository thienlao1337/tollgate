"""Anthropic Messages API behind an OpenAI-shaped interface.

Requests are translated OpenAI -> Anthropic and responses (including streamed events and tool
calls) Anthropic -> OpenAI. The translation functions are pure, so they're tested directly.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from tollgate.providers.base import Completion, ProviderError, iter_sse
from tollgate.schemas import ChatMessage, ChatRequest, Usage, completion_id, now

ANTHROPIC_VERSION = "2023-06-01"

FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "pause_turn": "stop",
    "refusal": "content_filter",
}


# ---------------------------------------------------------------- request translation


def _text_of(content: str | list[dict[str, Any]] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if part.get("type") == "text")


def _content_blocks(content: str | list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks: list[dict[str, Any]] = []
    for part in content:
        kind = part.get("type")
        if kind == "text":
            blocks.append({"type": "text", "text": part.get("text", "")})
        elif kind == "image_url":
            url = (part.get("image_url") or {}).get("url", "")
            if url.startswith("data:"):
                header, _, data = url.partition(",")
                media_type = header[5:].split(";")[0] or "image/png"
                blocks.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}})
            else:
                blocks.append({"type": "image", "source": {"type": "url", "url": url}})
    return blocks


def _message_blocks(message: ChatMessage) -> tuple[str, list[dict[str, Any]]]:
    """Anthropic role and content blocks for one OpenAI message (system messages excluded)."""
    if message.role == "tool":
        result = {
            "type": "tool_result",
            "tool_use_id": message.tool_call_id or "",
            "content": _text_of(message.content),
        }
        return "user", [result]
    blocks = _content_blocks(message.content)
    if message.role == "assistant":
        for call in message.tool_calls or []:
            function = call.get("function") or {}
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = {"_raw": function.get("arguments")}
            blocks.append(
                {"type": "tool_use", "id": call.get("id", ""), "name": function.get("name", ""), "input": arguments}
            )
        return "assistant", blocks
    return "user", blocks


def _tool_choice(choice: str | dict[str, Any] | None) -> dict[str, Any] | None:
    if choice is None:
        return None
    if isinstance(choice, str):
        return {"auto": {"type": "auto"}, "none": {"type": "none"}, "required": {"type": "any"}}.get(choice)
    name = (choice.get("function") or {}).get("name")
    return {"type": "tool", "name": name} if name else None


def to_anthropic(request: ChatRequest, model: str, default_max_tokens: int) -> dict[str, Any]:
    system_parts: list[str] = []
    messages: list[dict[str, Any]] = []
    for message in request.messages:
        if message.role in ("system", "developer"):
            system_parts.append(_text_of(message.content))
            continue
        role, blocks = _message_blocks(message)
        if not blocks:
            continue
        # Anthropic expects user and assistant turns to alternate: merge neighbours with the same role
        # (this also groups several tool results into one user turn).
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].extend(blocks)
        else:
            messages.append({"role": role, "content": blocks})

    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": request.output_cap(default_max_tokens),
    }
    if system_parts:
        body["system"] = "\n\n".join(p for p in system_parts if p)
    if request.temperature is not None:
        body["temperature"] = min(request.temperature, 1.0)  # Anthropic's range is 0..1
    if request.top_p is not None:
        body["top_p"] = request.top_p
    if request.stop:
        body["stop_sequences"] = [request.stop] if isinstance(request.stop, str) else list(request.stop)
    if request.tools:
        body["tools"] = [
            {
                "name": tool["function"]["name"],
                "description": tool["function"].get("description", ""),
                "input_schema": tool["function"].get("parameters") or {"type": "object", "properties": {}},
            }
            for tool in request.tools
            if tool.get("type") == "function" and "function" in tool
        ]
    choice = _tool_choice(request.tool_choice)
    if choice is not None:
        body["tool_choice"] = choice
    if request.user:
        body["metadata"] = {"user_id": request.user}
    return body


# ---------------------------------------------------------------- response translation


def from_anthropic(data: dict[str, Any], route: str) -> Completion:
    text: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in data.get("content", []):
        if block.get("type") == "text":
            text.append(block.get("text", ""))
        elif block.get("type") == "tool_use":
            tool_calls.append(
                {
                    "id": block.get("id", ""),
                    "type": "function",
                    "function": {"name": block.get("name", ""), "arguments": json.dumps(block.get("input", {}))},
                }
            )
    message: dict[str, Any] = {"role": "assistant", "content": "".join(text) or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    raw_usage = data.get("usage") or {}
    usage = Usage(prompt_tokens=raw_usage.get("input_tokens", 0), completion_tokens=raw_usage.get("output_tokens", 0))
    body = {
        "id": completion_id(),
        "object": "chat.completion",
        "created": now(),
        "model": route,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": FINISH_REASONS.get(data.get("stop_reason") or "", "stop"),
            }
        ],
        "usage": usage.as_openai(),
    }
    return Completion(body=body, usage=usage)


class StreamTranslator:
    """Turns Anthropic stream events into OpenAI chunks, one event at a time."""

    def __init__(self, route: str, usage: Usage):
        self.id = completion_id()
        self.created = now()
        self.route = route
        self.usage = usage
        self._tool_index: dict[int, int] = {}  # Anthropic block index -> OpenAI tool_calls index

    def _chunk(self, delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
        return {
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.route,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }

    def feed(self, event: str | None, data: dict[str, Any]) -> list[dict[str, Any]]:
        kind = data.get("type", event)
        if kind == "message_start":
            usage = (data.get("message") or {}).get("usage") or {}
            self.usage.prompt_tokens = usage.get("input_tokens", 0)
            self.usage.completion_tokens = usage.get("output_tokens", 0)
            return [self._chunk({"role": "assistant", "content": ""})]
        if kind == "content_block_start":
            block = data.get("content_block") or {}
            if block.get("type") == "tool_use":
                index = len(self._tool_index)
                self._tool_index[data.get("index", 0)] = index
                call = {
                    "index": index,
                    "id": block.get("id", ""),
                    "type": "function",
                    "function": {"name": block.get("name", ""), "arguments": ""},
                }
                return [self._chunk({"tool_calls": [call]})]
            if block.get("type") == "text" and block.get("text"):
                return [self._chunk({"content": block["text"]})]
            return []
        if kind == "content_block_delta":
            delta = data.get("delta") or {}
            if delta.get("type") == "text_delta":
                return [self._chunk({"content": delta.get("text", "")})]
            if delta.get("type") == "input_json_delta":
                index = self._tool_index.get(data.get("index", 0), 0)
                call = {"index": index, "function": {"arguments": delta.get("partial_json", "")}}
                return [self._chunk({"tool_calls": [call]})]
            return []
        if kind == "message_delta":
            usage = data.get("usage") or {}
            if "output_tokens" in usage:
                self.usage.completion_tokens = usage["output_tokens"]
            if "input_tokens" in usage:
                self.usage.prompt_tokens = usage["input_tokens"]
            reason = (data.get("delta") or {}).get("stop_reason")
            return [self._chunk({}, FINISH_REASONS.get(reason or "", "stop"))]
        if kind == "error":
            error = data.get("error") or {}
            raise ProviderError(f"anthropic stream error: {error.get('message', error)}", retryable=False)
        return []


# ---------------------------------------------------------------- provider


class AnthropicProvider:
    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        client: httpx.AsyncClient,
        timeout_s: float,
    ):
        self.name = name
        self._url = (base_url or "https://api.anthropic.com").rstrip("/") + "/v1/messages"
        self._headers = {"x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION}
        self._client = client
        self._timeout = timeout_s

    async def complete(self, request: ChatRequest, model: str, default_max_tokens: int) -> Completion:
        body = to_anthropic(request, model, default_max_tokens)
        try:
            response = await self._client.post(self._url, json=body, headers=self._headers, timeout=self._timeout)
        except httpx.TransportError as exc:
            raise ProviderError.from_transport(self.name, exc) from exc
        if response.status_code != 200:
            raise ProviderError.from_response(self.name, response)
        return from_anthropic(response.json(), request.model)

    async def stream(
        self, request: ChatRequest, model: str, default_max_tokens: int, usage: Usage
    ) -> AsyncGenerator[dict[str, Any], None]:
        body = to_anthropic(request, model, default_max_tokens)
        body["stream"] = True
        translator = StreamTranslator(request.model, usage)
        try:
            async with self._client.stream(
                "POST", self._url, json=body, headers=self._headers, timeout=self._timeout
            ) as response:
                if response.status_code != 200:
                    await response.aread()
                    raise ProviderError.from_response(self.name, response)
                async for event, data in iter_sse(response):
                    for chunk in translator.feed(event, json.loads(data)):
                        yield chunk
        except httpx.TransportError as exc:
            raise ProviderError.from_transport(self.name, exc) from exc
