"""What every upstream adapter provides, and how upstream failures are classified."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any, Protocol

import httpx

from tollgate.schemas import ChatRequest, Usage

# 529 is Anthropic's "overloaded".
RETRYABLE_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
# The request itself is wrong: another provider would reject it too, so don't fall back.
CLIENT_ERROR_STATUSES = frozenset({400, 413, 422})


class ProviderError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
        client_error: bool = False,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.client_error = client_error
        self.retry_after_s = retry_after_s

    @classmethod
    def from_response(cls, provider: str, response: httpx.Response) -> ProviderError:
        status = response.status_code
        detail = _error_detail(response)
        return cls(
            f"{provider} returned HTTP {status}: {detail}",
            status=status,
            retryable=status in RETRYABLE_STATUSES,
            client_error=status in CLIENT_ERROR_STATUSES,
            retry_after_s=parse_retry_after(response.headers.get("retry-after")),
        )

    @classmethod
    def from_transport(cls, provider: str, exc: httpx.TransportError) -> ProviderError:
        kind = "timed out" if isinstance(exc, httpx.TimeoutException) else "connection failed"
        return cls(f"{provider} {kind}: {exc.__class__.__name__}", retryable=True)


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:200] or "no body"
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error)[:200]
    return str(body)[:200]


def parse_retry_after(value: str | None) -> float | None:
    """Retry-After is either a number of seconds or an HTTP date."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        from datetime import UTC, datetime

        return max(0.0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError):
        return None


@dataclass
class Completion:
    body: dict[str, Any]  # OpenAI chat.completion object
    usage: Usage


class Provider(Protocol):
    name: str

    async def complete(self, request: ChatRequest, model: str, default_max_tokens: int) -> Completion: ...

    def stream(
        self, request: ChatRequest, model: str, default_max_tokens: int, usage: Usage
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Yield OpenAI `chat.completion.chunk` dicts; fill `usage` as token counts arrive."""
        ...


async def iter_sse(response: httpx.Response) -> AsyncIterator[tuple[str | None, str]]:
    """Parse a server-sent-events body into (event, data) pairs."""
    event: str | None = None
    data: list[str] = []
    async for line in response.aiter_lines():
        if line == "":
            if data:
                yield event, "\n".join(data)
            event, data = None, []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    if data:
        yield event, "\n".join(data)
