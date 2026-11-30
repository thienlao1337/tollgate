"""Cheap token estimates, used only to reserve budget before a request runs.

The provider's real usage numbers replace the estimate afterwards, so precision matters less
than speed and never under-reserving the output side.
"""

from __future__ import annotations

import json
import math

from tollgate.schemas import ChatRequest

CHARS_PER_TOKEN = 4  # a common rule of thumb for English and code
PER_MESSAGE_OVERHEAD = 4


def estimate_prompt_tokens(request: ChatRequest) -> int:
    chars = 0
    for message in request.messages:
        content = message.content
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            chars += sum(len(part.get("text", "")) for part in content)
        if message.tool_calls:
            chars += len(json.dumps(message.tool_calls))
    if request.tools:
        chars += len(json.dumps(request.tools))
    return math.ceil(chars / CHARS_PER_TOKEN) + PER_MESSAGE_OVERHEAD * len(request.messages)
