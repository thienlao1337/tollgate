"""OpenAI <-> Anthropic translation, tested as pure functions."""

import json

from tollgate.providers.anthropic import StreamTranslator, from_anthropic, to_anthropic
from tollgate.schemas import ChatRequest, Usage


def req(**fields) -> ChatRequest:
    return ChatRequest.model_validate({"model": "claude", **fields})


def test_system_messages_move_to_the_system_field():
    body = to_anthropic(
        req(
            messages=[
                {"role": "system", "content": "Be brief."},
                {"role": "developer", "content": "Answer in German."},
                {"role": "user", "content": "Hi"},
            ]
        ),
        "claude-test",
        512,
    )
    assert body["system"] == "Be brief.\n\nAnswer in German."
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]
    assert body["max_tokens"] == 512  # required by Anthropic, so the route default fills it


def test_explicit_limits_and_sampling_are_mapped():
    body = to_anthropic(
        req(
            messages=[{"role": "user", "content": "x"}],
            max_completion_tokens=99,
            temperature=1.7,
            top_p=0.9,
            stop="END",
            user="u-42",
        ),
        "claude-test",
        512,
    )
    assert body["max_tokens"] == 99
    assert body["temperature"] == 1.0  # OpenAI allows up to 2, Anthropic up to 1
    assert body["top_p"] == 0.9
    assert body["stop_sequences"] == ["END"]
    assert body["metadata"] == {"user_id": "u-42"}


def test_tool_definitions_calls_and_results_round_trip():
    body = to_anthropic(
        req(
            messages=[
                {"role": "user", "content": "Weather in Kyiv and Berlin?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "weather", "arguments": '{"city": "Kyiv"}'},
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "weather", "arguments": '{"city": "Berlin"}'},
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "3°C"},
                {"role": "tool", "tool_call_id": "call_2", "content": "5°C"},
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "description": "Current weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                    },
                }
            ],
            tool_choice="required",
        ),
        "claude-test",
        512,
    )
    assert body["tools"] == [
        {
            "name": "weather",
            "description": "Current weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
    ]
    assert body["tool_choice"] == {"type": "any"}
    assistant = body["messages"][1]
    assert assistant["role"] == "assistant"
    assert [b["input"] for b in assistant["content"]] == [{"city": "Kyiv"}, {"city": "Berlin"}]
    # Two consecutive tool messages become one user turn with two tool_result blocks.
    results = body["messages"][2]
    assert results["role"] == "user"
    assert [(b["type"], b["tool_use_id"], b["content"]) for b in results["content"]] == [
        ("tool_result", "call_1", "3°C"),
        ("tool_result", "call_2", "5°C"),
    ]
    assert len(body["messages"]) == 3


def test_named_tool_choice_and_images():
    body = to_anthropic(
        req(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is this?"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                        {"type": "image_url", "image_url": {"url": "https://example.com/cat.jpg"}},
                    ],
                }
            ],
            tool_choice={"type": "function", "function": {"name": "lookup"}},
        ),
        "claude-test",
        512,
    )
    blocks = body["messages"][0]["content"]
    assert blocks[1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
    }
    assert blocks[2] == {"type": "image", "source": {"type": "url", "url": "https://example.com/cat.jpg"}}
    assert body["tool_choice"] == {"type": "tool", "name": "lookup"}


def test_response_with_text_and_tool_use():
    completion = from_anthropic(
        {
            "content": [
                {"type": "text", "text": "Let me check."},
                {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Kyiv"}},
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 30, "output_tokens": 12},
        },
        "claude",
    )
    choice = completion.body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] == "Let me check."
    call = choice["message"]["tool_calls"][0]
    assert call["id"] == "toolu_1" and call["function"]["name"] == "weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Kyiv"}
    assert completion.usage == Usage(prompt_tokens=30, completion_tokens=12)
    assert completion.body["usage"]["total_tokens"] == 42


def test_max_tokens_stop_maps_to_length():
    completion = from_anthropic({"content": [{"type": "text", "text": "cut"}], "stop_reason": "max_tokens"}, "claude")
    assert completion.body["choices"][0]["finish_reason"] == "length"


def test_stream_events_become_openai_chunks():
    usage = Usage()
    t = StreamTranslator("claude", usage)
    events = [
        {"type": "message_start", "message": {"usage": {"input_tokens": 25, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " world"}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "toolu_9", "name": "weather", "input": {}},
        },
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"city":'}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": ' "Kyiv"}'}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 17}},
        {"type": "message_stop"},
    ]
    chunks = [c for e in events for c in t.feed(e["type"], e)]
    deltas = [c["choices"][0]["delta"] for c in chunks]

    assert deltas[0] == {"role": "assistant", "content": ""}
    assert "".join(d.get("content", "") for d in deltas) == "Hello world"
    tool_deltas = [d["tool_calls"][0] for d in deltas if "tool_calls" in d]
    assert tool_deltas[0] == {
        "index": 0,
        "id": "toolu_9",
        "type": "function",
        "function": {"name": "weather", "arguments": ""},
    }
    assert "".join(d["function"]["arguments"] for d in tool_deltas) == '{"city": "Kyiv"}'
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert usage == Usage(prompt_tokens=25, completion_tokens=17)
    assert {c["id"] for c in chunks} == {t.id}  # one completion id across the stream
