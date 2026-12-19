"""End to end through the HTTP API, with scripted upstream providers."""

import json

import pytest

from conftest import (
    OTHER_KEY,
    anthropic_ok,
    chat,
    openai_ok,
    parse_sse,
    sse,
    status,
)

# ---------------------------------------------------------------- auth, validation, routing


async def test_missing_and_wrong_keys_get_openai_style_401(gateway):
    async with gateway() as (client, _):
        r = await client.post("/v1/chat/completions", json=chat(), headers={"authorization": ""})
        assert r.status_code == 401
        assert r.json()["error"]["type"] == "authentication_error"
        r = await client.post("/v1/chat/completions", json=chat(), headers={"authorization": "Bearer nope"})
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "invalid_api_key"


async def test_unknown_model_lists_what_the_key_can_use(gateway):
    async with gateway() as (client, _):
        r = await client.post("/v1/chat/completions", json=chat("gpt-9000"))
        assert r.status_code == 404
        assert "fast, smart, claude, demo" in r.json()["error"]["message"]


async def test_keys_are_limited_to_their_routes(gateway):
    async with gateway() as (client, _):
        intern = {"authorization": f"Bearer {OTHER_KEY}"}
        r = await client.post("/v1/chat/completions", json=chat("fast"), headers=intern)
        assert r.status_code == 403
        models = (await client.get("/v1/models", headers=intern)).json()
        assert [m["id"] for m in models["data"]] == ["demo"]


async def test_invalid_body_is_a_400(gateway):
    async with gateway() as (client, _):
        r = await client.post("/v1/chat/completions", json={"model": "fast", "messages": []})
        assert r.status_code == 400
        assert r.json()["error"]["type"] == "invalid_request_error"
        r = await client.post("/v1/chat/completions", content=b"not json", headers={"content-type": "application/json"})
        assert r.status_code == 400


async def test_unencodable_text_is_a_client_error_not_a_provider_failure(gateway, upstream):
    """Lone surrogates are valid JSON but not UTF-8; they must not trip the shared breaker."""
    upstream.always("openai.test", openai_ok())
    bad = json.dumps(chat(content="\ud83d")).encode()
    async with gateway() as (client, _):
        for _ in range(5):
            r = await client.post("/v1/chat/completions", content=bad, headers={"content-type": "application/json"})
            assert r.status_code == 400
        r = await client.post("/v1/chat/completions", json=chat())
        assert r.status_code == 200
        assert len(upstream.calls_to("openai.test")) == 1


# ---------------------------------------------------------------- happy paths


async def test_openai_route_forwards_the_real_model_and_reports_cost(gateway, upstream):
    upstream.script("openai.test", openai_ok("Hello!", prompt=1000, completion=500))
    async with gateway() as (client, _):
        r = await client.post("/v1/chat/completions", json=chat("fast", seed=7))
    assert r.status_code == 200
    sent = upstream.calls_to("openai.test")[0]
    assert sent["model"] == "gpt-test"  # the route name was replaced
    assert sent["seed"] == 7  # unknown fields pass through to OpenAI-compatible upstreams
    assert r.json()["choices"][0]["message"]["content"] == "Hello!"
    assert r.headers["x-tollgate-provider"] == "openai"
    assert r.headers["x-tollgate-model"] == "gpt-test"
    # 1000 * $1/M + 500 * $2/M = $0.002
    assert r.headers["x-tollgate-cost-usd"] == "0.002000"


async def test_anthropic_route_is_translated_both_ways(gateway, upstream):
    upstream.script("anthropic.test", anthropic_ok("Hi from Claude", inp=12, out=4))
    async with gateway() as (client, _):
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "claude",
                "messages": [{"role": "system", "content": "Be nice"}, {"role": "user", "content": "Hi"}],
            },
        )
    sent = upstream.calls_to("anthropic.test")[0]
    assert sent["system"] == "Be nice" and sent["max_tokens"] == 256 and sent["model"] == "claude-test"
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "Hi from Claude"
    assert body["usage"] == {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}


# ---------------------------------------------------------------- failures, retries, fallbacks


async def test_retries_then_falls_back_to_the_next_target(gateway, upstream, redis):
    upstream.script("openai.test", status(503), status(503))
    upstream.script("backup.test", openai_ok("from backup"))
    async with gateway() as (client, app):
        r = await client.post("/v1/chat/completions", json=chat("smart"))
        metrics = (await client.get("/metrics")).text
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "from backup"
    assert r.headers["x-tollgate-provider"] == "backup"
    assert r.headers["x-tollgate-attempts"] == "3"  # 2 tries on openai, then backup
    assert 'tollgate_fallbacks_total{route="smart"} 1.0' in metrics


async def test_a_successful_retry_is_not_counted_as_a_fallback(gateway, upstream):
    upstream.script("openai.test", status(503), openai_ok("second try"))
    async with gateway() as (client, _):
        r = await client.post("/v1/chat/completions", json=chat("smart"))
        metrics = (await client.get("/metrics")).text
    assert r.headers["x-tollgate-provider"] == "openai"
    assert r.headers["x-tollgate-attempts"] == "2"
    assert "tollgate_fallbacks_total{" not in metrics


async def test_non_retryable_errors_skip_straight_to_the_fallback(gateway, upstream):
    upstream.script("openai.test", status(401, "bad upstream key"))
    upstream.script("backup.test", openai_ok())
    async with gateway() as (client, _):
        r = await client.post("/v1/chat/completions", json=chat("smart"))
    assert r.status_code == 200
    assert len(upstream.calls_to("openai.test")) == 1  # an auth error isn't retried


async def test_bad_requests_are_not_retried_or_sent_elsewhere(gateway, upstream):
    upstream.script("openai.test", status(400, "messages: too long"))
    async with gateway() as (client, _):
        r = await client.post("/v1/chat/completions", json=chat("smart"))
    assert r.status_code == 400
    assert "too long" in r.json()["error"]["message"]
    assert upstream.calls_to("backup.test") == []


async def test_all_targets_down_is_a_503_with_details(gateway, upstream):
    upstream.always("openai.test", status(500))
    upstream.always("backup.test", status(502))
    async with gateway() as (client, _):
        r = await client.post("/v1/chat/completions", json=chat("smart"))
    assert r.status_code == 503
    message = r.json()["error"]["message"]
    assert "openai/gpt-test" in message and "backup/backup-model" in message


async def test_open_breaker_stops_calling_a_failing_provider(gateway, upstream):
    upstream.always("openai.test", status(503))
    upstream.always("backup.test", openai_ok("backup"))
    async with gateway() as (client, _):
        # threshold is 3 consecutive failures: request 1 fails twice on openai, request 2 once more
        for _ in range(2):
            assert (await client.post("/v1/chat/completions", json=chat("smart"))).status_code == 200
        calls_before = len(upstream.calls_to("openai.test"))
        r = await client.post("/v1/chat/completions", json=chat("smart"))
        metrics = (await client.get("/metrics")).text
    assert calls_before == 3
    assert len(upstream.calls_to("openai.test")) == 3  # the third request didn't touch openai at all
    assert r.headers["x-tollgate-provider"] == "backup"
    assert 'tollgate_breaker_open{provider="openai"} 1.0' in metrics


async def test_malformed_upstream_response_falls_back(gateway, upstream):
    import httpx

    upstream.script("openai.test", lambda _b: httpx.Response(200, content=b"<html>proxy error</html>"))
    upstream.script("backup.test", openai_ok("backup"))
    async with gateway() as (client, _):
        r = await client.post("/v1/chat/completions", json=chat("smart"))
    assert r.status_code == 200
    assert r.headers["x-tollgate-provider"] == "backup"


# ---------------------------------------------------------------- limits and budgets


async def test_rate_limit_returns_429_with_retry_after(gateway, upstream):
    from conftest import API_KEY, sha

    upstream.always("openai.test", openai_ok())
    keys = [{"name": "team", "key_sha256": sha(API_KEY), "rpm": 2}]
    async with gateway(keys=keys) as (client, _):
        codes = [(await client.post("/v1/chat/completions", json=chat())).status_code for _ in range(3)]
        r = await client.post("/v1/chat/completions", json=chat())
    assert codes == [200, 200, 429]
    assert r.json()["error"]["code"] == "rate_limited"
    assert int(r.headers["retry-after"]) >= 1


async def test_budget_reserves_worst_case_then_charges_actual_cost(gateway, upstream, redis):
    from conftest import API_KEY, sha

    # Budget: $0.01. Worst case for a request with max_tokens=1000 on gpt-test is about
    # 1000 output tokens * $2/M = $0.002, so the reservation fits.
    upstream.always("openai.test", openai_ok(prompt=100, completion=50))  # real cost: $0.0002
    keys = [{"name": "team", "key_sha256": sha(API_KEY), "rpm": 1000, "daily_budget_usd": 0.01}]
    async with gateway(keys=keys) as (client, _):
        r = await client.post("/v1/chat/completions", json=chat(max_tokens=1000))
        assert r.status_code == 200
        usage = (await client.get("/v1/usage")).json()
        assert usage["spent_usd"] == pytest.approx(0.0002)
        assert usage["remaining_usd"] == pytest.approx(0.0098)

        # A request whose worst case doesn't fit is refused before any provider is called.
        calls = len(upstream.calls)
        r = await client.post("/v1/chat/completions", json=chat(max_tokens=10_000_000))
        assert r.status_code == 429
        assert r.json()["error"]["code"] == "budget_exceeded"
        assert len(upstream.calls) == calls


async def test_failed_request_refunds_its_reservation(gateway, upstream):
    from conftest import API_KEY, sha

    upstream.always("openai.test", status(500))
    keys = [{"name": "team", "key_sha256": sha(API_KEY), "rpm": 1000, "daily_budget_usd": 1}]
    async with gateway(keys=keys) as (client, _):
        assert (await client.post("/v1/chat/completions", json=chat())).status_code == 503
        assert (await client.get("/v1/usage")).json()["spent_usd"] == 0


# ---------------------------------------------------------------- cache


async def test_deterministic_requests_are_served_from_cache(gateway, upstream):
    upstream.always("openai.test", openai_ok("cached answer"))
    async with gateway() as (client, _):
        first = await client.post("/v1/chat/completions", json=chat(temperature=0))
        second = await client.post("/v1/chat/completions", json=chat(temperature=0, user="someone-else"))
        other_key = await client.post(
            "/v1/chat/completions", json=chat("demo", temperature=0), headers={"authorization": f"Bearer {OTHER_KEY}"}
        )
    assert first.headers["x-tollgate-cache"] == "miss"
    assert second.headers["x-tollgate-cache"] == "hit"
    assert second.json() == first.json()
    assert len(upstream.calls_to("openai.test")) == 1
    assert other_key.headers.get("x-tollgate-cache") == "miss"


async def test_sampling_requests_are_never_cached(gateway, upstream):
    upstream.always("openai.test", openai_ok())
    async with gateway() as (client, _):
        for _ in range(2):
            r = await client.post("/v1/chat/completions", json=chat(temperature=0.7))
            assert "x-tollgate-cache" not in r.headers
        await client.post("/v1/chat/completions", json=chat())  # no temperature = provider default, not 0
    assert len(upstream.calls_to("openai.test")) == 3


async def test_cache_is_isolated_per_key_unless_shared(gateway, upstream):
    from conftest import API_KEY, sha

    upstream.always("openai.test", openai_ok())
    keys = [
        {"name": "a", "key_sha256": sha(API_KEY), "rpm": 100},
        {"name": "b", "key_sha256": sha(OTHER_KEY), "rpm": 100},
    ]
    b = {"authorization": f"Bearer {OTHER_KEY}"}
    async with gateway(keys=keys) as (client, _):
        await client.post("/v1/chat/completions", json=chat(temperature=0))
        r = await client.post("/v1/chat/completions", json=chat(temperature=0), headers=b)
        assert r.headers["x-tollgate-cache"] == "miss"
    async with gateway(keys=keys, cache={"shared_between_keys": True}) as (client, _):
        await client.post("/v1/chat/completions", json=chat(temperature=0, content="shared"))
        r = await client.post("/v1/chat/completions", json=chat(temperature=0, content="shared"), headers=b)
        assert r.headers["x-tollgate-cache"] == "hit"


# ---------------------------------------------------------------- streaming


def oa_chunk(content=None, finish=None, role=None):
    delta = {}
    if role:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    return {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-test",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


USAGE_CHUNK = {
    "id": "c1",
    "object": "chat.completion.chunk",
    "created": 1,
    "model": "gpt-test",
    "choices": [],
    "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
}


async def test_openai_stream_is_relayed_and_charged(gateway, upstream):
    from conftest import API_KEY, sha

    upstream.script(
        "openai.test",
        sse(
            oa_chunk("", role="assistant"),
            oa_chunk("Hel"),
            oa_chunk("lo"),
            oa_chunk(finish="stop"),
            USAGE_CHUNK,
            "[DONE]",
        ),
    )
    keys = [{"name": "team", "key_sha256": sha(API_KEY), "rpm": 100, "daily_budget_usd": 1}]
    async with gateway(keys=keys) as (client, _):
        r = await client.post("/v1/chat/completions", json=chat(stream=True))
        spent = (await client.get("/v1/usage")).json()["spent_usd"]
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert events[-1] == "[DONE]"
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in events[:-1]) == "Hello"
    assert not any("usage" in e for e in events[:-1])  # the client didn't ask for usage
    assert upstream.calls_to("openai.test")[0]["stream_options"] == {"include_usage": True}
    assert spent == pytest.approx((7 * 1 + 3 * 2) / 1e6)


async def test_stream_usage_chunk_when_requested(gateway, upstream):
    upstream.script(
        "openai.test", sse(oa_chunk("Hi", role="assistant"), oa_chunk(finish="stop"), USAGE_CHUNK, "[DONE]")
    )
    async with gateway() as (client, _):
        r = await client.post("/v1/chat/completions", json=chat(stream=True, stream_options={"include_usage": True}))
    events = parse_sse(r.text)
    assert events[-2]["usage"] == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
    assert events[-2]["choices"] == []


async def test_anthropic_stream_is_translated(gateway, upstream):
    upstream.script(
        "anthropic.test",
        sse(
            {"type": "message_start", "message": {"usage": {"input_tokens": 9, "output_tokens": 1}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Привіт"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
            {"type": "message_stop"},
            named=True,
        ),
    )
    async with gateway() as (client, _):
        r = await client.post("/v1/chat/completions", json=chat("claude", stream=True))
    events = parse_sse(r.text)
    assert events[-1] == "[DONE]"
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in events[:-1]) == "Привіт"
    assert events[-2]["choices"][0]["finish_reason"] == "stop"
    assert all(e["model"] == "claude-test" for e in events[:-1])


async def test_stream_falls_back_before_the_first_byte(gateway, upstream):
    upstream.script("openai.test", status(503), status(503))
    upstream.script("backup.test", sse(oa_chunk("ok", role="assistant"), oa_chunk(finish="stop"), "[DONE]"))
    async with gateway() as (client, _):
        r = await client.post("/v1/chat/completions", json=chat("smart", stream=True))
    assert r.status_code == 200
    assert r.headers["x-tollgate-provider"] == "backup"
    assert parse_sse(r.text)[0]["choices"][0]["delta"]["content"] == "ok"


async def test_error_after_first_chunk_is_reported_inside_the_stream(gateway, upstream):
    upstream.script(
        "anthropic.test",
        sse(
            {"type": "message_start", "message": {"usage": {"input_tokens": 9, "output_tokens": 1}}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Partial"}},
            {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
            named=True,
        ),
    )
    async with gateway() as (client, _):
        r = await client.post("/v1/chat/completions", json=chat("claude", stream=True))
    events = parse_sse(r.text)
    assert r.status_code == 200  # headers were already sent when the error happened
    assert events[-2]["error"]["code"] == "upstream_stream_error"
    assert "Overloaded" in events[-2]["error"]["message"]
    assert events[-1] == "[DONE]"


# ---------------------------------------------------------------- ops endpoints


async def test_metrics_and_health(gateway, upstream):
    upstream.always("openai.test", openai_ok(prompt=10, completion=5))
    async with gateway() as (client, _):
        await client.post("/v1/chat/completions", json=chat())
        await client.post("/v1/chat/completions", json=chat("no-such-model"))
        metrics = (await client.get("/metrics")).text
        health = await client.get("/healthz")
    assert 'tollgate_requests_total{key="team",route="fast",status="200"} 1.0' in metrics
    assert 'tollgate_requests_total{key="team",route="unknown",status="404"} 1.0' in metrics
    assert 'tollgate_tokens_total{key="team",kind="completion",model="gpt-test"} 5.0' in metrics
    assert 'tollgate_upstream_calls_total{outcome="ok",provider="openai"} 1.0' in metrics
    assert health.json() == {"status": "ok"}


async def test_request_id_is_echoed(gateway, upstream):
    upstream.always("openai.test", openai_ok())
    async with gateway() as (client, _):
        r = await client.post("/v1/chat/completions", json=chat(), headers={"x-request-id": "abc-123"})
        bad = await client.post("/v1/chat/completions", json=chat("nope"), headers={"x-request-id": "def-456"})
    assert r.headers["x-request-id"] == "abc-123"
    assert bad.headers["x-request-id"] == "def-456"
    assert json.loads(bad.text)["error"]["code"] == "model_not_found"
