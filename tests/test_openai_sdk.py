"""The official OpenAI Python SDK, pointed at the gateway, works unchanged."""

import httpx
import openai
import pytest

from conftest import API_KEY, base_settings, sha
from tollgate.app import create_app


@pytest.fixture
async def sdk(redis, redis_url):
    settings = base_settings(redis_url, keys=[{"name": "sdk", "key_sha256": sha(API_KEY), "rpm": 3}])
    app = create_app(settings, redis=redis)
    async with app.router.lifespan_context(app):
        http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app))
        client = openai.AsyncOpenAI(base_url="http://gateway/v1", api_key=API_KEY, http_client=http, max_retries=0)
        yield client
        await http.aclose()


async def test_chat_completion(sdk):
    result = await sdk.chat.completions.create(model="demo", messages=[{"role": "user", "content": "ping"}])
    assert result.choices[0].message.content == "Echo from local: ping"
    assert result.usage is not None and result.usage.total_tokens > 0


async def test_streaming(sdk):
    stream = await sdk.chat.completions.create(
        model="demo",
        messages=[{"role": "user", "content": "stream me"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    text, usage = "", None
    async for chunk in stream:
        if chunk.choices:
            text += chunk.choices[0].delta.content or ""
        if chunk.usage:
            usage = chunk.usage
    assert text == "Echo from local: stream me"
    assert usage is not None and usage.completion_tokens == 5


async def test_models_list(sdk):
    models = await sdk.models.list()
    assert {m.id for m in models.data} == {"fast", "smart", "claude", "demo"}


async def test_errors_map_to_sdk_exceptions(sdk):
    with pytest.raises(openai.NotFoundError):
        await sdk.chat.completions.create(model="nope", messages=[{"role": "user", "content": "x"}])
    bad = sdk.with_options(api_key="wrong")
    with pytest.raises(openai.AuthenticationError):
        await bad.chat.completions.create(model="demo", messages=[{"role": "user", "content": "x"}])
    with pytest.raises(openai.RateLimitError):
        for _ in range(5):  # rpm is 3, and the not-found call above used one token
            await sdk.chat.completions.create(model="demo", messages=[{"role": "user", "content": "x"}])
