# tollgate

[![CI](https://github.com/thienlao1337/tollgate/actions/workflows/ci.yml/badge.svg)](https://github.com/thienlao1337/tollgate/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**An OpenAI-compatible LLM gateway.** Put one endpoint in front of OpenAI, Anthropic and any
OpenAI-compatible API, and get per-key rate limits and daily budgets, retries with fallback to another
provider, circuit breakers, response caching and Prometheus metrics. Existing code keeps using the
official OpenAI SDK: change the `base_url`, nothing else.

![Grafana dashboard during an outage drill: the primary provider goes fully down, traffic moves to the backup and the success rate stays flat](docs/dashboard.png)

<sub>The bundled Grafana dashboard during the outage drill described [below](#outage-drill): the primary provider failed every call for two minutes.</sub>

> **How this was built:** developed with Claude Code as a coding agent; the architecture, the review of every change and the tests are my responsibility.

## Why

Once a team has more than one service calling LLMs, the same problems show up in each of them:
an API key with no spending cap, no answer to "which team spent $400 yesterday", an outage at one
provider taking the feature down, and retry logic copied into every codebase. A gateway solves them
once, in one place, for every client.

## What it does

| | |
|---|---|
| **OpenAI-compatible API** | `POST /v1/chat/completions` (with streaming and tool calls), `GET /v1/models`. Works with the OpenAI SDKs, LangChain, LlamaIndex, anything that speaks the OpenAI format |
| **Multiple providers** | OpenAI and OpenAI-compatible APIs (Groq, Together, vLLM, Ollama...) as-is; Anthropic translated both ways, including streamed events and tool calls |
| **Routes with fallback** | Clients ask for a route (`smart`, `fast`) instead of a vendor model. Each route lists targets in order; retryable failures are retried with backoff, then the next target is tried |
| **Circuit breakers** | After repeated failures a provider is skipped for a cooldown, then probed with a single request |
| **Per-key limits** | Requests per minute (token bucket) and a daily budget in USD, both enforced atomically in Redis across any number of gateway replicas |
| **Cost accounting** | Token usage priced per model; spend per key in `GET /v1/usage` and in metrics |
| **Caching** | Deterministic requests (`temperature: 0`) are answered from Redis, isolated per key by default |
| **Observability** | Prometheus metrics, a ready-made Grafana dashboard, `x-request-id` and routing headers on every response |

## Quick start

```bash
docker compose up --build              # gateway :8080, Grafana :3000, Prometheus :9090
python scripts/demo_traffic.py         # optional: realistic traffic for the dashboard
```

The demo config ([`deploy/config.demo.yaml`](deploy/config.demo.yaml)) uses two simulated providers,
so no API keys are needed. Set `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` to use the real `smart` route.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="tg-demo-team-key")
reply = client.chat.completions.create(model="demo", messages=[{"role": "user", "content": "Hello"}])
print(reply.choices[0].message.content)
```

```bash
curl -s localhost:8080/v1/usage -H 'authorization: Bearer tg-demo-team-key'
# {"key":"team","date":"2026-11-30","spent_usd":0.0412,"daily_budget_usd":50.0,"remaining_usd":49.9588,...}
```

Without Docker: `pip install -e .`, start Redis, copy [`config.example.yaml`](config.example.yaml) to
`config.yaml`, then `python -m tollgate`. Create API keys with `tollgate-keygen <name>`: only the
SHA-256 of a key is stored in the config.

| Variable | Default | Used for |
|---|---|---|
| `TOLLGATE_CONFIG` | `config.yaml` (`/etc/tollgate/config.yaml` in Docker) | path to the YAML config |
| `HOST` / `PORT` | `0.0.0.0` / `8080` | where the gateway listens |
| `LOG_LEVEL` | `info` | any case: `info`, `INFO`, `warning` |
| `REDIS_URL`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, ... | | read by the config file through `${VAR}` / `${VAR:-default}` |

Empty variables count as unset.

## How a request flows

```mermaid
flowchart LR
    C[Client<br/>OpenAI SDK] -->|Bearer key| A[Auth<br/>SHA-256 lookup]
    A --> R[Rate limit<br/>token bucket · Redis Lua]
    R --> K{Cache<br/>temperature 0?}
    K -->|hit| C
    K -->|miss| B[Reserve budget<br/>worst case · Redis Lua]
    B --> RT[Router]
    RT -->|try, retry with backoff| P1[Provider 1]
    RT -.->|breaker open or still failing| P2[Provider 2]
    P1 & P2 --> S[Settle real cost<br/>metrics · cache]
    S --> C
```

## Design decisions

These are the parts I'd expect to be asked about in a review.

**Budgets reserve the worst case before the call, then settle the real cost.** Checking "spent < budget"
and charging afterwards lets 30 concurrent requests all pass the check. Instead, a Lua script atomically
reserves the most the request could cost (prompt estimate + `max_tokens`, at the most expensive model in
the route) and refuses it if that doesn't fit. When the response arrives the reservation is replaced by
the real cost; a failed request is refunded. A test fires 30 concurrent reservations at a budget that
fits 7 and asserts exactly 7 succeed.

**Rate limiting uses Redis's clock, not the gateway's.** The token bucket runs in Lua and reads `TIME`
on the Redis server, so replicas with skewed clocks still agree on how many tokens are left.

**Streams can only fall back before the first byte.** Once a chunk has reached the client, switching
providers would splice two different answers together. The router therefore pulls the first chunk
inside the retry loop; errors after that end the stream with an error event in the OpenAI format.

**A bad request is not retried on another provider.** 400, 413 and 422 mean the request is wrong
(too long, invalid schema), and a second provider would reject it again on a second bill. Those go
straight back to the client. 401/403/404 from a provider mean *our* config is wrong for that provider,
so the next target is tried.

**Circuit breakers live in each process, not in Redis.** Every replica learns about an outage from its
own traffic within a few requests, and the breaker never depends on a shared component that could
itself be down. Half-open lets exactly one probe through; a client disconnecting mid-probe releases it
without counting as a failure.

**The cache is opt-in by behaviour and isolated by default.** Only non-streaming `temperature: 0`
requests are cached, because for anything else a repeated prompt is supposed to give a different
answer. Entries are scoped per API key unless `shared_between_keys` is set, so one team can't read
another team's cached answers.

**Metric labels come from config, never from input.** A request for `model: "<random string>"` is
counted as route `unknown`, so a client can't blow up Prometheus with new time series.

**Environment variables are substituted after YAML parsing.** The first version substituted into the
raw text, and the Docker demo caught it: `api_key: ${OPENAI_API_KEY:-}` with an empty variable became
a YAML `null`. Substituting into parsed string values fixes that, and a secret containing `:` or `#`
can no longer change the structure of the file. There's a test for both.

## Outage drill

The demo stack has a failure switch: `SIM_FAIL_RATE` sets how often the primary simulated provider
fails (15 % by default). The screenshot at the top is from this run, with about 8 requests per second
from two keys (one of them deliberately over its rate limit):

| Phase | Primary provider | Requests | Refused on purpose (429) | Answered | Failed | Served by backup |
|---|---|---:|---:|---:|---:|---:|
| Normal (3 min) | fails 15 % of calls | 1,522 | 227 | 1,294 | **0** | 17 |
| Outage (2 min) | fails every call | 967 | 114 | 853 | **0** | 679 |
| Recovery (2 min) | fails 15 % of calls | 997 | 150 | 847 | **0** | 16 |

"Failed" counts requests the gateway tried to answer and couldn't. During the outage the primary's
circuit breaker opened after five failures and was only probed again every 15 seconds: the dead
provider received 7 calls during those two minutes, while 680 requests skipped it. Latency rose to the
backup's (p95 0.5 s to 0.9 s) and returned when the primary came back.

Requests that were in flight at the exact moment the container was replaced to switch modes
(35 of them) never reached the gateway's metrics; a real deployment would restart replicas one at a time.

```bash
SIM_FAIL_RATE=1 docker compose up -d gateway     # start the outage
docker compose up -d gateway                     # end it
```

## Performance

`python scripts/bench.py` measures the gateway's own overhead: a zero-latency simulated provider, so
every millisecond is the gateway (auth, two Redis round trips for limits and budget, routing, metrics).

| | Result |
|---|---|
| Added latency, one request at a time | p50 2.3 ms · p95 3.3 ms · p99 4.7 ms |
| Throughput, one process, 32 concurrent clients | ~550 requests/s |

Measured on a 4-vCPU cloud VM, with the load generator on the same machine. The gateway is stateless
apart from Redis, so throughput scales with replicas behind a load balancer. For comparison, the
providers themselves take 300 ms to several seconds per request.

## API

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions. `model` is a route name from the config |
| `GET /v1/models` | Routes this key may use |
| `GET /v1/usage` | Today's spend, budget and remaining budget for this key |
| `GET /healthz` | 200 when Redis is reachable |
| `GET /metrics` | Prometheus metrics. Expose it on an internal network only |

Response headers: `x-request-id`, `x-tollgate-provider`, `x-tollgate-model`, `x-tollgate-attempts`,
`x-tollgate-cost-usd`, `x-tollgate-cache` (`hit`/`miss`), `x-ratelimit-remaining-requests`.

Errors use the OpenAI format, so SDKs raise their usual exceptions:

| Status | `error.code` | When |
|---|---|---|
| 400 | `invalid_request`, `upstream_rejected_request` | invalid body, or the provider rejected the request itself |
| 401 | `invalid_api_key` | missing or unknown key |
| 403 | `route_not_allowed` | the key may not use this route |
| 404 | `model_not_found` | unknown route; the message lists the ones available |
| 429 | `rate_limited`, `budget_exceeded` | with `Retry-After` (seconds until a token, or until 00:00 UTC) |
| 503 | `upstream_unavailable` | every target failed; the message says how each one failed |

## Tests

```bash
pip install -e ".[dev]"
pytest -q        # needs redis-server on PATH, or REDIS_URL
```

64 tests, run in CI with ruff, mypy and a container smoke test:

- **Real Redis, not a fake.** The limiter and budgets are Lua scripts; a fake would test the fake.
  Concurrency tests fire 50 requests at a 10-request bucket and 30 reservations at a 7-request budget.
- **The official OpenAI SDK against the gateway**: completions, streaming with usage, `models.list()`,
  and the SDK raising `NotFoundError`, `AuthenticationError` and `RateLimitError` from gateway errors.
- **End to end through HTTP** with scripted upstreams: fallback after retries, breaker opening, no
  fallback on 400, stream fallback before the first byte, error events mid-stream, budget refunds,
  cache isolation between keys.
- **Anthropic translation as pure functions**: system prompts, tool definitions, parallel tool calls
  and results, images, streamed text and tool-call deltas, finish reasons, usage.
- **Checked against mutations**: breaking the budget check, the cache rule, the no-fallback rule or
  Anthropic's turn merging each makes at least one test fail.

## Limitations

- Prompt tokens are estimated (4 characters per token) only to size the budget reservation; the
  charge always uses the provider's real usage numbers.
- Spend is kept as daily counters in Redis for two days. Long-term history belongs in Prometheus or
  a warehouse, not here.
- No Gemini adapter yet (Gemini's OpenAI-compatible endpoint works through the `openai` provider type).
- If a client disconnects mid-stream, the charge covers the tokens received up to that point.

## Project layout

```
src/tollgate/
  app.py            HTTP API and request handling
  router.py         targets, retries, fallbacks, breakers
  limits.py         token bucket and budget reservations (Redis Lua)
  cache.py          deterministic response cache
  resilience.py     circuit breaker and backoff
  providers/        openai.py · anthropic.py (translation) · mock.py (simulator)
  config.py         YAML config with ${ENV} substitution and validation
  metrics.py        Prometheus metrics
deploy/             demo config, Prometheus and Grafana provisioning
scripts/            demo traffic generator, benchmark
tests/              64 tests
```

## License

MIT
