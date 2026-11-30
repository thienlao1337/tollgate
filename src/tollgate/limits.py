"""Per-key request rate limits and daily budgets, enforced atomically in Redis.

Both checks are Lua scripts, so concurrent requests from many gateway replicas can't race
past a limit between "read the counter" and "update the counter".
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from redis.asyncio import Redis

# Token bucket. KEYS[1] = bucket hash; ARGV = capacity, refill per second, cost.
# Uses the Redis server clock, so replicas with skewed clocks still agree.
_TOKEN_BUCKET = """
local capacity = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local cost = tonumber(ARGV[3])
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
local state = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(state[1])
local ts = tonumber(state[2])
if tokens == nil then
  tokens = capacity
  ts = now
end
tokens = math.min(capacity, tokens + (now - ts) * rate)
local allowed = 0
local retry_after = 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  retry_after = (cost - tokens) / rate
end
redis.call('HSET', KEYS[1], 'tokens', tokens, 'ts', now)
redis.call('EXPIRE', KEYS[1], math.ceil(capacity / rate) + 1)
return {allowed, tostring(retry_after), tostring(math.floor(tokens))}
"""

# Budget reservation. KEYS[1] = today's spend counter; ARGV = limit, amount (micro-dollars), ttl.
# Reserves the amount only if the whole of it still fits under the limit.
_RESERVE = """
local spent = tonumber(redis.call('GET', KEYS[1]) or '0')
local limit = tonumber(ARGV[1])
local amount = tonumber(ARGV[2])
if spent + amount > limit then
  return {0, spent}
end
local total = redis.call('INCRBY', KEYS[1], amount)
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[3]))
return {1, total}
"""

_BUDGET_TTL_S = 2 * 24 * 3600


@dataclass
class RateDecision:
    allowed: bool
    retry_after_s: float
    remaining: int


@dataclass
class Reservation:
    """Budget held for one in-flight request; settle() replaces it with the real cost."""

    counter_key: str
    amount: int


def _today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def budget_key(key_name: str, day: str | None = None) -> str:
    return f"tollgate:budget:{key_name}:{day or _today()}"


class Limiter:
    def __init__(self, redis: Redis):
        self._redis = redis
        self._bucket = redis.register_script(_TOKEN_BUCKET)
        self._reserve = redis.register_script(_RESERVE)

    async def take(self, key_name: str, rpm: int) -> RateDecision:
        allowed, retry_after, remaining = await self._bucket(
            keys=[f"tollgate:rl:{key_name}"], args=[rpm, rpm / 60.0, 1]
        )
        return RateDecision(bool(allowed), float(retry_after), int(remaining))

    async def reserve(self, key_name: str, limit_micro: int, amount_micro: int) -> Reservation | None:
        """Hold `amount_micro` of today's budget, or return None if it doesn't fit."""
        counter = budget_key(key_name)
        ok, _ = await self._reserve(keys=[counter], args=[limit_micro, amount_micro, _BUDGET_TTL_S])
        return Reservation(counter, amount_micro) if ok else None

    async def settle(self, reservation: Reservation, actual_micro: int) -> None:
        """Replace the reserved amount with what the call really cost (may be negative: a refund)."""
        delta = actual_micro - reservation.amount
        if delta:
            await self._redis.incrby(reservation.counter_key, delta)
        reservation.amount = actual_micro

    async def record(self, key_name: str, actual_micro: int) -> None:
        """Add spend for a key without a budget, so /v1/usage still reports it."""
        if actual_micro:
            counter = budget_key(key_name)
            await self._redis.incrby(counter, actual_micro)
            await self._redis.expire(counter, _BUDGET_TTL_S)

    async def spent_today(self, key_name: str) -> int:
        value = await self._redis.get(budget_key(key_name))
        return int(value or 0)
