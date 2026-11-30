"""Rate limits and budgets against a real Redis, including concurrent callers."""

import asyncio

from tollgate.limits import Limiter


async def test_bucket_allows_rpm_requests_then_rejects_with_retry_after(redis):
    limiter = Limiter(redis)
    results = [await limiter.take("k", rpm=5) for _ in range(6)]
    assert [r.allowed for r in results] == [True] * 5 + [False]
    assert results[4].remaining == 0
    # One token refills every 60 / 5 = 12 seconds.
    assert 11 < results[5].retry_after_s <= 12


async def test_bucket_is_atomic_under_concurrency(redis):
    limiter = Limiter(redis)
    results = await asyncio.gather(*(limiter.take("burst", rpm=10) for _ in range(50)))
    assert sum(r.allowed for r in results) == 10


async def test_buckets_are_per_key(redis):
    limiter = Limiter(redis)
    assert (await limiter.take("a", rpm=1)).allowed
    assert not (await limiter.take("a", rpm=1)).allowed
    assert (await limiter.take("b", rpm=1)).allowed


async def test_concurrent_reservations_never_overshoot_the_budget(redis):
    limiter = Limiter(redis)
    # Budget for exactly 7 requests of 100 micro-dollars each; 30 arrive at once.
    results = await asyncio.gather(*(limiter.reserve("team", limit_micro=700, amount_micro=100) for _ in range(30)))
    assert sum(r is not None for r in results) == 7
    assert await limiter.spent_today("team") == 700


async def test_settle_replaces_the_hold_with_the_real_cost(redis):
    limiter = Limiter(redis)
    hold = await limiter.reserve("team", limit_micro=1000, amount_micro=600)
    assert hold is not None
    assert await limiter.reserve("team", limit_micro=1000, amount_micro=600) is None  # 600 + 600 > 1000
    await limiter.settle(hold, 50)  # the call was much cheaper than the worst case
    assert await limiter.spent_today("team") == 50
    assert await limiter.reserve("team", limit_micro=1000, amount_micro=600) is not None


async def test_refund_on_failure(redis):
    limiter = Limiter(redis)
    hold = await limiter.reserve("team", limit_micro=1000, amount_micro=400)
    await limiter.settle(hold, 0)
    assert await limiter.spent_today("team") == 0


async def test_record_without_budget(redis):
    limiter = Limiter(redis)
    await limiter.record("free", 123)
    await limiter.record("free", 0)
    assert await limiter.spent_today("free") == 123
    [counter] = await redis.keys("tollgate:budget:free:*")
    assert await redis.ttl(counter) > 0  # old days expire on their own
