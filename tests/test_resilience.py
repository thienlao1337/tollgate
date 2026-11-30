from tollgate.providers.base import parse_retry_after
from tollgate.resilience import BreakerState, CircuitBreaker, backoff_delay


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_breaker_opens_after_consecutive_failures_only():
    b = CircuitBreaker(failure_threshold=3, cooldown_s=10, clock=Clock())
    b.record_failure()
    b.record_failure()
    b.record_success()  # a success resets the streak
    b.record_failure()
    b.record_failure()
    assert b.state is BreakerState.CLOSED
    b.record_failure()
    assert b.state is BreakerState.OPEN
    assert not b.allow()


def test_half_open_lets_exactly_one_probe_through():
    clock = Clock()
    b = CircuitBreaker(failure_threshold=1, cooldown_s=10, clock=clock)
    b.record_failure()
    clock.now = 9.9
    assert not b.allow()
    clock.now = 10
    assert b.state is BreakerState.HALF_OPEN
    assert b.allow()  # the probe
    assert not b.allow()  # everyone else waits for its result


def test_failed_probe_reopens_and_restarts_the_cooldown():
    clock = Clock()
    b = CircuitBreaker(failure_threshold=1, cooldown_s=10, clock=clock)
    b.record_failure()
    clock.now = 10
    assert b.allow()
    b.record_failure()
    assert b.state is BreakerState.OPEN
    clock.now = 19
    assert not b.allow()
    clock.now = 20
    assert b.allow()
    b.record_success()
    assert b.state is BreakerState.CLOSED
    assert b.allow() and b.allow()


def test_abandoned_probe_frees_the_slot():
    clock = Clock()
    b = CircuitBreaker(failure_threshold=1, cooldown_s=1, clock=clock)
    b.record_failure()
    clock.now = 1
    assert b.allow()
    b.abandon()  # e.g. the client disconnected mid-request
    assert b.allow()


def test_backoff_is_exponential_with_jitter_and_capped():
    assert backoff_delay(1, base_s=0.5, max_s=10, rng=lambda: 1.0) == 0.5
    assert backoff_delay(3, base_s=0.5, max_s=10, rng=lambda: 1.0) == 2.0
    assert backoff_delay(10, base_s=0.5, max_s=10, rng=lambda: 1.0) == 10
    assert backoff_delay(3, base_s=0.5, max_s=10, rng=lambda: 0.25) == 0.5


def test_retry_after_is_respected_up_to_the_cap():
    assert backoff_delay(1, base_s=0.1, max_s=10, retry_after_s=3, rng=lambda: 0.0) == 3
    assert backoff_delay(1, base_s=0.1, max_s=5, retry_after_s=120, rng=lambda: 0.0) == 5


def test_parse_retry_after():
    assert parse_retry_after("7") == 7
    assert parse_retry_after("1.5") == 1.5
    assert parse_retry_after(None) is None
    assert parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT") == 0  # a date in the past means "now"
    assert parse_retry_after("soon") is None


async def test_mock_provider_failure_rate_is_honoured():
    import random

    from tollgate.providers.base import ProviderError
    from tollgate.providers.mock import MockProvider
    from tollgate.schemas import ChatRequest

    provider = MockProvider("sim", fail_rate=0.3, rng=random.Random(1))
    request = ChatRequest.model_validate({"model": "demo", "messages": [{"role": "user", "content": "x"}]})
    failures = 0
    for _ in range(1000):
        try:
            await provider.complete(request, "echo", 64)
        except ProviderError as exc:
            assert exc.status == 503 and exc.retryable
            failures += 1
    assert 250 < failures < 350
