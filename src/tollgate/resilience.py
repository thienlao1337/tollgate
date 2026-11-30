"""Circuit breakers and retry timing."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from enum import StrEnum


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Stops sending traffic to a provider after repeated failures.

    closed -> open after `failure_threshold` consecutive failures.
    open -> half_open once `cooldown_s` has passed; exactly one probe request is let through.
    half_open -> closed if the probe succeeds, back to open if it fails.

    State is per gateway process on purpose: each replica learns about an outage from its own
    traffic within a few requests, and there's no shared state that could itself go down.
    """

    def __init__(self, failure_threshold: int, cooldown_s: float, clock: Callable[[], float] = time.monotonic):
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._failures = 0
        self._opened_at = 0.0
        self._state = BreakerState.CLOSED
        self._probe_in_flight = False

    @property
    def state(self) -> BreakerState:
        if self._state is BreakerState.OPEN and self._clock() - self._opened_at >= self.cooldown_s:
            return BreakerState.HALF_OPEN
        return self._state

    def allow(self) -> bool:
        state = self.state
        if state is BreakerState.CLOSED:
            return True
        if state is BreakerState.HALF_OPEN and not self._probe_in_flight:
            self._state = BreakerState.HALF_OPEN
            self._probe_in_flight = True
            return True
        return False

    def abandon(self) -> None:
        """The call ended without an answer either way (e.g. the client disconnected)."""
        self._probe_in_flight = False

    def record_success(self) -> None:
        self._failures = 0
        self._state = BreakerState.CLOSED
        self._probe_in_flight = False

    def record_failure(self) -> None:
        self._probe_in_flight = False
        if self._state is BreakerState.HALF_OPEN:
            self._open()
            return
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._open()

    def _open(self) -> None:
        self._state = BreakerState.OPEN
        self._opened_at = self._clock()
        self._failures = 0


def backoff_delay(
    attempt: int,
    base_s: float,
    max_s: float,
    retry_after_s: float | None = None,
    rng: Callable[[], float] = random.random,
) -> float:
    """Delay before retry number `attempt` (1-based): exponential with full jitter.

    A provider's Retry-After wins when it asks for a longer wait, capped at `max_s` so one slow
    provider can't stall a request that has other targets to fall back to.
    """
    exponential = min(max_s, base_s * 2 ** (attempt - 1))
    delay = rng() * exponential
    if retry_after_s is not None:
        delay = max(delay, retry_after_s)
    return min(delay, max_s)
