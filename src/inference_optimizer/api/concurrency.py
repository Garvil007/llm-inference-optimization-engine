"""Bounded admission control for /generate and /generate/stream.

Two modes (Day 18 adds "queue" alongside Day 10's original "reject"):

- "reject" (default, same behavior as Day 10): over the concurrency limit,
  fail immediately with AdmissionRejected. No queueing -- unbounded queueing
  would let latency grow without limit under sustained overload, so the
  original design traded that for a hard, fast-failing cap.
- "queue": up to `max_queue_size` requests may wait for a free slot, each
  bounded by `max_queue_wait_seconds`. A request that arrives when both the
  concurrency limit AND the queue are full is still rejected immediately
  (never unbounded). This gives callers the option to absorb short bursts
  instead of rejecting every request past the concurrency limit, while still
  bounding worst-case latency and memory (queue depth is capped).

Uses asyncio.Condition (not asyncio.Semaphore) because Semaphore's acquire()
has no way to also enforce a separate queue-depth cap distinct from the
in-flight cap, and no non-blocking try-acquire -- both needed here.
"""

from __future__ import annotations

import asyncio
import time
from types import TracebackType
from typing import Literal

AdmissionMode = Literal["reject", "queue"]


class AdmissionRejected(Exception):
    """Raised when a request cannot be admitted: concurrency limit saturated
    (reject mode), queue full, or queue wait timeout exceeded (queue mode)."""


class ConcurrencyLimiter:
    def __init__(
        self,
        limit: int,
        mode: AdmissionMode = "reject",
        max_queue_size: int = 0,
        max_queue_wait_seconds: float | None = None,
    ) -> None:
        if limit < 1:
            raise ValueError(f"concurrency limit must be >= 1, got {limit}")
        if mode == "queue" and max_queue_size < 0:
            raise ValueError(f"max_queue_size must be >= 0, got {max_queue_size}")
        self._limit = limit
        self._mode: AdmissionMode = mode
        self._max_queue_size = max_queue_size
        self._max_queue_wait_seconds = max_queue_wait_seconds
        self._in_flight = 0
        self._queued = 0
        self._lock = asyncio.Lock()
        self._condition = asyncio.Condition(self._lock)

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def mode(self) -> AdmissionMode:
        return self._mode

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def queued(self) -> int:
        return self._queued

    async def _try_acquire_reject_mode(self) -> bool:
        async with self._lock:
            if self._in_flight >= self._limit:
                return False
            self._in_flight += 1
            return True

    async def _acquire_queue_mode(self) -> None:
        deadline = (
            None
            if self._max_queue_wait_seconds is None
            else time.monotonic() + self._max_queue_wait_seconds
        )
        async with self._condition:
            if self._in_flight < self._limit:
                self._in_flight += 1
                return
            if self._queued >= self._max_queue_size:
                raise AdmissionRejected(
                    f"Request queue full (max_queue_size={self._max_queue_size})."
                )
            self._queued += 1
            try:
                while self._in_flight >= self._limit:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise AdmissionRejected(
                            f"Queue wait exceeded max_queue_wait_seconds="
                            f"{self._max_queue_wait_seconds}."
                        )
                    try:
                        await asyncio.wait_for(self._condition.wait(), timeout=remaining)
                    except TimeoutError:
                        raise AdmissionRejected(
                            f"Queue wait exceeded max_queue_wait_seconds="
                            f"{self._max_queue_wait_seconds}."
                        ) from None
                self._in_flight += 1
            finally:
                self._queued -= 1

    async def _release(self) -> None:
        async with self._condition:
            self._in_flight -= 1
            self._condition.notify()

    def admit(self) -> _Admission:
        """Usage: `async with limiter.admit():` -- raises AdmissionRejected if
        the request cannot be admitted (immediately in "reject" mode; after
        queueing up to the configured bounds in "queue" mode)."""
        return _Admission(self)


class _Admission:
    def __init__(self, limiter: ConcurrencyLimiter) -> None:
        self._limiter = limiter
        self._acquired = False

    async def __aenter__(self) -> None:
        if self._limiter.mode == "queue":
            await self._limiter._acquire_queue_mode()  # noqa: SLF001 - cooperating class
            self._acquired = True
        else:
            self._acquired = await self._limiter._try_acquire_reject_mode()  # noqa: SLF001
            if not self._acquired:
                raise AdmissionRejected(
                    f"Concurrency limit ({self._limiter.limit}) reached; try again shortly."
                )

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._acquired:
            await self._limiter._release()  # noqa: SLF001 - cooperating class
