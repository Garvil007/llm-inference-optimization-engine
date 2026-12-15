"""Day 18: bounded-queue admission control for ConcurrencyLimiter, in addition
to Day 10's original reject-immediately mode.
"""

from __future__ import annotations

import asyncio
import contextlib

import pytest

from inference_optimizer.api.concurrency import AdmissionRejected, ConcurrencyLimiter


class TestRejectMode:
    @pytest.mark.asyncio
    async def test_admits_up_to_limit_then_rejects(self) -> None:
        limiter = ConcurrencyLimiter(limit=1, mode="reject")
        async with limiter.admit():
            with pytest.raises(AdmissionRejected):
                async with limiter.admit():
                    pass

    @pytest.mark.asyncio
    async def test_releases_slot_on_exit(self) -> None:
        limiter = ConcurrencyLimiter(limit=1, mode="reject")
        async with limiter.admit():
            pass
        async with limiter.admit():
            assert limiter.in_flight == 1

    @pytest.mark.asyncio
    async def test_releases_slot_on_exception(self) -> None:
        limiter = ConcurrencyLimiter(limit=1, mode="reject")
        with pytest.raises(ValueError):
            async with limiter.admit():
                raise ValueError("boom")
        assert limiter.in_flight == 0


class TestQueueMode:
    @pytest.mark.asyncio
    async def test_queues_over_limit_request_until_a_slot_frees(self) -> None:
        limiter = ConcurrencyLimiter(
            limit=1, mode="queue", max_queue_size=1, max_queue_wait_seconds=1.0
        )
        order: list[str] = []

        async def holder() -> None:
            async with limiter.admit():
                order.append("holder_in")
                await asyncio.sleep(0.05)
            order.append("holder_out")

        async def waiter() -> None:
            await asyncio.sleep(0.01)  # ensure holder acquires first
            async with limiter.admit():
                order.append("waiter_in")

        await asyncio.gather(holder(), waiter())
        assert order == ["holder_in", "holder_out", "waiter_in"]

    @pytest.mark.asyncio
    async def test_rejects_immediately_when_queue_itself_is_full(self) -> None:
        limiter = ConcurrencyLimiter(
            limit=1, mode="queue", max_queue_size=0, max_queue_wait_seconds=1.0
        )
        async with limiter.admit():
            with pytest.raises(AdmissionRejected, match="queue full"):
                async with limiter.admit():
                    pass

    @pytest.mark.asyncio
    async def test_rejects_after_queue_wait_timeout_exceeded(self) -> None:
        limiter = ConcurrencyLimiter(
            limit=1, mode="queue", max_queue_size=1, max_queue_wait_seconds=0.02
        )

        async def holder() -> None:
            async with limiter.admit():
                await asyncio.sleep(0.5)  # much longer than the queue wait timeout

        holder_task = asyncio.create_task(holder())
        await asyncio.sleep(0.01)
        with pytest.raises(AdmissionRejected, match="Queue wait"):
            async with limiter.admit():
                pass
        holder_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await holder_task

    @pytest.mark.asyncio
    async def test_queue_depth_tracked_while_waiting(self) -> None:
        limiter = ConcurrencyLimiter(
            limit=1, mode="queue", max_queue_size=2, max_queue_wait_seconds=1.0
        )

        async def holder() -> None:
            async with limiter.admit():
                await asyncio.sleep(0.05)

        holder_task = asyncio.create_task(holder())
        await asyncio.sleep(0.01)
        admission = limiter.admit()
        waiter_task = asyncio.create_task(admission.__aenter__())
        await asyncio.sleep(0.01)
        assert limiter.queued == 1
        await holder_task
        await waiter_task
        await admission.__aexit__(None, None, None)
