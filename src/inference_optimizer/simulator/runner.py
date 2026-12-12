"""Day 15 requirements 8-9: replays one TrafficTrace against one already-
started backend, over a real HTTP client (ASGI in-process, same pattern as
Day 10/11/12/14). Reuses `loadtest.request.issue_request` for the actual
SSE-parsed per-request measurement -- this module only adds the
category/request_id/burst bookkeeping Day 10's RequestOutcome doesn't carry,
and the two scheduling disciplines (open-loop offsets vs. closed-loop
worker pool) needed to replay a precomputed ScheduledRequest sequence
instead of one fixed repeated prompt.
"""

from __future__ import annotations

import asyncio
import time
from typing import Literal

import httpx

from inference_optimizer.benchmark.aggregate import _stats
from inference_optimizer.benchmark.token_counter import TokenCounter
from inference_optimizer.loadtest.models import RunSummary
from inference_optimizer.loadtest.request import issue_request
from inference_optimizer.simulator.models import (
    ScheduledRequest,
    SimulatorRequestOutcome,
    TrafficTrace,
)

Phase = Literal["warmup", "steady", "cooldown"]


def _phase_at(elapsed: float, warmup_seconds: float, steady_seconds: float) -> Phase:
    if elapsed < warmup_seconds:
        return "warmup"
    if elapsed < warmup_seconds + steady_seconds:
        return "steady"
    return "cooldown"


def _to_simulator_outcome(
    scheduled: ScheduledRequest, phase: Phase, client_id: int, outcome: object
) -> SimulatorRequestOutcome:
    return SimulatorRequestOutcome(
        request_id=scheduled.request_id,
        category=scheduled.category,
        in_burst=scheduled.in_burst,
        client_id=client_id,
        phase=phase,
        success=outcome.success,  # type: ignore[attr-defined]
        status_code=outcome.status_code,  # type: ignore[attr-defined]
        error=outcome.error,  # type: ignore[attr-defined]
        ttft_ms=outcome.ttft_ms,  # type: ignore[attr-defined]
        latency_ms=outcome.latency_ms,  # type: ignore[attr-defined]
        tpot_ms=outcome.tpot_ms,  # type: ignore[attr-defined]
        output_tokens_per_second=outcome.output_tokens_per_second,  # type: ignore[attr-defined]
        queue_wait_ms=outcome.queue_wait_ms,  # type: ignore[attr-defined]
    )


def summarize_steady(outcomes: list[SimulatorRequestOutcome], steady_seconds: float) -> RunSummary:
    """Builds the RunSummary from steady-phase outcomes only (warmup/cooldown
    excluded, same convention as Day 10's loadtest). achieved_throughput_
    requests_per_second here is the *successful*-only rate (Day 15
    requirement 9's "successful RPS" side) -- offered RPS is computed
    separately in engine.py from measured_requests, since RunSummary itself
    does not distinguish offered from successful.
    """
    steady = [o for o in outcomes if o.phase == "steady"]
    successful = [o for o in steady if o.success]
    failed_count = len(steady) - len(successful)
    empty_output_count = sum(1 for o in successful if o.output_tokens_per_second == 0.0)

    def _values(field: str) -> list[float]:
        return [v for o in successful if (v := getattr(o, field)) is not None]

    return RunSummary(
        measured_requests=len(steady),
        successful_requests=len(successful),
        failed_requests=failed_count,
        failure_rate=(failed_count / len(steady)) if steady else 0.0,
        empty_output_responses=empty_output_count,
        achieved_throughput_requests_per_second=(
            len(successful) / steady_seconds if steady_seconds > 0 else 0.0
        ),
        ttft_ms=_stats(_values("ttft_ms")),
        latency_ms=_stats(_values("latency_ms")),
        tpot_ms=_stats(_values("tpot_ms")),
        throughput_tokens_per_second=_stats(_values("output_tokens_per_second")),
    )


async def replay_open_loop(
    client: httpx.AsyncClient,
    trace: TrafficTrace,
    request_timeout_seconds: float,
    token_counter: TokenCounter | None,
    max_inflight: int | None = None,
) -> list[SimulatorRequestOutcome]:
    """`max_inflight` (same hardware-safety-valve role as Day 10's
    open_loop.py) caps simultaneously in-flight requests -- important here
    because a burst's elevated arrival rate can otherwise schedule
    unboundedly many concurrent requests on this machine."""
    assert trace.mode == "open_loop"
    total_seconds = trace.warmup_seconds + trace.steady_seconds + trace.cooldown_seconds
    start_perf = time.perf_counter()
    semaphore = asyncio.Semaphore(max_inflight) if max_inflight else None
    outcomes: list[SimulatorRequestOutcome] = []
    outcomes_lock = asyncio.Lock()

    async def _issue(scheduled: ScheduledRequest, phase: Phase, scheduled_at_perf: float):
        return await issue_request(
            client=client,
            client_id=0,
            request_index=scheduled.request_index,
            phase=phase,  # type: ignore[arg-type]
            prompt=scheduled.prompt,
            generate_params={"max_tokens": scheduled.output_target_tokens},
            timeout_seconds=request_timeout_seconds,
            token_counter=token_counter,
            scheduled_at_perf=scheduled_at_perf,
        )

    async def _run_one(scheduled: ScheduledRequest) -> None:
        scheduled_at_perf = start_perf + scheduled.scheduled_offset_seconds
        delay = scheduled_at_perf - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        phase = _phase_at(
            scheduled.scheduled_offset_seconds, trace.warmup_seconds, trace.steady_seconds
        )
        if semaphore is not None:
            async with semaphore:
                raw_outcome = await _issue(scheduled, phase, scheduled_at_perf)
        else:
            raw_outcome = await _issue(scheduled, phase, scheduled_at_perf)
        async with outcomes_lock:
            outcomes.append(_to_simulator_outcome(scheduled, phase, 0, raw_outcome))

    tasks = [
        asyncio.create_task(_run_one(scheduled))
        for scheduled in trace.scheduled_requests
        if scheduled.scheduled_offset_seconds < total_seconds
    ]
    if tasks:
        await asyncio.gather(*tasks)
    return outcomes


async def replay_closed_loop(
    client: httpx.AsyncClient,
    trace: TrafficTrace,
    request_timeout_seconds: float,
    token_counter: TokenCounter | None,
) -> list[SimulatorRequestOutcome]:
    assert trace.mode == "closed_loop"
    concurrency = trace.concurrency or 1
    total_seconds = trace.warmup_seconds + trace.steady_seconds + trace.cooldown_seconds
    sequence = trace.scheduled_requests
    barrier = asyncio.Barrier(concurrency)
    outcomes: list[SimulatorRequestOutcome] = []
    outcomes_lock = asyncio.Lock()

    async def _client_loop(client_id: int) -> None:
        await barrier.wait()
        start_perf = time.perf_counter()
        local_index = client_id
        while True:
            elapsed = time.perf_counter() - start_perf
            if elapsed >= total_seconds:
                return
            phase = _phase_at(elapsed, trace.warmup_seconds, trace.steady_seconds)
            scheduled = sequence[local_index % len(sequence)]
            raw_outcome = await issue_request(
                client=client,
                client_id=client_id,
                request_index=local_index,
                phase=phase,  # type: ignore[arg-type]
                prompt=scheduled.prompt,
                generate_params={"max_tokens": scheduled.output_target_tokens},
                timeout_seconds=request_timeout_seconds,
                token_counter=token_counter,
            )
            async with outcomes_lock:
                outcomes.append(_to_simulator_outcome(scheduled, phase, client_id, raw_outcome))
            local_index += concurrency

    await asyncio.gather(*(_client_loop(i) for i in range(concurrency)))
    return outcomes
