"""Open-loop load testing: requests are scheduled at a fixed arrival rate
(exponentially-distributed inter-arrival times -- a Poisson arrival
process, the standard open-loop model), independent of whether earlier
requests have completed yet. Contrast with closed_loop.py, where the next
request only fires after the previous one on that client finishes; here, a
slow backend causes requests to pile up (measurable via queue_wait_ms) rather
than throttling the arrival rate itself -- that pile-up is the point of an
open-loop test (see docs/load_testing.md's open-vs-closed explanation).

Controlled start (requirement 5): a single shared `start_perf` reference time
is fixed once, before any request is scheduled, and every request's
scheduled offset is computed from that one reference -- the open-loop
analogue of closed_loop.py's barrier (there every client needs to begin
together; here every arrival needs to be measured against the same origin).

`max_inflight` (optional) is the hardware-safety valve for open-loop: with no
cap, an arrival rate that outpaces the backend queues unboundedly many
concurrent requests, which can exhaust this machine's resources rather than
just the backend's. When set, an arrival that would exceed the cap waits for
a slot and `queue_wait_ms` records exactly how long.
"""

from __future__ import annotations

import asyncio
import random
import time
from datetime import UTC, datetime

import httpx

from inference_optimizer.benchmark.aggregate import _stats
from inference_optimizer.benchmark.token_counter import TokenCounter
from inference_optimizer.loadtest.models import (
    OpenLoopRunResult,
    Phase,
    RequestOutcome,
    RunSummary,
)
from inference_optimizer.loadtest.request import issue_request


def _phase_at_offset(offset: float, warmup_seconds: float, steady_seconds: float) -> Phase:
    if offset < warmup_seconds:
        return "warmup"
    if offset < warmup_seconds + steady_seconds:
        return "steady"
    return "cooldown"


def _summarize_steady(outcomes: list[RequestOutcome], steady_seconds: float) -> RunSummary:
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


async def run_open_loop(
    client: httpx.AsyncClient,
    arrival_rate_per_second: float,
    prompt: str,
    generate_params: dict[str, object],
    warmup_seconds: float,
    steady_seconds: float,
    cooldown_seconds: float,
    request_timeout_seconds: float,
    token_counter: TokenCounter | None,
    seed: int = 0,
    max_inflight: int | None = None,
) -> OpenLoopRunResult:
    run_started_at = datetime.now(UTC).isoformat()
    rng = random.Random(seed)
    total_seconds = warmup_seconds + steady_seconds + cooldown_seconds
    start_perf = time.perf_counter()
    semaphore = asyncio.Semaphore(max_inflight) if max_inflight else None
    outcomes: list[RequestOutcome] = []
    outcomes_lock = asyncio.Lock()

    async def _scheduled_request(request_index: int, scheduled_offset: float) -> None:
        scheduled_at_perf = start_perf + scheduled_offset
        delay = scheduled_at_perf - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        phase = _phase_at_offset(scheduled_offset, warmup_seconds, steady_seconds)

        if semaphore is not None:
            async with semaphore:
                outcome = await issue_request(
                    client=client,
                    client_id=0,
                    request_index=request_index,
                    phase=phase,
                    prompt=prompt,
                    generate_params=generate_params,
                    timeout_seconds=request_timeout_seconds,
                    token_counter=token_counter,
                    scheduled_at_perf=scheduled_at_perf,
                )
        else:
            outcome = await issue_request(
                client=client,
                client_id=0,
                request_index=request_index,
                phase=phase,
                prompt=prompt,
                generate_params=generate_params,
                timeout_seconds=request_timeout_seconds,
                token_counter=token_counter,
                scheduled_at_perf=scheduled_at_perf,
            )

        async with outcomes_lock:
            outcomes.append(outcome)

    tasks: list[asyncio.Task[None]] = []
    request_index = 0
    offset = 0.0
    while offset < total_seconds:
        tasks.append(asyncio.create_task(_scheduled_request(request_index, offset)))
        request_index += 1
        offset += rng.expovariate(arrival_rate_per_second)

    if tasks:
        await asyncio.gather(*tasks)

    scheduled_count = request_index
    achieved_rate = scheduled_count / total_seconds if total_seconds > 0 else 0.0

    return OpenLoopRunResult(
        target_arrival_rate_per_second=arrival_rate_per_second,
        achieved_arrival_rate_per_second=achieved_rate,
        outcomes=outcomes,
        summary=_summarize_steady(outcomes, steady_seconds),
        run_started_at=run_started_at,
    )
