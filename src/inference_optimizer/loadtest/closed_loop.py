"""Closed-loop concurrency testing: a fixed number of persistent clients, each
immediately issuing its next request as soon as its previous one completes
(so true concurrency stays pinned at `concurrency` throughout the run --
contrast with open_loop.py, where arrivals are scheduled independently of
completions).

Controlled start (requirement 5): all `concurrency` client coroutines are
created up front and each awaits an asyncio.Barrier before its first request,
so they begin issuing requests together rather than staggered by however
asyncio happened to schedule their creation.

Phase (requirement 9) is determined by wall-clock elapsed time since the
barrier released, not by request count, so warmup/steady/cooldown boundaries
are time-based and comparable across concurrency levels.
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime

import httpx

from inference_optimizer.benchmark.aggregate import _stats
from inference_optimizer.benchmark.token_counter import TokenCounter
from inference_optimizer.loadtest.models import (
    ClosedLoopRunResult,
    Phase,
    RequestOutcome,
    RunSummary,
)
from inference_optimizer.loadtest.request import issue_request


def _phase_at(elapsed: float, warmup_seconds: float, steady_seconds: float) -> Phase | None:
    if elapsed < warmup_seconds:
        return "warmup"
    if elapsed < warmup_seconds + steady_seconds:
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


async def run_closed_loop(
    client: httpx.AsyncClient,
    concurrency: int,
    prompt: str,
    generate_params: dict[str, object],
    warmup_seconds: float,
    steady_seconds: float,
    cooldown_seconds: float,
    request_timeout_seconds: float,
    token_counter: TokenCounter | None,
) -> ClosedLoopRunResult:
    run_started_at = datetime.now(UTC).isoformat()
    barrier = asyncio.Barrier(concurrency)
    outcomes: list[RequestOutcome] = []
    outcomes_lock = asyncio.Lock()
    total_seconds = warmup_seconds + steady_seconds + cooldown_seconds

    async def _client_loop(client_id: int) -> None:
        await barrier.wait()
        start_perf = time.perf_counter()
        request_index = 0
        while True:
            elapsed = time.perf_counter() - start_perf
            if elapsed >= total_seconds:
                return
            phase = _phase_at(elapsed, warmup_seconds, steady_seconds)
            assert phase is not None  # elapsed < total_seconds guarantees this
            outcome = await issue_request(
                client=client,
                client_id=client_id,
                request_index=request_index,
                phase=phase,
                prompt=prompt,
                generate_params=generate_params,
                timeout_seconds=request_timeout_seconds,
                token_counter=token_counter,
            )
            async with outcomes_lock:
                outcomes.append(outcome)
            request_index += 1

    await asyncio.gather(*(_client_loop(i) for i in range(concurrency)))

    return ClosedLoopRunResult(
        concurrency=concurrency,
        outcomes=outcomes,
        summary=_summarize_steady(outcomes, steady_seconds),
        run_started_at=run_started_at,
    )
