"""Typed schemas for Day 10's concurrent load-testing engine.

A RequestOutcome is the per-request record captured by both the closed-loop
and open-loop runners (see closed_loop.py/open_loop.py): status, TTFT, TPOT,
end-to-end latency, and -- for open-loop only -- the client-side queue wait
(actual send time minus the scheduled arrival time). phase tags which of the
three run phases (warmup/steady/cooldown) the request belongs to; only
"steady" outcomes feed the aggregate RunSummary, same warmup-exclusion
convention as benchmark/aggregate.py, extended with a matching cooldown
exclusion (both measure transient, not steady-state, behavior).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from inference_optimizer.benchmark.models import MetricStats

Phase = Literal["warmup", "steady", "cooldown"]


class RequestOutcome(BaseModel):
    client_id: int
    """Closed-loop: which of the N fixed clients issued this request. Open-loop:
    always 0 (there are no persistent clients, only scheduled one-shot requests)."""
    request_index: int
    phase: Phase

    scheduled_at_perf: float | None = None
    """Open-loop only: the intended send time (time.perf_counter() timeline)."""
    issued_at_perf: float
    queue_wait_ms: float | None = None
    """Open-loop only: issued_at_perf - scheduled_at_perf, i.e. how long the
    client had to wait past its scheduled arrival before actually sending (either
    because it hit an optional max_inflight cap or because the event loop was
    saturated). None for closed-loop, where there is no fixed schedule to miss."""

    success: bool
    status_code: int | None = None
    error: str | None = None

    ttft_ms: float | None = None
    latency_ms: float
    tpot_ms: float | None = None
    output_tokens_per_second: float | None = None


class RunSummary(BaseModel):
    """Aggregate over one run's "steady" phase only -- warmup and cooldown
    outcomes are recorded in `outcomes` but never contribute here, same
    rationale as BenchmarkSummary's warmup exclusion."""

    measured_requests: int
    successful_requests: int
    failed_requests: int
    failure_rate: float
    empty_output_responses: int
    """Count of *successful* (status 200, no stream error) requests whose
    output_tokens_per_second is exactly 0.0 -- i.e. the backend returned zero
    generated tokens. A real run on this machine found this rate rises sharply
    with concurrency (confirmed by direct reproduction: concurrent requests to
    the single llama.cpp backend can return empty completions, or even a 500,
    rather than a real generation -- a backend concurrency-safety bug, not a
    performance effect). achieved_throughput_requests_per_second above counts
    these as "successful", so it overstates real generation throughput
    whenever this is nonzero -- see docs/load_testing.md."""
    achieved_throughput_requests_per_second: float
    ttft_ms: MetricStats
    latency_ms: MetricStats
    tpot_ms: MetricStats
    throughput_tokens_per_second: MetricStats


class HardwareCapNote(BaseModel):
    requested_value: float
    reason: str


class ClosedLoopRunResult(BaseModel):
    mode: Literal["closed_loop"] = "closed_loop"
    concurrency: int
    outcomes: list[RequestOutcome]
    summary: RunSummary
    run_started_at: str


class OpenLoopRunResult(BaseModel):
    mode: Literal["open_loop"] = "open_loop"
    target_arrival_rate_per_second: float
    achieved_arrival_rate_per_second: float
    """Requests actually scheduled / total run duration -- compared against the
    target rate to show whether the generator kept up (it always should; this
    is a sanity check on the scheduling loop, not a backend measurement)."""
    outcomes: list[RequestOutcome]
    summary: RunSummary
    run_started_at: str


class SaturationFinding(BaseModel):
    """Where (if anywhere) throughput stopped scaling with added concurrency
    while p95 latency grew sharply -- computed only from completed closed-loop
    runs, see comparison.py. observed=False means the configured concurrency
    levels never showed this pattern, which is reported as-is rather than
    guessed at."""

    observed: bool
    concurrency_level: int | None = None
    detail: str


class LoadTestReport(BaseModel):
    run_started_at: str
    hardware_snapshot: dict[str, object]
    """detect_hardware().model_dump() at run time -- real, not cached/fabricated."""
    hardware_skipped_concurrency_levels: list[HardwareCapNote]
    closed_loop_results: list[ClosedLoopRunResult]
    open_loop_results: list[OpenLoopRunResult]
    saturation: SaturationFinding
