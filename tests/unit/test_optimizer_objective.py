"""Deterministic unit tests for Day 14's objective/constraint math
(optimizer/objective.py) -- requirements 2 and 3.

successful_output_tokens_per_second recovers each successful request's token
count from output_tokens_per_second * latency_ms / 1000 (see loadtest/
request.py's own derivation), then divides the steady-phase total by
steady_seconds -- these tests build RequestOutcome fixtures with known,
hand-computed token counts to verify the recovery is exact.
"""

from __future__ import annotations

from inference_optimizer.benchmark.models import MetricStats
from inference_optimizer.loadtest.models import ClosedLoopRunResult, RequestOutcome, RunSummary
from inference_optimizer.optimizer.models import (
    CandidateAggregate,
    OptimizerConstraints,
    RepeatMeasurement,
)
from inference_optimizer.optimizer.objective import (
    aggregate_repeats,
    evaluate_constraints,
    successful_output_tokens_per_second,
)


def _outcome(latency_ms: float, tokens_per_second: float, phase: str = "steady") -> RequestOutcome:
    return RequestOutcome(
        client_id=0,
        request_index=0,
        phase=phase,  # type: ignore[arg-type]
        issued_at_perf=0.0,
        success=True,
        status_code=200,
        latency_ms=latency_ms,
        output_tokens_per_second=tokens_per_second,
    )


def _closed_loop(outcomes: list[RequestOutcome], p95: float = 100.0) -> ClosedLoopRunResult:
    successful = [o for o in outcomes if o.phase == "steady" and o.success]
    return ClosedLoopRunResult(
        concurrency=1,
        outcomes=outcomes,
        summary=RunSummary(
            measured_requests=len(successful),
            successful_requests=len(successful),
            failed_requests=0,
            failure_rate=0.0,
            empty_output_responses=0,
            achieved_throughput_requests_per_second=1.0,
            ttft_ms=MetricStats(count=0),
            latency_ms=MetricStats(count=len(successful), p95=p95),
            tpot_ms=MetricStats(count=0),
            throughput_tokens_per_second=MetricStats(count=0),
        ),
        run_started_at="2026-01-01T00:00:00+00:00",
    )


def test_successful_output_tokens_per_second_recovers_exact_token_counts() -> None:
    # Request 1: 2000ms latency at 5 tok/s -> 10 tokens. Request 2: 1000ms at
    # 8 tok/s -> 8 tokens. Total 18 tokens / 6s steady window = 3.0 tok/s.
    outcomes = [_outcome(2000.0, 5.0), _outcome(1000.0, 8.0)]
    result = _closed_loop(outcomes)
    assert successful_output_tokens_per_second(result, steady_seconds=6.0) == 3.0


def test_non_steady_and_failed_outcomes_are_excluded() -> None:
    outcomes = [
        _outcome(1000.0, 10.0, phase="warmup"),
        _outcome(1000.0, 10.0),
        RequestOutcome(
            client_id=0,
            request_index=1,
            phase="steady",  # type: ignore[arg-type]
            issued_at_perf=0.0,
            success=False,
            status_code=500,
            latency_ms=50.0,
        ),
    ]
    result = _closed_loop(outcomes)
    # Only the one successful steady outcome (10 tok/s * 1s = 10 tokens) counts.
    assert successful_output_tokens_per_second(result, steady_seconds=2.0) == 5.0


def test_zero_steady_seconds_returns_zero_not_a_division_error() -> None:
    result = _closed_loop([_outcome(1000.0, 10.0)])
    assert successful_output_tokens_per_second(result, steady_seconds=0.0) == 0.0


def test_aggregate_repeats_takes_mean_of_throughput_and_max_of_memory() -> None:
    repeats = [
        RepeatMeasurement(
            repeat_index=0,
            run_id="r0",
            closed_loop=_closed_loop([_outcome(1000.0, 10.0)], p95=100.0),
            successful_output_tokens_per_second=10.0,
            peak_process_rss_mb=500.0,
            peak_gpu_memory_used_mb=None,
        ),
        RepeatMeasurement(
            repeat_index=1,
            run_id="r1",
            closed_loop=_closed_loop([_outcome(1000.0, 20.0)], p95=200.0),
            successful_output_tokens_per_second=20.0,
            peak_process_rss_mb=700.0,
            peak_gpu_memory_used_mb=None,
        ),
    ]
    aggregate = aggregate_repeats(repeats)
    assert aggregate.successful_output_tokens_per_second_mean == 15.0
    assert aggregate.latency_ms_p95_mean == 150.0
    assert aggregate.peak_process_rss_mb_max == 700.0
    assert aggregate.peak_gpu_memory_used_mb_max is None


def test_evaluate_constraints_reports_no_violations_when_within_limits() -> None:
    aggregate = CandidateAggregate(
        successful_output_tokens_per_second_mean=10.0,
        latency_ms_p95_mean=100.0,
        failure_rate_mean=0.0,
        peak_process_rss_mb_max=500.0,
        peak_gpu_memory_used_mb_max=None,
        repeats=[],
    )
    constraints = OptimizerConstraints(max_p95_latency_ms=200.0, max_failure_rate=0.05)
    check = evaluate_constraints("cand", aggregate, constraints)
    assert check.satisfied is True
    assert check.violations == []


def test_evaluate_constraints_reports_latency_and_failure_rate_violations() -> None:
    aggregate = CandidateAggregate(
        successful_output_tokens_per_second_mean=10.0,
        latency_ms_p95_mean=5000.0,
        failure_rate_mean=0.5,
        peak_process_rss_mb_max=None,
        peak_gpu_memory_used_mb_max=None,
        repeats=[],
    )
    constraints = OptimizerConstraints(max_p95_latency_ms=1000.0, max_failure_rate=0.1)
    check = evaluate_constraints("cand", aggregate, constraints)
    assert check.satisfied is False
    violated = {v.constraint for v in check.violations}
    assert violated == {"max_p95_latency_ms", "max_failure_rate"}


def test_evaluate_constraints_with_no_limits_configured_always_satisfied() -> None:
    aggregate = CandidateAggregate(
        successful_output_tokens_per_second_mean=1.0,
        latency_ms_p95_mean=99999.0,
        failure_rate_mean=1.0,
        peak_process_rss_mb_max=99999.0,
        peak_gpu_memory_used_mb_max=99999.0,
        repeats=[],
    )
    check = evaluate_constraints("cand", aggregate, OptimizerConstraints())
    assert check.satisfied is True
