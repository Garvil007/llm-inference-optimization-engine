"""Day 14 requirements 2 and 3: the primary objective (successful output
tokens per second) and the constraint-satisfaction check.

successful_output_tokens_per_second is derived, not fabricated: each
successful RequestOutcome already carries output_tokens_per_second =
token_count / (latency_ms / 1000) (see loadtest/request.py), so
token_count = output_tokens_per_second * latency_ms / 1000 recovers exactly
how many tokens that request produced. Summing recovered token counts over
the steady phase and dividing by steady_seconds gives a real system-wide
throughput number for that run -- the same steady-phase window Day 10's
RunSummary already uses, just aggregated differently (RunSummary.
throughput_tokens_per_second is a *distribution* over per-request rates, not
a system-wide total).
"""

from __future__ import annotations

from statistics import mean

from inference_optimizer.loadtest.models import ClosedLoopRunResult
from inference_optimizer.optimizer.models import (
    CandidateAggregate,
    ConstraintCheck,
    ConstraintViolation,
    OptimizerConstraints,
    RepeatMeasurement,
)


def successful_output_tokens_per_second(
    result: ClosedLoopRunResult, steady_seconds: float
) -> float:
    if steady_seconds <= 0:
        return 0.0
    steady_successful = [
        outcome
        for outcome in result.outcomes
        if outcome.phase == "steady" and outcome.success
    ]
    total_tokens = sum(
        (outcome.output_tokens_per_second or 0.0) * (outcome.latency_ms / 1000)
        for outcome in steady_successful
    )
    return total_tokens / steady_seconds


def aggregate_repeats(repeats: list[RepeatMeasurement]) -> CandidateAggregate:
    if not repeats:
        raise ValueError("aggregate_repeats requires at least one RepeatMeasurement")

    p95_values = [
        repeat.closed_loop.summary.latency_ms.p95
        for repeat in repeats
        if repeat.closed_loop.summary.latency_ms.p95 is not None
    ]
    process_rss_values = [
        repeat.peak_process_rss_mb for repeat in repeats if repeat.peak_process_rss_mb is not None
    ]
    gpu_values = [
        repeat.peak_gpu_memory_used_mb
        for repeat in repeats
        if repeat.peak_gpu_memory_used_mb is not None
    ]

    return CandidateAggregate(
        successful_output_tokens_per_second_mean=mean(
            repeat.successful_output_tokens_per_second for repeat in repeats
        ),
        latency_ms_p95_mean=mean(p95_values) if p95_values else None,
        failure_rate_mean=mean(repeat.closed_loop.summary.failure_rate for repeat in repeats),
        peak_process_rss_mb_max=max(process_rss_values) if process_rss_values else None,
        peak_gpu_memory_used_mb_max=max(gpu_values) if gpu_values else None,
        repeats=repeats,
    )


def evaluate_constraints(
    candidate_id: str, aggregate: CandidateAggregate, constraints: OptimizerConstraints
) -> ConstraintCheck:
    violations: list[ConstraintViolation] = []

    if (
        constraints.max_p95_latency_ms is not None
        and aggregate.latency_ms_p95_mean is not None
        and aggregate.latency_ms_p95_mean > constraints.max_p95_latency_ms
    ):
        violations.append(
            ConstraintViolation(
                constraint="max_p95_latency_ms",
                limit=constraints.max_p95_latency_ms,
                observed=aggregate.latency_ms_p95_mean,
            )
        )

    if (
        constraints.max_peak_process_rss_mb is not None
        and aggregate.peak_process_rss_mb_max is not None
        and aggregate.peak_process_rss_mb_max > constraints.max_peak_process_rss_mb
    ):
        violations.append(
            ConstraintViolation(
                constraint="max_peak_process_rss_mb",
                limit=constraints.max_peak_process_rss_mb,
                observed=aggregate.peak_process_rss_mb_max,
            )
        )

    if (
        constraints.max_peak_gpu_memory_mb is not None
        and aggregate.peak_gpu_memory_used_mb_max is not None
        and aggregate.peak_gpu_memory_used_mb_max > constraints.max_peak_gpu_memory_mb
    ):
        violations.append(
            ConstraintViolation(
                constraint="max_peak_gpu_memory_mb",
                limit=constraints.max_peak_gpu_memory_mb,
                observed=aggregate.peak_gpu_memory_used_mb_max,
            )
        )

    if (
        constraints.max_failure_rate is not None
        and aggregate.failure_rate_mean > constraints.max_failure_rate
    ):
        violations.append(
            ConstraintViolation(
                constraint="max_failure_rate",
                limit=constraints.max_failure_rate,
                observed=aggregate.failure_rate_mean,
            )
        )

    return ConstraintCheck(
        candidate_id=candidate_id, satisfied=not violations, violations=violations
    )
