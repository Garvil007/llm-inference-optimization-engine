"""Day 14 requirements 7-10: rank feasible candidates by the primary
objective, compute a Pareto frontier over latency/throughput/memory, and
build either a recommendation (candidate + supporting run IDs) or -- when
nothing satisfies the constraints -- an explicit explanation naming the
closest miss. Never calls a candidate "optimal" in any absolute sense: only
"best observed within this tested search space", stated in the rationale.
"""

from __future__ import annotations

from inference_optimizer.optimizer.models import (
    CandidateResult,
    ConstraintCheck,
    OptimizationRecommendation,
    ParetoPoint,
    RankedCandidate,
)


def _peak_memory_mb(result: CandidateResult) -> float | None:
    if result.aggregate is None:
        return None
    candidates = [
        value
        for value in (
            result.aggregate.peak_process_rss_mb_max,
            result.aggregate.peak_gpu_memory_used_mb_max,
        )
        if value is not None
    ]
    return max(candidates) if candidates else None


def _run_ids(result: CandidateResult) -> list[str]:
    if result.aggregate is None:
        return []
    return [repeat.run_id for repeat in result.aggregate.repeats]


def rank_candidates(
    results: list[CandidateResult], constraint_checks: list[ConstraintCheck]
) -> list[RankedCandidate]:
    satisfied_ids = {check.candidate_id for check in constraint_checks if check.satisfied}
    feasible = [
        result
        for result in results
        if result.status == "completed"
        and result.aggregate is not None
        and result.spec.id in satisfied_ids
    ]
    feasible.sort(
        key=lambda r: r.aggregate.successful_output_tokens_per_second_mean,  # type: ignore[union-attr]
        reverse=True,
    )
    return [
        RankedCandidate(
            candidate_id=result.spec.id,
            rank=rank,
            successful_output_tokens_per_second=(
                result.aggregate.successful_output_tokens_per_second_mean  # type: ignore[union-attr]
            ),
            supporting_run_ids=_run_ids(result),
        )
        for rank, result in enumerate(feasible, start=1)
    ]


def compute_pareto_frontier(results: list[CandidateResult]) -> list[ParetoPoint]:
    """Non-dominated set over (maximize throughput, minimize p95 latency,
    minimize peak memory) across every completed candidate, regardless of
    constraint satisfaction -- the frontier shows tradeoffs available in the
    tested search space, not just the feasible subset."""
    completed = [r for r in results if r.status == "completed" and r.aggregate is not None]
    points = [
        (
            result,
            result.aggregate.successful_output_tokens_per_second_mean,  # type: ignore[union-attr]
            result.aggregate.latency_ms_p95_mean,  # type: ignore[union-attr]
            _peak_memory_mb(result),
        )
        for result in completed
    ]

    def _dominates(a: tuple, b: tuple) -> bool:
        _, a_tp, a_lat, a_mem = a
        _, b_tp, b_lat, b_mem = b
        a_lat_cmp = a_lat if a_lat is not None else float("inf")
        b_lat_cmp = b_lat if b_lat is not None else float("inf")
        a_mem_cmp = a_mem if a_mem is not None else float("inf")
        b_mem_cmp = b_mem if b_mem is not None else float("inf")
        at_least_as_good = a_tp >= b_tp and a_lat_cmp <= b_lat_cmp and a_mem_cmp <= b_mem_cmp
        strictly_better = a_tp > b_tp or a_lat_cmp < b_lat_cmp or a_mem_cmp < b_mem_cmp
        return at_least_as_good and strictly_better

    frontier = [
        point
        for point in points
        if not any(_dominates(other, point) for other in points if other is not point)
    ]

    return [
        ParetoPoint(
            candidate_id=result.spec.id,
            successful_output_tokens_per_second=throughput,
            latency_ms_p95=latency,
            peak_memory_mb=memory,
            supporting_run_ids=_run_ids(result),
        )
        for result, throughput, latency, memory in frontier
    ]


def build_recommendation(
    ranked_feasible: list[RankedCandidate],
    results: list[CandidateResult],
    constraint_checks: list[ConstraintCheck],
) -> tuple[OptimizationRecommendation | None, str | None]:
    if ranked_feasible:
        top = ranked_feasible[0]
        result = next(r for r in results if r.spec.id == top.candidate_id)
        spec = result.spec
        config_summary = {
            "quantization": spec.quantization.id,
            "precision_label": spec.quantization.precision_label,
            "backend_type": spec.quantization.backend_type,
            "batching": spec.batching.id,
            "cache": spec.cache.id,
            "context": spec.context.id,
            "concurrency": spec.concurrency,
        }
        return (
            OptimizationRecommendation(
                candidate_id=top.candidate_id,
                config_summary=config_summary,
                successful_output_tokens_per_second=top.successful_output_tokens_per_second,
                latency_ms_p95=result.aggregate.latency_ms_p95_mean if result.aggregate else None,
                peak_memory_mb=_peak_memory_mb(result),
                supporting_run_ids=top.supporting_run_ids,
                rationale=(
                    f"Best observed successful-output-tokens/sec "
                    f"({top.successful_output_tokens_per_second:.3f}) among candidates that "
                    "satisfied every configured constraint, within this tested search space "
                    "only -- never claimed optimal beyond it."
                ),
            ),
            None,
        )

    completed_checks = [c for c in constraint_checks if not c.satisfied]
    if not completed_checks:
        return None, (
            "No candidate completed measurement (every candidate was rejected as "
            "incompatible or came back unavailable) -- there is no basis for a "
            "recommendation or a constraint comparison."
        )

    lines = []
    for check in completed_checks:
        for violation in check.violations:
            margin = violation.observed - violation.limit
            lines.append(
                f"{check.candidate_id}: {violation.constraint} limit={violation.limit}, "
                f"observed={violation.observed} (missed by {margin:+.3f})"
            )
    explanation = (
        "No tested configuration satisfied all configured constraints. "
        "Per-candidate violations: " + "; ".join(lines)
    )
    return None, explanation
