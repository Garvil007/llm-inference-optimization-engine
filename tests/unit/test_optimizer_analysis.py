"""Deterministic unit tests for Day 14's ranking/Pareto/recommendation logic
(optimizer/analysis.py) -- requirements 7, 8, 9, 10.
"""

from __future__ import annotations

from inference_optimizer.optimizer.analysis import (
    build_recommendation,
    compute_pareto_frontier,
    rank_candidates,
)
from inference_optimizer.optimizer.models import (
    BatchingChoice,
    CacheChoice,
    CandidateAggregate,
    CandidateResult,
    ConstraintCheck,
    ConstraintViolation,
    ContextChoice,
    OptimizerCandidateSpec,
    QuantizationChoice,
)


def _spec(candidate_id: str, concurrency: int = 1) -> OptimizerCandidateSpec:
    return OptimizerCandidateSpec(
        id=candidate_id,
        quantization=QuantizationChoice(
            id="q4",
            model_config_path="configs/models/fake.yaml",
            backend_type="llama-cpp",
            precision_label="Q4_K_M",
        ),
        batching=BatchingChoice(id="default"),
        cache=CacheChoice(id="off"),
        context=ContextChoice(id="ctx", input_length_target=128),
        concurrency=concurrency,
    )


def _result(
    candidate_id: str,
    throughput: float,
    latency_p95: float | None,
    peak_rss: float | None,
    status: str = "completed",
) -> CandidateResult:
    aggregate = (
        CandidateAggregate(
            successful_output_tokens_per_second_mean=throughput,
            latency_ms_p95_mean=latency_p95,
            failure_rate_mean=0.0,
            peak_process_rss_mb_max=peak_rss,
            peak_gpu_memory_used_mb_max=None,
            repeats=[],
        )
        if status == "completed"
        else None
    )
    return CandidateResult(
        spec=_spec(candidate_id),
        status=status,  # type: ignore[arg-type]
        aggregate=aggregate,
    )


def test_rank_candidates_sorts_feasible_only_by_throughput_descending() -> None:
    results = [
        _result("slow", throughput=5.0, latency_p95=100.0, peak_rss=100.0),
        _result("fast", throughput=20.0, latency_p95=100.0, peak_rss=100.0),
        _result("infeasible", throughput=50.0, latency_p95=100.0, peak_rss=100.0),
    ]
    checks = [
        ConstraintCheck(candidate_id="slow", satisfied=True, violations=[]),
        ConstraintCheck(candidate_id="fast", satisfied=True, violations=[]),
        ConstraintCheck(
            candidate_id="infeasible",
            satisfied=False,
            violations=[
                ConstraintViolation(constraint="max_p95_latency_ms", limit=50.0, observed=100.0)
            ],
        ),
    ]
    ranked = rank_candidates(results, checks)
    assert [r.candidate_id for r in ranked] == ["fast", "slow"]
    assert ranked[0].rank == 1
    assert ranked[1].rank == 2


def test_pareto_frontier_excludes_dominated_candidates() -> None:
    # "dominated" is strictly worse or equal on every axis than "best".
    results = [
        _result("best", throughput=20.0, latency_p95=100.0, peak_rss=200.0),
        _result("dominated", throughput=10.0, latency_p95=200.0, peak_rss=300.0),
        _result("tradeoff", throughput=15.0, latency_p95=50.0, peak_rss=200.0),
    ]
    frontier_ids = {p.candidate_id for p in compute_pareto_frontier(results)}
    assert "dominated" not in frontier_ids
    assert "best" in frontier_ids
    assert "tradeoff" in frontier_ids


def test_build_recommendation_returns_top_ranked_with_run_ids() -> None:
    results = [_result("cand_a", throughput=10.0, latency_p95=100.0, peak_rss=100.0)]
    ranked = rank_candidates(
        results, [ConstraintCheck(candidate_id="cand_a", satisfied=True, violations=[])]
    )
    recommendation, explanation = build_recommendation(ranked, results, [])
    assert explanation is None
    assert recommendation is not None
    assert recommendation.candidate_id == "cand_a"
    assert recommendation.config_summary["concurrency"] == 1


def test_build_recommendation_explains_constraint_misses_when_none_feasible() -> None:
    results = [_result("cand_a", throughput=10.0, latency_p95=5000.0, peak_rss=100.0)]
    checks = [
        ConstraintCheck(
            candidate_id="cand_a",
            satisfied=False,
            violations=[
                ConstraintViolation(constraint="max_p95_latency_ms", limit=1000.0, observed=5000.0)
            ],
        )
    ]
    recommendation, explanation = build_recommendation([], results, checks)
    assert recommendation is None
    assert explanation is not None
    assert "cand_a" in explanation
    assert "max_p95_latency_ms" in explanation


def test_build_recommendation_explains_when_nothing_completed() -> None:
    recommendation, explanation = build_recommendation([], [], [])
    assert recommendation is None
    assert explanation is not None
    assert "no basis" in explanation
