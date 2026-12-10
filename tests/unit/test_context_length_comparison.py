"""build_comparison_rows tests against fixture-labeled synthetic
ContextLengthExperimentResult data -- never claimed as a real measurement,
same convention as test_batching_findings.py.
"""

from __future__ import annotations

from inference_optimizer.benchmark.models import BenchmarkSummary, MetricStats
from inference_optimizer.context_length.comparison import build_comparison_rows
from inference_optimizer.context_length.models import (
    ContextLengthExperimentResult,
    ContextLengthExperimentSpec,
    PromptLengthDetail,
)


def _summary(ttft_p50: float, tpot_p50: float, failure_rate: float = 0.0) -> BenchmarkSummary:
    stats = MetricStats(count=3, p50=ttft_p50, p95=ttft_p50, p99=ttft_p50, mean=ttft_p50)
    tpot_stats = MetricStats(count=3, p50=tpot_p50, p95=tpot_p50, p99=tpot_p50, mean=tpot_p50)
    return BenchmarkSummary(
        total_requests=3,
        warmup_excluded=1,
        measured_requests=3,
        successful_requests=3,
        failed_requests=0,
        failure_rate=failure_rate,
        ttft_ms=stats,
        latency_ms=MetricStats(count=3, p50=500.0, mean=500.0),
        tpot_ms=tpot_stats,
        throughput_tokens_per_second=MetricStats(count=3, p50=10.0, mean=10.0),
    )


def _result(
    experiment_id: str, input_length_target: int, ttft_p50: float, tpot_p50: float
) -> ContextLengthExperimentResult:
    spec = ContextLengthExperimentSpec(
        id=experiment_id,
        model_config_path="configs/models/qwen2.5-0.5b-instruct.yaml",
        backend_type="llama-cpp",
        description="fixture",
        input_length_target=input_length_target,
        output_target_tokens=10,
    )
    return ContextLengthExperimentResult(
        spec=spec,
        status="completed",
        prompt_detail=PromptLengthDetail(
            target_tokens=input_length_target, measured_tokens=input_length_target - 1
        ),
        sequential_summary=_summary(ttft_p50, tpot_p50),
    )


class TestBuildComparisonRows:
    def test_estimates_prefill_as_ttft_and_decode_as_tpot_times_remaining_tokens(self) -> None:
        result = _result("ctx_a", 100, ttft_p50=50.0, tpot_p50=10.0)

        rows = build_comparison_rows([result], concurrency_level=4)

        assert len(rows) == 1
        row = rows[0]
        assert row.estimated_prefill_ms == 50.0
        assert row.estimated_decode_total_ms == 10.0 * (10 - 1)  # output_target_tokens - 1
        expected_fraction = row.estimated_decode_total_ms / (
            row.estimated_prefill_ms + row.estimated_decode_total_ms
        )
        assert row.decode_fraction == expected_fraction

    def test_skips_unavailable_experiments(self) -> None:
        spec = ContextLengthExperimentSpec(
            id="unavailable_one",
            model_config_path="configs/models/qwen2.5-0.5b-instruct.yaml",
            backend_type="llama-cpp",
            description="fixture",
            input_length_target=5000,
        )
        unavailable = ContextLengthExperimentResult(
            spec=spec, status="unavailable", unavailable_reason="exceeds context_limit"
        )

        rows = build_comparison_rows([unavailable], concurrency_level=4)

        assert rows == []

    def test_decode_fraction_shrinks_as_input_length_grows_while_ttft_rises(self) -> None:
        short = _result("ctx_short", 128, ttft_p50=100.0, tpot_p50=20.0)
        long = _result("ctx_long", 4096, ttft_p50=300.0, tpot_p50=20.0)

        rows = build_comparison_rows([short, long], concurrency_level=4)
        by_id = {row.experiment_id: row for row in rows}

        assert by_id["ctx_long"].decode_fraction < by_id["ctx_short"].decode_fraction
