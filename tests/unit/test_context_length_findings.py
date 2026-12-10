"""build_cache_effect_findings/render_findings_markdown tests against
fixture-labeled synthetic ContextLengthExperimentResult data -- never
claimed as a real measurement, same convention as test_batching_findings.py.
"""

from __future__ import annotations

from inference_optimizer.benchmark.models import BenchmarkSummary, MetricStats
from inference_optimizer.context_length.comparison import build_comparison_rows
from inference_optimizer.context_length.findings import (
    build_cache_effect_findings,
    render_findings_markdown,
)
from inference_optimizer.context_length.models import (
    ContextLengthExperimentResult,
    ContextLengthExperimentSpec,
    ContextLengthMatrixReport,
    SequentialRequestRecord,
)


def _summary(ttft_mean: float) -> BenchmarkSummary:
    stats = MetricStats(count=2, p50=ttft_mean, mean=ttft_mean)
    return BenchmarkSummary(
        total_requests=2,
        warmup_excluded=0,
        measured_requests=2,
        successful_requests=2,
        failed_requests=0,
        failure_rate=0.0,
        ttft_ms=stats,
        latency_ms=MetricStats(count=2, p50=500.0, mean=500.0),
        tpot_ms=MetricStats(count=2, p50=10.0, mean=10.0),
        throughput_tokens_per_second=MetricStats(count=2, p50=10.0, mean=10.0),
    )


def _result(
    experiment_id: str,
    ttft_mean: float,
    prompt_mode: str,
    compare_against: str | None,
    records: list[SequentialRequestRecord],
) -> ContextLengthExperimentResult:
    spec = ContextLengthExperimentSpec(
        id=experiment_id,
        model_config_path="configs/models/qwen2.5-0.5b-instruct.yaml",
        backend_type="llama-cpp",
        description="fixture",
        input_length_target=1024,
        prompt_mode=prompt_mode,  # type: ignore[arg-type]
        compare_against=compare_against,
    )
    return ContextLengthExperimentResult(
        spec=spec,
        status="completed",
        sequential_summary=_summary(ttft_mean),
        sequential_requests=records,
    )


class TestBuildCacheEffectFindings:
    def test_pairs_experiment_with_its_named_baseline(self) -> None:
        baseline = _result(
            "cache_off", ttft_mean=100.0, prompt_mode="repeated_identical",
            compare_against=None, records=[],
        )
        experiment = _result(
            "cache_on",
            ttft_mean=50.0,
            prompt_mode="repeated_identical",
            compare_against="cache_off",
            records=[
                SequentialRequestRecord(
                    request_index=0, is_warmup=False, success=True, ttft_ms=60.0,
                    tpot_ms=1.0, latency_ms=100.0, output_token_count=10,
                ),
                SequentialRequestRecord(
                    request_index=1, is_warmup=False, success=True, ttft_ms=40.0,
                    tpot_ms=1.0, latency_ms=100.0, output_token_count=10,
                ),
            ],
        )

        findings = build_cache_effect_findings([baseline, experiment])

        assert len(findings) == 1
        finding = findings[0]
        assert finding.experiment_id == "cache_on"
        assert finding.baseline_experiment_id == "cache_off"
        assert finding.speedup_ratio == 100.0 / 50.0

    def test_no_findings_when_no_experiment_names_a_baseline(self) -> None:
        result = _result(
            "solo", ttft_mean=100.0, prompt_mode="unique_per_request",
            compare_against=None, records=[],
        )

        findings = build_cache_effect_findings([result])

        assert findings == []

    def test_skips_pairing_when_baseline_is_unavailable(self) -> None:
        unavailable_baseline_spec = ContextLengthExperimentSpec(
            id="cache_off",
            model_config_path="configs/models/qwen2.5-0.5b-instruct.yaml",
            backend_type="llama-cpp",
            description="fixture",
            input_length_target=1024,
        )
        unavailable_baseline = ContextLengthExperimentResult(
            spec=unavailable_baseline_spec, status="unavailable", unavailable_reason="oom"
        )
        experiment = _result(
            "cache_on", ttft_mean=50.0, prompt_mode="repeated_identical",
            compare_against="cache_off", records=[],
        )

        findings = build_cache_effect_findings([unavailable_baseline, experiment])

        assert findings == []


class TestRenderFindingsMarkdown:
    def test_smoke_renders_without_error_and_includes_known_sections(self) -> None:
        result = _result(
            "ctx_a", ttft_mean=100.0, prompt_mode="unique_per_request",
            compare_against=None, records=[],
        )
        rows = build_comparison_rows([result], concurrency_level=4)
        report = ContextLengthMatrixReport(
            run_started_at="2026-01-01T00:00:00+00:00",
            results=[result],
            comparison_rows=rows,
            cache_effect_findings=[],
            unsupported_notes=["ctx_fail: input too long."],
        )

        markdown = render_findings_markdown(report)

        assert "Prefill vs. decode" in markdown
        assert "KV-cache / prefix-reuse findings" in markdown
        assert "ctx_fail: input too long." in markdown
        assert "underestimate" in markdown
