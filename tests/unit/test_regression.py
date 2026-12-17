"""Tests for Day 20 regression detection: compatibility checks and
variability-aware threshold logic. Fixtures mirror test_report_analysis.py's
BaselineReport-construction pattern but give direct control over each
repeat's p50/p95 values (rather than always deriving p50 from the first
observation) so threshold/noise-band behavior can be driven precisely.
"""

from __future__ import annotations

from inference_optimizer.backends.models import BackendConfig, GenerationParams, ModelConfig
from inference_optimizer.baseline.models import (
    BaselineReport,
    MemorySample,
    RepeatResult,
    RunMetadata,
    SoftwareVersions,
)
from inference_optimizer.benchmark.models import BenchmarkSummary, MetricStats
from inference_optimizer.hardware.models import (
    CPUInfo,
    DiskInfo,
    GPUInfo,
    HardwareReport,
    MemoryInfo,
    SoftwareInfo,
)
from inference_optimizer.regression.comparator import compare_runs
from inference_optimizer.regression.compatibility import check_compatibility
from inference_optimizer.regression.config import RegressionThresholds


def _hardware(gpu_name: str | None = None) -> HardwareReport:
    return HardwareReport(
        os_name="TestOS",
        os_version="1.0",
        python_version="3.12.0",
        cpu=CPUInfo(physical_cores=4, logical_cores=8, architecture="AMD64"),
        memory=MemoryInfo(total_gb=16.0, available_gb=8.0),
        gpu=GPUInfo(available=gpu_name is not None, name=gpu_name),
        disk=DiskInfo(total_gb=100.0, free_gb=50.0, path="."),
        software=SoftwareInfo(docker_available=False),
    )


def _model_config(revision: str = "deadbeef") -> ModelConfig:
    return ModelConfig(
        name="fake-model",
        tokenizer="fake/tokenizer",
        revision=revision,
        context_limit=2048,
        quantization="Q4_K_M",
        license="apache-2.0",
        default_params=GenerationParams(temperature=0.0, top_p=0.9, max_tokens=256),
    )


def _run_metadata(
    run_id: str = "run-1",
    model_config: ModelConfig | None = None,
    gpu_name: str | None = None,
    backend_type: str = "llama-cpp",
    llama_cpp_python_version: str | None = "0.3.2",
) -> RunMetadata:
    return RunMetadata(
        run_id=run_id,
        started_at="2026-11-27T00:00:00+00:00",
        git_commit_hash="abc123",
        hardware=_hardware(gpu_name=gpu_name),
        software=SoftwareVersions(
            python_version="3.12.0", packages={"llama-cpp-python": llama_cpp_python_version}
        ),
        model_config_snapshot=model_config or _model_config(),
        backend_config_snapshot=BackendConfig(backend_type=backend_type),  # type: ignore[arg-type]
    )


def _stats(p50: float, p95: float) -> MetricStats:
    return MetricStats(count=10, p50=p50, p95=p95, p99=p95, mean=p50, stddev=p50 * 0.05)


def _summary(
    throughput_p50: float, ttft_p50: float, tpot_p50: float, latency_p95: float
) -> BenchmarkSummary:
    return BenchmarkSummary(
        total_requests=10,
        warmup_excluded=0,
        measured_requests=10,
        successful_requests=10,
        failed_requests=0,
        failure_rate=0.0,
        ttft_ms=_stats(ttft_p50, ttft_p50 * 1.2),
        latency_ms=_stats(latency_p95 * 0.8, latency_p95),
        tpot_ms=_stats(tpot_p50, tpot_p50 * 1.2),
        throughput_tokens_per_second=_stats(throughput_p50, throughput_p50 * 1.1),
    )


def _repeat(
    index: int, throughput_p50: float, ttft_p50: float, tpot_p50: float, latency_p95: float
) -> RepeatResult:
    return RepeatResult(
        repeat_index=index,
        wall_time_seconds=1.0,
        requests_per_second=throughput_p50,
        memory_before=MemorySample(
            label="before", process_rss_mb=100.0, gpu_memory_used_mb=None,
            gpu_memory_source="unavailable",
        ),
        memory_after=MemorySample(
            label="after", process_rss_mb=100.0, gpu_memory_used_mb=None,
            gpu_memory_source="unavailable",
        ),
        summary=_summary(throughput_p50, ttft_p50, tpot_p50, latency_p95),
    )


def _report(
    run_metadata: RunMetadata,
    repeats: list[RepeatResult],
    workload_record_ids: list[str] | None = None,
) -> BaselineReport:
    return BaselineReport(
        run_metadata=run_metadata,
        config={},
        workload_record_ids=workload_record_ids or ["a", "b", "c"],
        repeats=repeats,
        status="completed",
    )


_STABLE_REPEATS = [
    (50.0, 20.0, 10.0, 100.0),
    (51.0, 20.5, 10.1, 101.0),
    (49.0, 19.5, 9.9, 99.0),
    (50.5, 20.2, 10.0, 100.5),
]


def _stable_baseline() -> BaselineReport:
    repeats = [_repeat(i, *values) for i, values in enumerate(_STABLE_REPEATS)]
    return _report(_run_metadata(run_id="baseline-run"), repeats)


def _scaled_candidate(
    throughput_factor: float = 1.0,
    ttft_factor: float = 1.0,
    tpot_factor: float = 1.0,
    latency_factor: float = 1.0,
) -> BaselineReport:
    repeats = [
        _repeat(
            i,
            throughput * throughput_factor,
            ttft * ttft_factor,
            tpot * tpot_factor,
            latency * latency_factor,
        )
        for i, (throughput, ttft, tpot, latency) in enumerate(_STABLE_REPEATS)
    ]
    return _report(_run_metadata(run_id="candidate-run"), repeats)


class TestCompatibility:
    def test_identical_runs_are_compatible(self) -> None:
        baseline = _stable_baseline()
        candidate = _report(
            _run_metadata(run_id="candidate-run"), [_repeat(0, 50.0, 20.0, 10.0, 100.0)]
        )

        result = check_compatibility(baseline, candidate)

        assert result.compatible is True
        assert result.mismatches == []

    def test_different_model_revision_is_incompatible(self) -> None:
        baseline = _stable_baseline()
        candidate = _report(
            _run_metadata(run_id="candidate-run", model_config=_model_config(revision="other-sha")),
            [_repeat(0, 50.0, 20.0, 10.0, 100.0)],
        )

        result = check_compatibility(baseline, candidate)

        assert result.compatible is False
        dimensions = {m.dimension for m in result.mismatches}
        assert "model" in dimensions

    def test_different_gpu_presence_is_incompatible(self) -> None:
        baseline = _stable_baseline()
        candidate = _report(
            _run_metadata(run_id="candidate-run", gpu_name="Fake GPU"),
            [_repeat(0, 50.0, 20.0, 10.0, 100.0)],
        )

        result = check_compatibility(baseline, candidate)

        assert result.compatible is False
        assert any(m.dimension == "hardware" for m in result.mismatches)

    def test_different_workload_record_ids_is_incompatible(self) -> None:
        baseline = _stable_baseline()
        candidate = _report(
            _run_metadata(run_id="candidate-run"),
            [_repeat(0, 50.0, 20.0, 10.0, 100.0)],
            workload_record_ids=["x", "y"],
        )

        result = check_compatibility(baseline, candidate)

        assert result.compatible is False
        assert any(m.dimension == "workload" for m in result.mismatches)

    def test_different_backend_package_version_is_incompatible(self) -> None:
        baseline = _stable_baseline()
        candidate = _report(
            _run_metadata(run_id="candidate-run", llama_cpp_python_version="0.9.9"),
            [_repeat(0, 50.0, 20.0, 10.0, 100.0)],
        )

        result = check_compatibility(baseline, candidate)

        assert result.compatible is False
        assert any(m.dimension == "backend_version" for m in result.mismatches)

    def test_different_sampling_config_is_incompatible(self) -> None:
        baseline = _stable_baseline()
        hot_model = _model_config()
        hot_model.default_params = GenerationParams(temperature=1.0, top_p=0.9, max_tokens=256)
        candidate = _report(
            _run_metadata(run_id="candidate-run", model_config=hot_model),
            [_repeat(0, 50.0, 20.0, 10.0, 100.0)],
        )

        result = check_compatibility(baseline, candidate)

        assert result.compatible is False
        assert any(m.dimension == "sampling_config" for m in result.mismatches)


class TestRegressionThresholdLogic:
    def test_incompatible_runs_produce_incompatible_status_and_no_comparisons(self) -> None:
        baseline = _stable_baseline()
        candidate = _report(
            _run_metadata(run_id="candidate-run", model_config=_model_config(revision="other")),
            [_repeat(0, 50.0, 20.0, 10.0, 100.0)],
        )

        report = compare_runs(baseline, candidate, RegressionThresholds())

        assert report.status == "incompatible"
        assert report.comparisons == []

    def test_small_change_within_threshold_is_no_regression(self) -> None:
        baseline = _stable_baseline()
        candidate = _scaled_candidate(
            throughput_factor=0.99, ttft_factor=1.01, tpot_factor=1.01, latency_factor=1.01
        )

        report = compare_runs(baseline, candidate, RegressionThresholds())

        assert report.status == "no_regression"
        assert all(not c.exceeds_threshold for c in report.comparisons)

    def test_large_stable_throughput_drop_confirms_regression(self) -> None:
        baseline = _stable_baseline()
        candidate = _scaled_candidate(throughput_factor=0.5)

        report = compare_runs(baseline, candidate, RegressionThresholds())

        assert report.status == "regression_confirmed"
        throughput = next(
            c for c in report.comparisons if c.metric == "throughput_tokens_per_second"
        )
        assert throughput.exceeds_threshold is True
        assert throughput.regression_confirmed is True
        assert throughput.percent_change is not None
        assert throughput.percent_change < 0

    def test_threshold_exceeded_with_single_baseline_repeat_is_inconclusive_not_confirmed(
        self,
    ) -> None:
        baseline = _report(
            _run_metadata(run_id="baseline-run"), [_repeat(0, 50.0, 20.0, 10.0, 100.0)]
        )
        candidate = _report(
            _run_metadata(run_id="candidate-run"), [_repeat(0, 25.0, 20.0, 10.0, 100.0)]
        )

        report = compare_runs(baseline, candidate, RegressionThresholds())

        throughput = next(
            c for c in report.comparisons if c.metric == "throughput_tokens_per_second"
        )
        assert throughput.exceeds_threshold is True
        assert throughput.regression_confirmed is False
        assert throughput.inconclusive is True
        assert report.status == "inconclusive"

    def test_throughput_improvement_never_flagged_as_regression(self) -> None:
        baseline = _stable_baseline()
        candidate = _scaled_candidate(throughput_factor=2.0)

        report = compare_runs(baseline, candidate, RegressionThresholds())

        throughput = next(
            c for c in report.comparisons if c.metric == "throughput_tokens_per_second"
        )
        assert throughput.exceeds_threshold is False
        assert throughput.regression_confirmed is False

    def test_custom_threshold_config_is_respected(self) -> None:
        baseline = _stable_baseline()
        candidate = _scaled_candidate(throughput_factor=0.9)
        loose_thresholds = RegressionThresholds(throughput_decrease_pct=50.0)

        report = compare_runs(baseline, candidate, loose_thresholds)

        throughput = next(
            c for c in report.comparisons if c.metric == "throughput_tokens_per_second"
        )
        assert throughput.exceeds_threshold is False
        assert report.status == "no_regression"
