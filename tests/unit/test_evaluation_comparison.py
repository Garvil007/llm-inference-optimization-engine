"""Unit tests for Day 16's reference-vs-candidate regression comparison.
Builds minimal EvalRunReport fixtures directly (no backend/dataset needed)
so each regression rule can be exercised in isolation.
"""

from __future__ import annotations

import pytest

from inference_optimizer.backends.models import BackendConfig, ModelConfig
from inference_optimizer.baseline.models import RunMetadata, SoftwareVersions
from inference_optimizer.evaluation.comparison import compare_runs
from inference_optimizer.evaluation.confidence import wilson_interval
from inference_optimizer.evaluation.models import EvalRunReport, TaskMetricSummary
from inference_optimizer.hardware.models import (
    CPUInfo,
    DiskInfo,
    GPUInfo,
    HardwareReport,
    MemoryInfo,
    SoftwareInfo,
)


def _model_config() -> ModelConfig:
    return ModelConfig(
        name="fake-model",
        tokenizer="fake/tokenizer",
        revision="deadbeef",
        context_limit=2048,
        quantization="Q4_K_M",
        license="apache-2.0",
    )


def _run_metadata(run_id: str) -> RunMetadata:
    return RunMetadata(
        run_id=run_id,
        started_at="2026-01-01T00:00:00Z",
        git_commit_hash=None,
        hardware=HardwareReport(
            os_name="test-os",
            os_version="1.0",
            python_version="3.12.0",
            cpu=CPUInfo(physical_cores=1, logical_cores=1, architecture="x86_64"),
            memory=MemoryInfo(total_gb=1.0, available_gb=1.0),
            gpu=GPUInfo(available=False),
            disk=DiskInfo(total_gb=1.0, free_gb=1.0, path="/"),
            software=SoftwareInfo(docker_available=False),
        ),
        software=SoftwareVersions(python_version="3.12.0", packages={}),
        model_config_snapshot=_model_config(),
        backend_config_snapshot=BackendConfig(backend_type="llama-cpp"),
    )


def _report(run_id: str, label: str, summaries: list[TaskMetricSummary]) -> EvalRunReport:
    return EvalRunReport(
        run_metadata=_run_metadata(run_id),
        label=label,
        dataset_version="v1",
        dataset_path="data/eval/eval_v1.jsonl",
        generation_config={"temperature": 0.0, "top_p": 1.0, "seed": 42, "max_tokens": 64},
        predictions=[],
        scores=[],
        task_summaries=summaries,
        status="completed",
    )


def _summary(task_type: str, successes: int, n: int) -> TaskMetricSummary:
    return TaskMetricSummary(
        task_type=task_type,  # type: ignore[arg-type]
        metric_name="exact_match",
        n_examples=n,
        n_scored=n,
        mean_score=successes / n,
        accuracy=successes / n,
        confidence_interval=wilson_interval(successes, n),
    )


def test_compare_runs_rejects_mismatched_dataset_versions():
    reference = _report("ref", "q8_0", [_summary("qa", 4, 4)])
    candidate = _report("cand", "q4_k_m", [_summary("qa", 4, 4)])
    candidate = candidate.model_copy(update={"dataset_version": "v2"})
    with pytest.raises(ValueError, match="dataset version"):
        compare_runs(reference, candidate, threshold=0.10)


def test_compare_runs_identical_accuracy_is_inconclusive_at_small_n():
    reference = _report("ref", "q8_0", [_summary("qa", 4, 4)])
    candidate = _report("cand", "q4_k_m", [_summary("qa", 4, 4)])
    report = compare_runs(reference, candidate, threshold=0.10)
    assert report.overall_verdict == "inconclusive"  # n=4 is below the reliability floor
    assert report.findings[0].verdict == "inconclusive"


def test_compare_runs_large_accuracy_drop_is_flagged_regression():
    reference = _report("ref", "q8_0", [_summary("qa", 4, 4)])
    candidate = _report("cand", "q4_k_m", [_summary("qa", 1, 4)])
    report = compare_runs(reference, candidate, threshold=0.10)
    assert report.overall_verdict == "regression_detected"
    assert report.findings[0].verdict == "regression"
    assert report.findings[0].delta == pytest.approx(-0.75)


def test_compare_runs_small_drop_above_threshold_is_flagged_regression():
    # 4/4 vs 3/4 is a 25pp drop, which is >= the default 0.10 threshold, so this
    # registers as regression via the magnitude rule even though the Wilson
    # CIs at n=4 overlap heavily.
    reference = _report("ref", "q8_0", [_summary("qa", 4, 4)])
    candidate = _report("cand", "q4_k_m", [_summary("qa", 3, 4)])
    report = compare_runs(reference, candidate, threshold=0.10)
    assert report.findings[0].verdict == "regression"


def test_compare_runs_no_shared_scorable_examples_is_not_comparable():
    reference = _report(
        "ref",
        "q8_0",
        [
            TaskMetricSummary(
                task_type="summarization",
                metric_name="rouge_l_f1",
                n_examples=4,
                n_scored=0,
                metric_unavailable_reason="rouge-score not installed",
            )
        ],
    )
    candidate = _report(
        "cand",
        "q4_k_m",
        [
            TaskMetricSummary(
                task_type="summarization",
                metric_name="rouge_l_f1",
                n_examples=4,
                n_scored=0,
                metric_unavailable_reason="rouge-score not installed",
            )
        ],
    )
    report = compare_runs(reference, candidate, threshold=0.10)
    assert report.findings[0].verdict == "not_comparable"
    assert report.overall_verdict == "inconclusive"


def test_compare_runs_caveats_warn_against_similarity_based_quality_claims():
    reference = _report("ref", "q8_0", [_summary("qa", 4, 4)])
    candidate = _report("cand", "q4_k_m", [_summary("qa", 4, 4)])
    report = compare_runs(reference, candidate, threshold=0.10)
    assert any(
        "never" in caveat and "evidence of preserved" in caveat for caveat in report.caveats
    )
