"""Day 17 unit tests: optimizer/quality.py's cache-key determinism and the
quality-constraint checker's three violation kinds (below_minimum,
regression_vs_reference, missing_quality_data). Builds minimal EvalRunReport
fixtures directly, same convention as test_evaluation_comparison.py, so each
rule is exercised without a real backend or dataset.
"""

from __future__ import annotations

from pathlib import Path

from inference_optimizer.backends.models import BackendConfig, ModelConfig
from inference_optimizer.baseline.models import RunMetadata, SoftwareVersions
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
from inference_optimizer.optimizer.models import (
    QualityEvaluationOutcome,
    QualityGateConfig,
    QuantizationChoice,
)
from inference_optimizer.optimizer.quality import evaluate_quality_constraints, quality_cache_key


def _quantization(
    quantization_id: str = "q4", model_config_path: str = "configs/models/fake.yaml"
) -> QuantizationChoice:
    return QuantizationChoice(
        id=quantization_id,
        model_config_path=model_config_path,
        backend_type="llama-cpp",
        precision_label="Q4_K_M",
    )


def _gate(**overrides: object) -> QualityGateConfig:
    defaults: dict[str, object] = {
        "eval_dataset_path": Path("data/eval/eval_v1.jsonl"),
        "reference_quantization_id": "q8_0",
        "min_quality_score": {},
        "max_quality_degradation": 0.10,
        "cache_dir": Path("results/optimizer/quality_cache"),
    }
    defaults.update(overrides)
    return QualityGateConfig(**defaults)  # type: ignore[arg-type]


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


def _outcome(
    quantization_id: str,
    report: EvalRunReport | None,
    status: str = "completed",
    unavailable_reason: str | None = None,
) -> QualityEvaluationOutcome:
    return QualityEvaluationOutcome(
        quantization_id=quantization_id,
        status=status,  # type: ignore[arg-type]
        unavailable_reason=unavailable_reason,
        eval_report_path=Path("results/optimizer/quality_cache/fake.json"),
        cache_hit=False,
        report=report,
    )


def test_quality_cache_key_is_deterministic_for_identical_inputs():
    gate = _gate()
    key_a = quality_cache_key(_quantization(), "v1", gate)
    key_b = quality_cache_key(_quantization(), "v1", gate)
    assert key_a == key_b


def test_quality_cache_key_changes_with_model_config_path():
    gate = _gate()
    key_a = quality_cache_key(_quantization(model_config_path="a.yaml"), "v1", gate)
    key_b = quality_cache_key(_quantization(model_config_path="b.yaml"), "v1", gate)
    assert key_a != key_b


def test_quality_cache_key_changes_with_dataset_version():
    gate = _gate()
    key_a = quality_cache_key(_quantization(), "v1", gate)
    key_b = quality_cache_key(_quantization(), "v2", gate)
    assert key_a != key_b


def test_quality_cache_key_changes_with_generation_settings():
    gate_a = _gate(seed=42)
    gate_b = _gate(seed=43)
    key_a = quality_cache_key(_quantization(), "v1", gate_a)
    key_b = quality_cache_key(_quantization(), "v1", gate_b)
    assert key_a != key_b


def test_unavailable_evaluation_is_excluded_not_treated_as_passing():
    gate = _gate()
    outcome = _outcome("q4_k_m", report=None, status="unavailable", unavailable_reason="boom")
    check = evaluate_quality_constraints("q4_k_m", outcome, reference_outcome=None, gate=gate)
    assert check.satisfied is False
    assert check.violations[0].kind == "missing_quality_data"
    assert "boom" in check.violations[0].detail


def test_below_minimum_quality_score_is_rejected():
    gate = _gate(min_quality_score={"qa": 0.9})
    outcome = _outcome("q4_k_m", _report("r1", "q4_k_m", [_summary("qa", 2, 4)]))
    check = evaluate_quality_constraints("q4_k_m", outcome, reference_outcome=None, gate=gate)
    assert check.satisfied is False
    assert any(v.kind == "below_minimum" and v.task_type == "qa" for v in check.violations)


def test_missing_task_type_for_min_quality_score_is_rejected_not_skipped():
    gate = _gate(min_quality_score={"coding": 0.5})
    # report only scored "qa" -- "coding" is required but absent.
    outcome = _outcome("q4_k_m", _report("r1", "q4_k_m", [_summary("qa", 4, 4)]))
    check = evaluate_quality_constraints("q4_k_m", outcome, reference_outcome=None, gate=gate)
    assert check.satisfied is False
    assert any(
        v.kind == "missing_quality_data" and v.task_type == "coding" for v in check.violations
    )


def test_reference_quantization_skips_its_own_degradation_check():
    gate = _gate(reference_quantization_id="q8_0", min_quality_score={"qa": 0.5})
    reference_report = _report("ref", "q8_0", [_summary("qa", 4, 4)])
    check = evaluate_quality_constraints(
        "q8_0",
        _outcome("q8_0", reference_report),
        reference_outcome=_outcome("q8_0", reference_report),
        gate=gate,
    )
    assert check.satisfied is True


def test_regression_relative_to_reference_is_rejected():
    gate = _gate(reference_quantization_id="q8_0", max_quality_degradation=0.10)
    reference_report = _report("ref", "q8_0", [_summary("qa", 4, 4)])
    candidate_report = _report("cand", "q4_k_m", [_summary("qa", 1, 4)])
    reference_outcome = _outcome("q8_0", reference_report)
    candidate_outcome = _outcome("q4_k_m", candidate_report)

    check = evaluate_quality_constraints(
        "q4_k_m", candidate_outcome, reference_outcome=reference_outcome, gate=gate
    )
    assert check.satisfied is False
    assert any(
        v.kind == "regression_vs_reference" and v.task_type == "qa" for v in check.violations
    )


def test_no_regression_on_small_sample_below_degradation_threshold_passes():
    gate = _gate(reference_quantization_id="q8_0", max_quality_degradation=0.10)
    reference_report = _report("ref", "q8_0", [_summary("qa", 4, 4)])
    candidate_report = _report("cand", "q4_k_m", [_summary("qa", 4, 4)])
    reference_outcome = _outcome("q8_0", reference_report)
    candidate_outcome = _outcome("q4_k_m", candidate_report)

    check = evaluate_quality_constraints(
        "q4_k_m", candidate_outcome, reference_outcome=reference_outcome, gate=gate
    )
    # Identical accuracy at n=4: comparison.py reports "inconclusive", which
    # is not a "regression" verdict, so there is no regression violation.
    assert check.satisfied is True


def test_missing_reference_quality_data_rejects_non_reference_candidate():
    gate = _gate(reference_quantization_id="q8_0")
    candidate_report = _report("cand", "q4_k_m", [_summary("qa", 4, 4)])
    candidate_outcome = _outcome("q4_k_m", candidate_report)

    check = evaluate_quality_constraints(
        "q4_k_m", candidate_outcome, reference_outcome=None, gate=gate
    )
    assert check.satisfied is False
    assert any(v.kind == "missing_quality_data" for v in check.violations)


def test_non_combinable_note_is_always_present():
    gate = _gate()
    outcome = _outcome("q4_k_m", _report("r1", "q4_k_m", [_summary("qa", 4, 4)]))
    check = evaluate_quality_constraints("q4_k_m", outcome, reference_outcome=None, gate=gate)
    assert "never" in check.non_combinable_note
    assert "combined" in check.non_combinable_note
