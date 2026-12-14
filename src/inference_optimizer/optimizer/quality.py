"""Day 17: extends the Day 14 optimizer with output-quality gating, reusing
Day 16's evaluation pipeline unchanged.

Quality is a property of (model config, backend_type, dataset version,
generation settings) only -- never of batching/cache/context/concurrency --
so it is measured once per distinct `QuantizationChoice`, cached under an
immutable identifier (`quality_cache_key`), and then applied as a hard gate
to every `OptimizerCandidateSpec` that shares that quantization choice.

Per-task-type quality metrics (exact-match accuracy, JSON-match accuracy,
coding test-pass rate, ROUGE-L F1) are never combined into one overall
quality score -- they use different scales and mean different things, and
collapsing them would misrepresent quality (Day 17 requirement 10). Each is
checked independently against its own `min_quality_score` /
`max_quality_degradation` constraint.

A quantization choice whose quality evaluation could not be measured (backend
failed to start) is always excluded, never silently treated as passing. A
non-reference quantization is also excluded if the reference itself has no
completed quality evaluation -- there is no basis to confirm it is not a
regression, so it cannot be confirmed quality-safe either.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from inference_optimizer.backends import BackendConfig, ModelConfig
from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.evaluation import (
    EvalConfig,
    EvalModelSpec,
    compare_runs,
    load_eval_dataset,
    run_evaluation,
)
from inference_optimizer.evaluation.models import (
    EvalDatasetManifest,
    EvalExample,
    EvalRunReport,
    TaskMetricSummary,
)
from inference_optimizer.exceptions import ConfigurationError
from inference_optimizer.logging import get_logger
from inference_optimizer.optimizer.models import (
    QualityConstraintCheck,
    QualityConstraintViolation,
    QualityEvaluationOutcome,
    QualityGateConfig,
    QualityGateReport,
    QuantizationChoice,
)

logger = get_logger(__name__)

NON_COMBINABLE_NOTE = (
    "Per-task-type quality metrics (exact-match accuracy, JSON-match accuracy, "
    "coding test-pass rate, ROUGE-L F1) use different scales and meanings and "
    "are never combined into one overall quality score. Each task_type is "
    "checked independently against its own min_quality_score / "
    "max_quality_degradation constraint; see docs/optimizer.md."
)


def quality_cache_key(
    quantization: QuantizationChoice, dataset_version: str, gate: QualityGateConfig
) -> str:
    """Deterministic identifier for the immutable inputs quality actually
    depends on: model config path, backend type, dataset version, and
    generation settings. Same quantization choice + same dataset + same
    generation settings always produce the same key, regardless of run
    timestamp, batching/cache/context/concurrency choice, or process -- so a
    cached result is always safe to reuse across optimizer runs and across
    every candidate that shares the quantization choice."""
    payload = {
        "model_config_path": str(Path(quantization.model_config_path)),
        "backend_type": quantization.backend_type,
        "dataset_version": dataset_version,
        "temperature": gate.temperature,
        "top_p": gate.top_p,
        "seed": gate.seed,
        "max_tokens": gate.max_tokens,
        "coding_timeout_seconds": gate.coding_timeout_seconds,
    }
    canonical = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


async def _get_or_run_eval(
    quantization: QuantizationChoice,
    gate: QualityGateConfig,
    examples: list[EvalExample],
    manifest: EvalDatasetManifest,
    backend_factory: Callable[[str, ModelConfig, BackendConfig], InferenceBackend] | None,
) -> QualityEvaluationOutcome:
    gate.cache_dir.mkdir(parents=True, exist_ok=True)
    key = quality_cache_key(quantization, manifest.version, gate)
    cache_path = gate.cache_dir / f"{key}.json"

    if cache_path.exists():
        try:
            cached_report = EvalRunReport.model_validate_json(
                cache_path.read_text(encoding="utf-8")
            )
        except (ValueError, OSError) as exc:
            logger.warning(
                "optimizer_quality_cache_corrupt",
                quantization_id=quantization.id,
                cache_key=key,
                error=str(exc),
            )
        else:
            logger.info(
                "optimizer_quality_cache_hit", quantization_id=quantization.id, cache_key=key
            )
            return QualityEvaluationOutcome(
                quantization_id=quantization.id,
                status=cached_report.status,
                unavailable_reason=cached_report.unavailable_reason,
                eval_report_path=cache_path,
                cache_hit=True,
                report=cached_report,
            )

    eval_model_spec = EvalModelSpec(
        label=quantization.id,
        model_config_path=quantization.model_config_path,
        backend_type=quantization.backend_type,
    )
    eval_config = EvalConfig(
        dataset_path=gate.eval_dataset_path,
        output_dir=gate.cache_dir,
        models=[eval_model_spec],
        temperature=gate.temperature,
        top_p=gate.top_p,
        seed=gate.seed,
        max_tokens=gate.max_tokens,
        coding_timeout_seconds=gate.coding_timeout_seconds,
    )
    report = await run_evaluation(
        eval_model_spec, eval_config, examples, manifest, backend_factory=backend_factory
    )
    cache_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    logger.info("optimizer_quality_cache_write", quantization_id=quantization.id, cache_key=key)

    return QualityEvaluationOutcome(
        quantization_id=quantization.id,
        status=report.status,
        unavailable_reason=report.unavailable_reason,
        eval_report_path=cache_path,
        cache_hit=False,
        report=report,
    )


def evaluate_quality_constraints(
    quantization_id: str,
    outcome: QualityEvaluationOutcome,
    reference_outcome: QualityEvaluationOutcome | None,
    gate: QualityGateConfig,
) -> QualityConstraintCheck:
    violations: list[QualityConstraintViolation] = []

    if outcome.status != "completed" or outcome.report is None:
        violations.append(
            QualityConstraintViolation(
                task_type="*",
                kind="missing_quality_data",
                detail=(
                    f"quality evaluation unavailable for {quantization_id!r}: "
                    f"{outcome.unavailable_reason}"
                ),
            )
        )
        return QualityConstraintCheck(
            quantization_id=quantization_id,
            satisfied=False,
            violations=violations,
            non_combinable_note=NON_COMBINABLE_NOTE,
        )

    summaries_by_task: dict[str, TaskMetricSummary] = {
        s.task_type: s for s in outcome.report.task_summaries
    }
    for task_type, min_score in gate.min_quality_score.items():
        summary = summaries_by_task.get(task_type)
        value = None
        if summary is not None:
            value = summary.accuracy if summary.accuracy is not None else summary.mean_score
        if value is None:
            violations.append(
                QualityConstraintViolation(
                    task_type=task_type,
                    kind="missing_quality_data",
                    detail=(
                        f"{task_type}: no scored examples (or metric unavailable) for "
                        f"{quantization_id!r}; cannot confirm score >= {min_score}"
                    ),
                )
            )
        elif value < min_score:
            violations.append(
                QualityConstraintViolation(
                    task_type=task_type,
                    kind="below_minimum",
                    detail=f"{task_type}: score {value:.3f} < required minimum {min_score:.3f}",
                )
            )

    is_reference = quantization_id == gate.reference_quantization_id
    reference_ready = (
        reference_outcome is not None
        and reference_outcome.status == "completed"
        and reference_outcome.report is not None
    )

    if not is_reference and not reference_ready:
        violations.append(
            QualityConstraintViolation(
                task_type="*",
                kind="missing_quality_data",
                detail=(
                    f"reference quantization {gate.reference_quantization_id!r} has no "
                    "completed quality evaluation -- cannot check relative degradation, "
                    "so this candidate cannot be confirmed quality-safe"
                ),
            )
        )
    elif not is_reference:
        assert reference_outcome is not None and reference_outcome.report is not None
        try:
            regression = compare_runs(
                reference=reference_outcome.report,
                candidate=outcome.report,
                threshold=gate.max_quality_degradation,
            )
        except ValueError as exc:
            violations.append(
                QualityConstraintViolation(
                    task_type="*",
                    kind="missing_quality_data",
                    detail=f"quality comparison against reference not possible: {exc}",
                )
            )
        else:
            for finding in regression.findings:
                if finding.verdict == "regression":
                    violations.append(
                        QualityConstraintViolation(
                            task_type=finding.task_type,
                            kind="regression_vs_reference",
                            detail=finding.reasoning,
                        )
                    )

    return QualityConstraintCheck(
        quantization_id=quantization_id,
        satisfied=not violations,
        violations=violations,
        non_combinable_note=NON_COMBINABLE_NOTE,
    )


async def run_quality_gate(
    quality_config: QualityGateConfig | None,
    quantization_choices: list[QuantizationChoice],
    backend_factory: Callable[[str, ModelConfig, BackendConfig], InferenceBackend] | None = None,
) -> QualityGateReport | None:
    """Returns None when quality gating was not configured (`quality_config`
    is None) or was explicitly disabled -- distinct from "configured but
    everything failed", which is reported with `enabled=True` and per-
    quantization `unavailable` outcomes instead."""
    if quality_config is None or not quality_config.enabled:
        return None

    examples, manifest = load_eval_dataset(quality_config.eval_dataset_path)

    unique_quantizations: dict[str, QuantizationChoice] = {}
    for quantization in quantization_choices:
        unique_quantizations.setdefault(quantization.id, quantization)

    if quality_config.reference_quantization_id not in unique_quantizations:
        raise ConfigurationError(
            "quality.reference_quantization_id="
            f"{quality_config.reference_quantization_id!r} is not among configured "
            f"quantization_choices ids {sorted(unique_quantizations)}"
        )

    outcomes: dict[str, QualityEvaluationOutcome] = {}
    for quantization in unique_quantizations.values():
        outcomes[quantization.id] = await _get_or_run_eval(
            quantization, quality_config, examples, manifest, backend_factory
        )

    reference_outcome = outcomes.get(quality_config.reference_quantization_id)
    checks: dict[str, QualityConstraintCheck] = {
        quantization_id: evaluate_quality_constraints(
            quantization_id, outcome, reference_outcome, quality_config
        )
        for quantization_id, outcome in outcomes.items()
    }

    return QualityGateReport(
        enabled=True,
        dataset_version=manifest.version,
        reference_quantization_id=quality_config.reference_quantization_id,
        outcomes=outcomes,
        checks=checks,
        non_combinable_note=NON_COMBINABLE_NOTE,
    )
