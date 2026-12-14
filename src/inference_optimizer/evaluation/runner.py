"""Day 16 evaluation runner: for one model+backend, generates a deterministic
prediction for every example in the dataset, scores each with the task-
appropriate metric, aggregates per-task accuracy/mean-score with a confidence
interval, and persists the full EvalRunReport (with Day 6-style provenance)
to JSON. Mirrors baseline/runner.py's start/health-check/generate/stop shape.

Never fabricates a score: a backend that fails to start returns
status="unavailable" with no predictions; a metric whose dependency is
missing (rouge-score) or whose output can't be parsed is recorded as
metric_available=False / correct=None, not as a guessed pass or fail.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from inference_optimizer.backends import (
    BackendConfig,
    ModelConfig,
    create_backend,
    load_model_config,
)
from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.baseline.metadata import collect_run_metadata
from inference_optimizer.evaluation.confidence import mean_confidence_interval, wilson_interval
from inference_optimizer.evaluation.config import EvalConfig, EvalModelSpec
from inference_optimizer.evaluation.metrics import (
    coding_score,
    exact_match_score,
    math_score,
    structured_score,
    summarization_score,
)
from inference_optimizer.evaluation.models import (
    EvalDatasetManifest,
    EvalExample,
    EvalRunReport,
    ExampleScore,
    PredictionRecord,
    TaskMetricSummary,
)
from inference_optimizer.exceptions import InferenceOptimizerError
from inference_optimizer.logging import get_logger

logger = get_logger(__name__)


async def _generate_predictions(
    backend: InferenceBackend,
    examples: list[EvalExample],
    config: EvalConfig,
) -> list[PredictionRecord]:
    predictions: list[PredictionRecord] = []
    for example in examples:
        params: dict[str, object] = {
            "temperature": config.temperature,
            "top_p": config.top_p,
            "seed": config.seed,
            "max_tokens": example.max_tokens_override or config.max_tokens,
        }
        start = time.perf_counter()
        try:
            result = await backend.generate(example.prompt, **params)
            predictions.append(
                PredictionRecord(
                    example_id=example.id,
                    task_type=example.task_type,
                    prompt=example.prompt,
                    raw_output=result.text,
                    success=True,
                    latency_ms=(time.perf_counter() - start) * 1000,
                )
            )
        except InferenceOptimizerError as exc:
            predictions.append(
                PredictionRecord(
                    example_id=example.id,
                    task_type=example.task_type,
                    prompt=example.prompt,
                    raw_output="",
                    success=False,
                    error=str(exc),
                    latency_ms=(time.perf_counter() - start) * 1000,
                )
            )
    return predictions


def _score_prediction(
    example: EvalExample, prediction: PredictionRecord, coding_timeout_seconds: float
) -> ExampleScore:
    if not prediction.success:
        return ExampleScore(
            example_id=example.id,
            task_type=example.task_type,
            metric_name=f"{example.task_type}_generation_failed",
            metric_available=False,
            unavailable_reason=f"generation failed: {prediction.error}",
        )

    output = prediction.raw_output

    if example.task_type == "qa":
        assert example.reference_answer is not None
        correct, detail = exact_match_score(example.reference_answer, output)
        return ExampleScore(
            example_id=example.id,
            task_type=example.task_type,
            metric_name="exact_match",
            metric_available=True,
            score=1.0 if correct else 0.0,
            correct=correct,
            detail=detail,
        )

    if example.task_type == "math_reasoning":
        assert example.reference_answer is not None
        correct, detail = math_score(example.reference_answer, output)
        return ExampleScore(
            example_id=example.id,
            task_type=example.task_type,
            metric_name="math_exact_match",
            metric_available=True,
            score=1.0 if correct else 0.0,
            correct=correct,
            detail=detail,
        )

    if example.task_type == "structured_extraction":
        assert example.reference_structured is not None
        is_valid, is_exact, detail = structured_score(example.reference_structured, output)
        score = 1.0 if is_exact else (0.5 if is_valid else 0.0)
        return ExampleScore(
            example_id=example.id,
            task_type=example.task_type,
            metric_name="structured_exact_match",
            metric_available=True,
            score=score,
            correct=is_exact,
            detail=detail,
        )

    if example.task_type == "coding":
        assert example.tests is not None
        pass_fraction, all_passed, detail = coding_score(
            example.tests, output, timeout_seconds=coding_timeout_seconds
        )
        return ExampleScore(
            example_id=example.id,
            task_type=example.task_type,
            metric_name="test_pass_rate",
            metric_available=True,
            score=pass_fraction,
            correct=all_passed,
            detail=detail,
        )

    assert example.task_type == "summarization"
    assert example.reference_summary is not None
    available, rouge_f1, detail = summarization_score(example.reference_summary, output)
    return ExampleScore(
        example_id=example.id,
        task_type=example.task_type,
        metric_name="rouge_l_f1",
        metric_available=available,
        score=rouge_f1 if available else None,
        correct=None,
        detail=detail if available else "",
        unavailable_reason=None if available else detail,
    )


def _summarize_task(
    task_type: str, metric_name: str, scores: list[ExampleScore]
) -> TaskMetricSummary:
    scored = [s for s in scores if s.metric_available and s.score is not None]
    if not scored:
        return TaskMetricSummary(
            task_type=task_type,  # type: ignore[arg-type]
            metric_name=metric_name,
            n_examples=len(scores),
            n_scored=0,
            metric_unavailable_reason=(
                scores[0].unavailable_reason if scores else "no examples for this task_type"
            ),
        )

    mean_score = sum(s.score for s in scored if s.score is not None) / len(scored)
    binary_scores = [s for s in scored if s.correct is not None]
    accuracy = None
    confidence_interval = None
    if binary_scores:
        successes = sum(1 for s in binary_scores if s.correct)
        accuracy = successes / len(binary_scores)
        confidence_interval = wilson_interval(successes, len(binary_scores))
    else:
        confidence_interval = mean_confidence_interval(
            [s.score for s in scored if s.score is not None]
        )

    return TaskMetricSummary(
        task_type=task_type,  # type: ignore[arg-type]
        metric_name=metric_name,
        n_examples=len(scores),
        n_scored=len(scored),
        mean_score=mean_score,
        accuracy=accuracy,
        confidence_interval=confidence_interval,
    )


async def run_evaluation(
    model_spec: EvalModelSpec,
    config: EvalConfig,
    examples: list[EvalExample],
    manifest: EvalDatasetManifest,
    repo_root: Path | None = None,
    backend_factory: Callable[[str, ModelConfig, BackendConfig], InferenceBackend] | None = None,
) -> EvalRunReport:
    model_config = load_model_config(model_spec.model_config_path)
    backend_config = BackendConfig(backend_type=model_spec.backend_type)
    run_metadata = collect_run_metadata(model_config, backend_config, repo_root)
    generation_config: dict[str, object] = {
        "temperature": config.temperature,
        "top_p": config.top_p,
        "seed": config.seed,
        "max_tokens": config.max_tokens,
    }

    resolved_backend_factory = backend_factory or create_backend
    backend = resolved_backend_factory(model_spec.backend_type, model_config, backend_config)
    try:
        await backend.start()
        health = await backend.health_check()
        if not health.healthy:
            raise InferenceOptimizerError(f"Backend reported unhealthy: {health.detail}")
    except InferenceOptimizerError as exc:
        logger.error("evaluation_backend_unavailable", label=model_spec.label, error=str(exc))
        return EvalRunReport(
            run_metadata=run_metadata,
            label=model_spec.label,
            dataset_version=manifest.version,
            dataset_path=str(config.dataset_path),
            generation_config=generation_config,
            predictions=[],
            scores=[],
            task_summaries=[],
            status="unavailable",
            unavailable_reason=str(exc),
        )

    try:
        predictions = await _generate_predictions(backend, examples, config)
    finally:
        await backend.stop()

    predictions_by_id = {p.example_id: p for p in predictions}
    scores = [
        _score_prediction(example, predictions_by_id[example.id], config.coding_timeout_seconds)
        for example in examples
    ]

    task_summaries: list[TaskMetricSummary] = []
    for task_type in sorted({e.task_type for e in examples}):
        task_scores = [s for s in scores if s.task_type == task_type]
        metric_name = next(
            (s.metric_name for s in task_scores if s.metric_available), task_scores[0].metric_name
        )
        task_summaries.append(_summarize_task(task_type, metric_name, task_scores))

    report = EvalRunReport(
        run_metadata=run_metadata,
        label=model_spec.label,
        dataset_version=manifest.version,
        dataset_path=str(config.dataset_path),
        generation_config=generation_config,
        predictions=predictions,
        scores=scores,
        task_summaries=task_summaries,
        status="completed",
    )

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    json_path = output_dir / f"eval_{model_spec.label}_{timestamp}_report.json"
    json_path.write_text(report.model_dump_json(indent=2))
    logger.info("evaluation_run_completed", label=model_spec.label, report_path=str(json_path))

    return report
