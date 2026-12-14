"""Typed schemas for Day 16 output-quality evaluation: dataset examples/manifest,
per-example predictions and scores, per-task aggregate summaries with confidence
intervals, a full per-model EvalRunReport (reusing Day 6's RunMetadata for
provenance), and a reference-vs-candidate RegressionReport.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from inference_optimizer.baseline.models import RunMetadata

TaskType = Literal[
    "qa",
    "structured_extraction",
    "math_reasoning",
    "coding",
    "summarization",
]


class EvalExample(BaseModel):
    id: str
    task_type: TaskType
    prompt: str
    reference_answer: str | None = None
    """Exact expected answer text, for qa/math_reasoning (exact-match after
    normalization)."""
    reference_structured: dict[str, object] | None = None
    """Exact expected output dict, for structured_extraction."""
    reference_summary: str | None = None
    """Reference summary, for summarization (scored with ROUGE-L, not exact match)."""
    tests: list[str] | None = None
    """Executable `assert` statements against a function named `solution`, for
    coding. Each is executed independently so partial credit is possible."""
    max_tokens_override: int | None = None
    metadata: dict[str, object] = {}


class EvalDatasetManifest(BaseModel):
    version: str
    created_at: str
    example_count: int
    task_type_counts: dict[str, int]
    description: str


class PredictionRecord(BaseModel):
    example_id: str
    task_type: TaskType
    prompt: str
    raw_output: str
    success: bool
    """Whether the backend produced output at all (no transport/model error) --
    independent of whether that output was *correct*."""
    error: str | None = None
    latency_ms: float | None = None


class ExampleScore(BaseModel):
    example_id: str
    task_type: TaskType
    metric_name: str
    metric_available: bool
    """False when the metric's dependency isn't installed (e.g. rouge-score)
    or generation failed outright -- score/correct are then None, never a
    fabricated placeholder value."""
    score: float | None = None
    """Continuous score in [0, 1] when computable (coding: pass fraction;
    summarization: ROUGE-L F1; exact-match tasks: 1.0 or 0.0)."""
    correct: bool | None = None
    """Binary correctness, only defined for exact-match-style tasks (qa,
    structured_extraction, math_reasoning) and coding (all tests passed).
    None for summarization, which has no binary notion of "correct"."""
    detail: str = ""
    unavailable_reason: str | None = None


class ConfidenceInterval(BaseModel):
    point_estimate: float
    lower: float
    upper: float
    method: Literal["wilson", "normal_approx"]
    n: int
    """Sample size the interval was computed from. Callers must treat n < 5
    intervals as wide/low-power, not as strong evidence either way."""


class TaskMetricSummary(BaseModel):
    task_type: TaskType
    metric_name: str
    n_examples: int
    n_scored: int
    """Examples where metric_available=True; excludes dependency-unavailable
    or generation-failed examples from mean/accuracy/CI math."""
    mean_score: float | None = None
    accuracy: float | None = None
    """Fraction with correct=True among n_scored; None for tasks with no
    binary correctness notion (summarization)."""
    confidence_interval: ConfidenceInterval | None = None
    metric_unavailable_reason: str | None = None


class EvalRunReport(BaseModel):
    run_metadata: RunMetadata
    label: str
    dataset_version: str
    dataset_path: str
    generation_config: dict[str, object]
    predictions: list[PredictionRecord]
    scores: list[ExampleScore]
    task_summaries: list[TaskMetricSummary]
    status: Literal["completed", "unavailable"]
    unavailable_reason: str | None = None


class RegressionFinding(BaseModel):
    task_type: TaskType
    metric_name: str
    reference_value: float | None
    """Reference run's accuracy for binary-scored tasks, mean_score otherwise."""
    candidate_value: float | None
    reference_ci: ConfidenceInterval | None
    candidate_ci: ConfidenceInterval | None
    delta: float | None
    """candidate_value - reference_value. Negative means the candidate scored
    lower."""
    verdict: Literal["regression", "no_regression_detected", "inconclusive", "not_comparable"]
    reasoning: str


class RegressionReport(BaseModel):
    reference_label: str
    candidate_label: str
    reference_run_id: str
    candidate_run_id: str
    dataset_version: str
    threshold: float
    findings: list[RegressionFinding]
    overall_verdict: Literal["regression_detected", "no_regression_detected", "inconclusive"]
    caveats: list[str]
