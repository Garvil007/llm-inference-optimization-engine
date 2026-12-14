"""Typed schemas for Day 14's rule-based inference configuration optimizer.

A search space point (OptimizerCandidateSpec) is built from four independent
choice dimensions -- quantization/backend, batching knobs, llama.cpp prompt
cache, and workload context length -- crossed with a concurrency level. Each
candidate is measured by running a real Day 10 closed-loop concurrency sweep
point (one concurrency level, `repeats` independent repetitions) against the
real Day 4 API, never a fabricated number. Diagnosis of *why* something is
slow is Day 13's job (diagnostics/); this module only selects a configuration
from measured candidates -- it does not explain bottlenecks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from inference_optimizer.backends.models import (
    LlamaCppBatchingConfig,
    LlamaCppCacheConfig,
    VLLMBatchingConfig,
)
from inference_optimizer.evaluation.models import EvalRunReport
from inference_optimizer.loadtest.models import ClosedLoopRunResult
from inference_optimizer.workload.models import InputLengthTarget


class QuantizationChoice(BaseModel):
    id: str
    model_config_path: Path
    backend_type: Literal["llama-cpp", "vllm"]
    precision_label: str


class BatchingChoice(BaseModel):
    id: str
    llama_cpp_batching: LlamaCppBatchingConfig | None = None
    vllm_batching: VLLMBatchingConfig | None = None


class CacheChoice(BaseModel):
    id: str
    llama_cpp_cache: LlamaCppCacheConfig | None = None


class ContextChoice(BaseModel):
    id: str
    input_length_target: InputLengthTarget | None = None
    """None samples any workload record regardless of length."""
    output_target_tokens: int = 32


class OptimizerCandidateSpec(BaseModel):
    id: str
    quantization: QuantizationChoice
    batching: BatchingChoice
    cache: CacheChoice
    context: ContextChoice
    concurrency: int


class CandidateRejection(BaseModel):
    candidate_id: str
    reason: str


class RepeatMeasurement(BaseModel):
    repeat_index: int
    run_id: str
    closed_loop: ClosedLoopRunResult
    successful_output_tokens_per_second: float
    """Derived from RequestOutcome.output_tokens_per_second * latency_ms/1000
    (recovers each successful request's real completed token count, see
    objective.py) summed over the steady phase and divided by steady_seconds
    -- a real measured aggregate, not an estimate."""
    peak_process_rss_mb: float | None
    peak_gpu_memory_used_mb: float | None


class CandidateAggregate(BaseModel):
    successful_output_tokens_per_second_mean: float
    latency_ms_p95_mean: float | None
    failure_rate_mean: float
    peak_process_rss_mb_max: float | None
    peak_gpu_memory_used_mb_max: float | None
    repeats: list[RepeatMeasurement]


class CandidateResult(BaseModel):
    spec: OptimizerCandidateSpec
    status: Literal["completed", "unavailable"]
    unavailable_reason: str | None = None
    aggregate: CandidateAggregate | None = None


class OptimizerConstraints(BaseModel):
    max_p95_latency_ms: float | None = None
    max_peak_process_rss_mb: float | None = None
    max_peak_gpu_memory_mb: float | None = None
    max_failure_rate: float | None = None


class ConstraintViolation(BaseModel):
    constraint: str
    limit: float
    observed: float


class QualityGateConfig(BaseModel):
    """Day 17: optional quality gating layered onto the Day 14 search.

    Quality depends only on (model config, backend_type, dataset version,
    generation settings) -- never on batching/cache/context/concurrency --
    so it is evaluated once per distinct `quantization_choices` entry, not
    once per candidate, and the result is reused across every candidate
    that shares that quantization choice (see quality.py's cache key).
    """

    enabled: bool = True
    eval_dataset_path: Path
    reference_quantization_id: str
    """Which `quantization_choices` id is the quality baseline. Every other
    quantization choice is checked for degradation relative to this one via
    Day 16's `compare_runs`."""
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 42
    max_tokens: int = 64
    coding_timeout_seconds: float = 5.0
    min_quality_score: dict[str, float] = {}
    """task_type -> minimum required accuracy/mean_score (0-1). A task_type
    absent here has no absolute floor, only the relative-degradation check
    below."""
    max_quality_degradation: float = 0.10
    """Reused directly as Day 16 comparison.py's `threshold`: the minimum
    point-estimate drop (0-1) that flags a task as regressed relative to
    `reference_quantization_id`, combined with that module's CI-separation
    rule."""
    cache_dir: Path = Path("results/optimizer/quality_cache")


class QualityConstraintViolation(BaseModel):
    task_type: str
    """'*' when the violation is not specific to one task_type (e.g. the
    whole quality evaluation was unavailable)."""
    kind: Literal["below_minimum", "regression_vs_reference", "missing_quality_data"]
    detail: str


class QualityConstraintCheck(BaseModel):
    quantization_id: str
    satisfied: bool
    violations: list[QualityConstraintViolation]
    non_combinable_note: str
    """Always present, even when satisfied -- states that heterogeneous
    per-task-type metrics (exact-match accuracy, JSON-match accuracy, coding
    test-pass rate, ROUGE-L F1) are never combined into one overall quality
    score (Day 17 requirement 10). See docs/optimizer.md."""


class QualityEvaluationOutcome(BaseModel):
    quantization_id: str
    status: Literal["completed", "unavailable"]
    unavailable_reason: str | None = None
    eval_report_path: Path | None = None
    cache_hit: bool = False
    report: EvalRunReport | None = None
    """None only when status == "unavailable" -- never a fabricated report."""


class QualityGateReport(BaseModel):
    enabled: bool
    dataset_version: str | None
    reference_quantization_id: str | None
    outcomes: dict[str, QualityEvaluationOutcome]
    checks: dict[str, QualityConstraintCheck]
    non_combinable_note: str


class ConstraintCheck(BaseModel):
    candidate_id: str
    satisfied: bool
    violations: list[ConstraintViolation]
    quality_violations: list[QualityConstraintViolation] = []
    """Populated from this candidate's quantization choice's
    QualityConstraintCheck when a quality gate is configured; empty (never
    assumed satisfied) when it is not."""


class RankedCandidate(BaseModel):
    candidate_id: str
    rank: int
    successful_output_tokens_per_second: float
    supporting_run_ids: list[str]
    quality_violation_count: int = 0


class ParetoPoint(BaseModel):
    candidate_id: str
    successful_output_tokens_per_second: float
    latency_ms_p95: float | None
    peak_memory_mb: float | None
    """max(peak_process_rss_mb_max, peak_gpu_memory_used_mb_max) among
    whichever is available -- not a sum of the two, which would conflate
    distinct resources. None when neither was measured."""
    quality_violation_count: int = 0
    """Count of this candidate's quality-constraint violations, not a
    weighted quality score (Day 17 requirement 10 forbids combining
    heterogeneous per-task metrics into one score) -- a count is a legitimate
    integer to minimize alongside throughput/latency/memory in the Pareto
    dominance check, so this is the quality axis used there."""
    supporting_run_ids: list[str]


class OptimizationRecommendation(BaseModel):
    candidate_id: str
    config_summary: dict[str, object]
    successful_output_tokens_per_second: float
    latency_ms_p95: float | None
    peak_memory_mb: float | None
    supporting_run_ids: list[str]
    rationale: str


class DryRunCandidate(BaseModel):
    candidate_id: str
    description: str
    estimated_measured_seconds: float
    """repeats * (warmup + steady + cooldown) seconds -- excludes backend
    startup time, which varies by model/hardware and is not predictable
    before running, so it is never included in this estimate."""


class DryRunPlan(BaseModel):
    candidate_count: int
    rejected_count: int
    repeats: int
    estimated_total_measured_seconds: float
    candidates: list[DryRunCandidate]
    rejections: list[CandidateRejection]


class OptimizerReport(BaseModel):
    run_started_at: str
    constraints: OptimizerConstraints
    results: list[CandidateResult]
    rejections: list[CandidateRejection]
    constraint_checks: list[ConstraintCheck]
    ranked_feasible: list[RankedCandidate]
    pareto_frontier: list[ParetoPoint]
    quality_gate: QualityGateReport | None = None
    """None when no `quality` section was configured for this run -- stated
    explicitly as "not configured", never implied to mean "quality passed"."""
    recommendation: OptimizationRecommendation | None
    no_feasible_explanation: str | None
    """Set only when recommendation is None -- a per-candidate explanation of
    which constraint(s) it missed and by how much, per Day 14 requirement 10.
    Never left blank when there is no recommendation."""
    search_scope_caveat: str
