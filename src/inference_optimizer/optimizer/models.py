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


class ConstraintCheck(BaseModel):
    candidate_id: str
    satisfied: bool
    violations: list[ConstraintViolation]


class RankedCandidate(BaseModel):
    candidate_id: str
    rank: int
    successful_output_tokens_per_second: float
    supporting_run_ids: list[str]


class ParetoPoint(BaseModel):
    candidate_id: str
    successful_output_tokens_per_second: float
    latency_ms_p95: float | None
    peak_memory_mb: float | None
    """max(peak_process_rss_mb_max, peak_gpu_memory_used_mb_max) among
    whichever is available -- not a sum of the two, which would conflate
    distinct resources. None when neither was measured."""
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
    recommendation: OptimizationRecommendation | None
    no_feasible_explanation: str | None
    """Set only when recommendation is None -- a per-candidate explanation of
    which constraint(s) it missed and by how much, per Day 14 requirement 10.
    Never left blank when there is no recommendation."""
    search_scope_caveat: str
