"""Typed schemas for Day 11's batching benchmarking framework.

A BatchingExperimentSpec names one point in the batching configuration
matrix: a model + backend pairing plus the backend-specific batching knobs to
launch it with (see backends/models.py's LlamaCppBatchingConfig/
VLLMBatchingConfig -- not assumed to have equivalent semantics across
backends, per CLAUDE.md's hard rule against fabricating equivalence).

Each experiment measures two distinct things, never conflated:
- low_concurrency_summary: single-request-at-a-time latency (TTFT/TPOT/
  end-to-end), driven directly against the backend (no concurrency at all).
- saturation_results: one ClosedLoopRunResult per configured concurrency
  level, driven over real HTTP against the same running server instance,
  reusing Day 10's loadtest engine -- this is where throughput-under-load and
  p95 latency actually come from.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from inference_optimizer.backends.models import LlamaCppBatchingConfig, VLLMBatchingConfig
from inference_optimizer.benchmark.models import BenchmarkSummary
from inference_optimizer.loadtest.models import ClosedLoopRunResult
from inference_optimizer.profiler.models import OverheadSummary


class BatchingExperimentSpec(BaseModel):
    id: str
    model_config_path: Path
    backend_type: Literal["llama-cpp", "vllm"]
    description: str
    llama_cpp_batching: LlamaCppBatchingConfig | None = None
    vllm_batching: VLLMBatchingConfig | None = None


class BatchingValidationField(BaseModel):
    field: str
    expected: str
    observed: str | None
    matched: bool


class BatchingValidation(BaseModel):
    """Whether the configured batching parameters are actually confirmed to
    have reached the running server, built only from real evidence (the
    server's own startup log, see validation.py) -- never assumed true just
    because the launch command included the flag."""

    backend_type: Literal["llama-cpp", "vllm"]
    checked: bool
    """False when no confirmation method exists for this backend/field combo
    on this machine (e.g. vLLM is untestable here, and llama.cpp's server
    build does not log thread-count settings at all -- see validation.py).
    Not the same as a failed check: a field that can't be checked is reported
    as such, never silently marked matched=True."""
    fields: list[BatchingValidationField]
    detail: str


class ResourceProfileArtifacts(BaseModel):
    csv_path: str
    parquet_path: str | None
    plot_path: str | None
    overhead: OverheadSummary


class BatchingExperimentResult(BaseModel):
    spec: BatchingExperimentSpec
    status: Literal["completed", "unavailable"]
    unavailable_reason: str | None = None
    validation: BatchingValidation | None = None
    low_concurrency_summary: BenchmarkSummary | None = None
    saturation_results: list[ClosedLoopRunResult] = []
    saturation_unavailable_reason: str | None = None
    """Set when the backend started and low-concurrency measurement
    completed, but the saturation (concurrency sweep) phase itself failed
    (e.g. a connection error under load) -- low_concurrency_summary is kept
    rather than discarded just because saturation couldn't run."""
    peak_process_rss_mb: float | None = None
    peak_gpu_memory_used_mb: float | None = None
    resource_profile: ResourceProfileArtifacts | None = None


class BatchingComparisonRow(BaseModel):
    """One row per (experiment, concurrency level) -- never fabricated for an
    unavailable experiment or a concurrency level that produced zero
    successful requests."""

    experiment_id: str
    backend_type: str
    params_label: str
    concurrency: int
    achieved_throughput_requests_per_second: float
    latency_ms_p95: float | None
    ttft_ms_p50: float | None
    tpot_ms_p50: float | None
    failure_rate: float
    empty_output_responses: int
    meets_latency_constraint: bool
    peak_process_rss_mb: float | None
    peak_gpu_memory_used_mb: float | None


class BestConfigFinding(BaseModel):
    experiment_id: str
    concurrency: int
    params_label: str
    achieved_throughput_requests_per_second: float
    latency_ms_p95: float | None
    rationale: str
    scope_caveat: str
    """Explicit statement that this result is scoped to this hardware,
    model, and workload only -- never generalized, per the Day 11 brief."""


class BatchingMatrixReport(BaseModel):
    run_started_at: str
    p95_latency_constraint_ms: float
    results: list[BatchingExperimentResult]
    comparison_rows: list[BatchingComparisonRow]
    best_config: BestConfigFinding | None
    """None when no (experiment, concurrency) pair met the constraint with
    zero request failures -- reported as-is, never relaxed to produce a
    result."""
    unsupported_notes: list[str]
