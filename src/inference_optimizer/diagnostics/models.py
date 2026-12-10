"""Typed schemas for Day 13's rule-based bottleneck diagnostic engine.

RunEvidence is the flattened, source-agnostic measurement unit every rule
operates on. It is built (see evidence.py) from already-completed artifacts
of earlier days -- a baseline/quantization BaselineReport, one row of a
LoadTestReport's closed-loop sweep, one BatchingComparisonRow, or one
ContextLengthComparisonRow -- plus, where a Day 8 resource_profile exists for
that run, aggregated CPU/GPU numbers read directly from its
`*_resource_samples.csv` (the report JSON itself only stores the profiler's
own sampling overhead, not usage aggregates -- see profiler/models.py).
Every field is either a real measured value or None; nothing here is
estimated beyond what the originating report itself already estimates
(e.g. ContextLengthComparisonRow.decode_fraction).

Diagnosis is one rule's verdict for one category. `status` is always one of
detected/not_detected/inconclusive -- "not_detected" is a real conclusion
("the signal was looked for and is absent"), distinct from "inconclusive"
("there isn't enough evidence to say either way"), per CLAUDE.md's hard rule
against fabricating a result that can't be measured. `confidence` is only
meaningful when status == "detected": it reflects how many independent
signals corroborated the diagnosis, never utilization/magnitude alone (see
rules.py's module docstring for the project's evidence-strength policy).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

SourceType = Literal["baseline", "load_test", "batching", "context_length", "quantization"]

Category = Literal[
    "memory_capacity_pressure",
    "gpu_compute_saturation",
    "cpu_bound_processing",
    "prefill_heavy_workload",
    "decode_heavy_workload",
    "excessive_queueing",
    "low_batching_efficiency",
    "throughput_saturation",
    "network_client_overhead",
]

Status = Literal["detected", "not_detected", "inconclusive"]
Confidence = Literal["strong", "moderate", "weak"]


class ResourceStats(BaseModel):
    """Aggregated from a run's Day 8 `*_resource_samples.csv`, when one
    exists for that run. None fields mean that column had no numeric samples
    (e.g. no GPU detected), never a guessed value."""

    sample_count: int
    system_cpu_percent_mean: float | None = None
    process_cpu_percent_mean: float | None = None
    gpu_utilization_percent_mean: float | None = None
    gpu_memory_used_mb_max: float | None = None
    process_rss_mb_max: float | None = None


class RunEvidence(BaseModel):
    run_id: str
    source_type: SourceType
    source_path: str
    group_key: str
    """Groups rows that belong to the same multi-point experiment sweep
    (e.g. one batching experiment's concurrency levels, or all load_test
    closed-loop levels) so rules that need a trend across points -- queueing,
    batching efficiency, saturation -- can find their sibling rows."""
    backend_type: str | None = None
    concurrency: int | None = None

    ttft_ms_p50: float | None = None
    tpot_ms_p50: float | None = None
    latency_ms_p50: float | None = None
    latency_ms_p95: float | None = None
    throughput_tokens_per_second_p50: float | None = None
    achieved_throughput_requests_per_second: float | None = None
    failure_rate: float | None = None
    empty_output_responses: int | None = None
    queue_wait_ms_p95: float | None = None

    decode_fraction: float | None = None
    estimated_prefill_ms: float | None = None
    estimated_decode_total_ms: float | None = None

    gpu_vram_total_mb: float | None = None
    system_ram_total_gb: float | None = None

    resource_stats: ResourceStats | None = None

    saturation_observed: bool | None = None
    saturation_detail: str | None = None


class EvidenceRef(BaseModel):
    """One cited data point backing a Diagnosis -- always traceable to a
    specific run and the file it came from, never a bare number."""

    run_id: str
    source_path: str
    metric: str
    value: float | int | bool | str | None


class Diagnosis(BaseModel):
    category: Category
    rule_id: str
    status: Status
    confidence: Confidence | None = None
    summary: str
    evidence: list[EvidenceRef]
    supporting_run_ids: list[str]
    recommended_experiments: list[str]


class DiagnosticReport(BaseModel):
    generated_at: str
    results_dir: str
    evidence_run_count: int
    evidence_sources: list[str]
    """One line per RunEvidence loaded: "<source_type>:<run_id>" -- shows
    exactly what evidence the engine had available, even for categories that
    came back inconclusive."""
    diagnoses: list[Diagnosis]
