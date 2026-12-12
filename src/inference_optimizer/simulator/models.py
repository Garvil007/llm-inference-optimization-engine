"""Typed schemas for Day 15's realistic LLM serving workload simulator.

Reuses Day 5's `workload.models.Category` for request categories rather than
inventing a parallel taxonomy: "short chat" maps to "short_qa", "coding" to
"code_generation", "long-context analysis" to "long_context_qa" (see
docs/simulator.md for the explicit mapping). A TrafficTrace is built once
(trace_builder.py), from a seed, independent of any backend -- the same
trace is then replayed verbatim against every config in
SimulatorConfig.configs_to_compare, which is what makes the comparison
"under identical traffic traces" rather than merely similar ones.

Every schema and report produced here that could be confused with real
traffic carries an explicit synthetic-data caveat (see SimulatorComparisonReport
.synthetic_data_caveat) per the hard rule: never label this a real user
trace unless it actually came from an authorized production capture.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from inference_optimizer.backends.models import LlamaCppBatchingConfig, LlamaCppCacheConfig
from inference_optimizer.loadtest.models import RunSummary
from inference_optimizer.workload.models import Category

SimulatorMode = Literal["open_loop", "closed_loop"]
DurationMode = Literal["short", "long"]


class BurstConfig(BaseModel):
    enabled: bool = False
    interval_seconds: float = 30.0
    """Period between the start of one burst window and the next."""
    duration_seconds: float = 5.0
    """How long each burst window lasts -- must be <= interval_seconds."""
    rate_multiplier: float = 4.0
    """Arrival rate during a burst window = base rate * rate_multiplier."""


class ScheduledRequest(BaseModel):
    """One entry in a TrafficTrace -- fully determined ahead of time from the
    trace's seed, never regenerated during replay."""

    request_id: str
    request_index: int
    scheduled_offset_seconds: float
    category: Category
    prompt: str
    output_target_tokens: int
    in_burst: bool


class TrafficTrace(BaseModel):
    seed: int
    mode: SimulatorMode
    warmup_seconds: float
    steady_seconds: float
    cooldown_seconds: float
    arrival_rate_per_second: float | None
    """None when mode="closed_loop" (arrivals are not rate-scheduled there)."""
    concurrency: int | None
    """None when mode="open_loop"."""
    category_mixture: dict[Category, float]
    burst: BurstConfig | None
    scheduled_requests: list[ScheduledRequest]


class SimulatorRequestOutcome(BaseModel):
    """Full per-request metric record (Day 15 requirement 8): every field
    loadtest's RequestOutcome already measures, plus the request_id and
    category this simulator adds."""

    request_id: str
    category: Category
    in_burst: bool
    client_id: int
    phase: str
    success: bool
    status_code: int | None
    error: str | None
    ttft_ms: float | None
    latency_ms: float
    tpot_ms: float | None
    output_tokens_per_second: float | None
    queue_wait_ms: float | None


class ComparisonConfigSpec(BaseModel):
    label: str
    model_config_path: Path
    backend_type: Literal["llama-cpp", "vllm"]
    llama_cpp_batching: LlamaCppBatchingConfig | None = None
    llama_cpp_cache: LlamaCppCacheConfig | None = None


class SimulatorRunResult(BaseModel):
    label: str
    status: Literal["completed", "unavailable"]
    unavailable_reason: str | None = None
    outcomes: list[SimulatorRequestOutcome] = []
    summary: RunSummary | None = None
    offered_requests_per_second: float | None = None
    """measured_requests (all steady-phase attempts, success or not) /
    steady_seconds -- what the simulator tried to send. Contrast with
    summary.achieved_throughput_requests_per_second, which counts only
    successful requests (Day 15 requirement 9)."""
    peak_process_rss_mb: float | None = None
    peak_gpu_memory_used_mb: float | None = None


class ComparisonRow(BaseModel):
    label: str
    status: Literal["completed", "unavailable"]
    offered_requests_per_second: float | None
    successful_requests_per_second: float | None
    ttft_ms_p50: float | None
    latency_ms_p95: float | None
    latency_ms_p99: float | None
    throughput_tokens_per_second_p50: float | None
    failure_rate: float | None
    empty_output_responses: int | None
    peak_process_rss_mb: float | None
    peak_gpu_memory_used_mb: float | None


class SimulatorComparisonReport(BaseModel):
    run_started_at: str
    trace_seed: int
    trace_mode: SimulatorMode
    trace_request_count: int
    duration_mode: DurationMode
    results: list[SimulatorRunResult]
    comparison_rows: list[ComparisonRow]
    synthetic_data_caveat: str
    """Always present, always says this is a synthetic trace, never real
    user/production traffic, per the Day 15 hard rule."""
    real_vs_synthetic_caveat: str
    """Explains concretely where this simulator's traffic differs from real
    production traffic (Day 15's explicit requirement) -- not just a
    disclaimer but named gaps."""
