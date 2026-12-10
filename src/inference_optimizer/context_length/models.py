"""Typed schemas for Day 12's context-length / KV-cache benchmarking framework.

A ContextLengthExperimentSpec names one point in the matrix: a model/backend
pairing, an input-length target, and (optionally) the llama.cpp cache knobs
and prompt_mode used to build its prompt(s). `prompt_mode` is what makes the
"true KV-cache reuse vs. simply sending repeated prompts" distinction
mechanical rather than just a prose claim:

- "unique_per_request": every request (warmup and measured) gets a distinct
  prompt with no shared prefix -- a cache can never hit here; this is the
  no-reuse-possible baseline.
- "repeated_identical": every request sends the exact same prompt text --
  with caching enabled this hits llama.cpp's own cache on every repeat after
  the first; with caching disabled it cannot, even though the text is
  identical. Comparing these two isolates "does caching help" from "is the
  text the same".
- "shared_prefix_unique_suffix": requests share a long common prefix but end
  in distinct suffixes -- never byte-identical, so this specifically tests
  real prefix-level KV-cache reuse (llama.cpp's longest-token-prefix state
  reload), not whole-prompt literal caching.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from inference_optimizer.backends.models import LlamaCppCacheConfig
from inference_optimizer.baseline.models import MemorySample
from inference_optimizer.benchmark.models import BenchmarkSummary
from inference_optimizer.loadtest.models import ClosedLoopRunResult
from inference_optimizer.profiler.models import OverheadSummary

PromptMode = Literal["unique_per_request", "repeated_identical", "shared_prefix_unique_suffix"]


class ContextLengthExperimentSpec(BaseModel):
    id: str
    model_config_path: Path
    backend_type: Literal["llama-cpp", "vllm"]
    description: str
    input_length_target: int
    """Approximate requested input token count -- the real count actually
    sent is recorded separately as PromptLengthDetail.measured_tokens, same
    measured-vs-target discipline as workload/models.py's PromptRecord."""
    output_target_tokens: int = 64
    prompt_mode: PromptMode = "unique_per_request"
    llama_cpp_cache: LlamaCppCacheConfig | None = None
    compare_against: str | None = None
    """Id of another experiment in the same matrix this one should be
    compared against for a cache-effect finding (see findings.py) -- e.g. a
    cache_enabled experiment naming its cache_disabled twin at the same
    input_length_target. None for experiments that are not part of a
    cache-effect comparison pair."""


class PromptLengthDetail(BaseModel):
    target_tokens: int
    measured_tokens: int
    """Real tokenizer count of the prompt(s) actually sent -- for
    shared_prefix_unique_suffix mode, the first request's full prompt
    (prefix + its suffix)."""
    shared_prefix_tokens: int | None = None
    """Only set for shared_prefix_unique_suffix mode: tokenizer count of the
    shared prefix alone, so the cache-eligible fraction of the prompt is
    explicit."""


class SequentialRequestRecord(BaseModel):
    """One request from the sequential (concurrency = 1) phase, kept at
    per-request granularity (not just aggregated into BenchmarkSummary) so a
    cache's effect across repeats -- e.g. TTFT dropping after request 0 -- is
    directly visible, which an aggregate alone would hide."""

    request_index: int
    is_warmup: bool
    success: bool
    ttft_ms: float | None
    tpot_ms: float | None
    latency_ms: float
    output_token_count: int | None


class ResourceProfileArtifacts(BaseModel):
    csv_path: str
    parquet_path: str | None
    plot_path: str | None
    overhead: OverheadSummary


class ContextLengthExperimentResult(BaseModel):
    spec: ContextLengthExperimentSpec
    status: Literal["completed", "unavailable"]
    unavailable_reason: str | None = None
    prompt_detail: PromptLengthDetail | None = None
    sequential_summary: BenchmarkSummary | None = None
    sequential_requests: list[SequentialRequestRecord] = []
    throughput_result: ClosedLoopRunResult | None = None
    throughput_unavailable_reason: str | None = None
    memory_before: MemorySample | None = None
    memory_after: MemorySample | None = None
    peak_process_rss_mb: float | None = None
    peak_gpu_memory_used_mb: float | None = None
    """Device-wide GPU memory peak over the whole experiment, from Day 8's
    BackgroundProfiler -- not this process's own allocation; see
    docs/profiling.md's measurement-limitations section. On this project's
    CPU-only llama.cpp deployment (see CLAUDE.md), expect this to reflect
    whatever else is using the GPU, not the model itself."""
    resource_profile: ResourceProfileArtifacts | None = None


class ContextLengthComparisonRow(BaseModel):
    """One row per completed experiment -- never fabricated for an
    unavailable experiment or a phase that produced zero successful
    requests."""

    experiment_id: str
    input_length_target: int
    measured_input_tokens: int | None
    ttft_ms_p50: float | None
    tpot_ms_p50: float | None
    estimated_prefill_ms: float | None
    """== ttft_ms_p50: time to first token is dominated by prompt
    processing (prefill) plus one decode step; see findings.py's narrative
    for the caveat that this is an estimate, not a profiler-measured
    phase-level split (this project has no instrumentation inside llama.cpp
    itself to separate prefill from the first decode step)."""
    estimated_decode_total_ms: float | None
    """== tpot_ms_p50 * (output_target_tokens - 1): estimated total time
    spent generating tokens 2..N of the output, excluding the first."""
    decode_fraction: float | None
    """estimated_decode_total_ms / (estimated_prefill_ms + estimated_decode_total_ms)."""
    sequential_latency_ms_p50: float | None
    sequential_failure_rate: float | None
    concurrency: int | None
    throughput_requests_per_second: float | None
    throughput_failure_rate: float | None
    peak_process_rss_mb: float | None
    peak_gpu_memory_used_mb: float | None


class CacheEffectFinding(BaseModel):
    """Compares a cache/prefix-reuse experiment against its named baseline
    (ContextLengthExperimentSpec.compare_against), using each experiment's
    own BenchmarkSummary -- never claims a cache effect from a single
    experiment in isolation."""

    experiment_id: str
    baseline_experiment_id: str
    experiment_prompt_mode: PromptMode
    baseline_prompt_mode: PromptMode
    experiment_ttft_ms_mean: float | None
    baseline_ttft_ms_mean: float | None
    speedup_ratio: float | None
    """baseline_ttft_ms_mean / experiment_ttft_ms_mean; None if either is
    unavailable or zero."""
    first_vs_rest_note: str
    """Human-readable comparison of the experiment's own first measured
    request's TTFT against the mean of the rest, from sequential_requests --
    shows the within-experiment cache-warms-up signature directly."""


class ContextLengthMatrixReport(BaseModel):
    run_started_at: str
    results: list[ContextLengthExperimentResult]
    comparison_rows: list[ContextLengthComparisonRow]
    cache_effect_findings: list[CacheEffectFinding]
    unsupported_notes: list[str]
