"""Typed schemas for Day 9's quantization benchmarking framework.

A QuantizationExperimentSpec names one point in the configuration matrix: a
model config + backend pairing with a human-readable precision label and the
quantization *format family* it belongs to. format_family matters because
GGUF (llama.cpp) and vLLM's own quantization backends (AWQ/GPTQ/bitsandbytes)
are not the same numerics or the same file format -- "INT4" in one is not
directly comparable to "Q4_K_M" in the other, see quantization/matrix.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from inference_optimizer.baseline.models import BaselineReport


class QuantizationExperimentSpec(BaseModel):
    id: str
    model_config_path: Path
    backend_type: Literal["llama-cpp", "vllm"]
    precision_label: str
    """Human-readable precision/quant name, e.g. "Q4_K_M", "Q8_0", "FP16",
    "INT8", "INT4". Not assumed equivalent across format_family values."""
    format_family: Literal["gguf", "vllm_native"]
    """"gguf" = llama.cpp's block quantization formats (Q4_K_M, Q8_0, ...).
    "vllm_native" = vLLM's own precision/quantization path (plain FP16/BF16,
    or AWQ/GPTQ/bitsandbytes INT8/INT4) -- a structurally different code path,
    never assumed interchangeable with GGUF just because the bit width matches."""
    description: str


class QuantizationExperimentResult(BaseModel):
    spec: QuantizationExperimentSpec
    status: Literal["completed", "unavailable", "skipped_unsupported"]
    baseline_report: BaselineReport | None = None
    unavailable_reason: str | None = None


class QuantizationComparisonRow(BaseModel):
    """One row of the comparison table -- only ever built from a completed
    QuantizationExperimentResult's real measured BaselineReport, never
    fabricated for an unavailable/skipped experiment."""

    experiment_id: str
    precision_label: str
    backend_type: str
    format_family: str
    model_name: str
    peak_process_rss_mb: float | None
    peak_gpu_memory_used_mb: float | None
    ttft_ms_p50: float | None
    tpot_ms_p50: float | None
    latency_ms_p95: float | None
    throughput_tps_p50: float | None
    confounded_by_backend: bool
    """True when this row is being compared against at least one other
    completed row that used a different backend_type -- any difference then
    can't be attributed to quantization alone, see quantization/comparison.py."""


class QuantizationMatrixReport(BaseModel):
    run_started_at: str
    results: list[QuantizationExperimentResult]
    comparison_rows: list[QuantizationComparisonRow]
    confounded_by_backend: bool
    """True iff comparison_rows spans more than one backend_type -- set once
    for the whole report, matching each row's own confounded_by_backend flag."""
    unsupported_notes: list[str]
    """Human-readable explanations for every unavailable/skipped_unsupported
    experiment -- never silently dropped from the report."""
