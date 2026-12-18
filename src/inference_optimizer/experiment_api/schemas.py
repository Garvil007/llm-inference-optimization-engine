"""Typed request/response schemas for Day 23's experiment management API.

`regression` is deliberately excluded from `ExperimentType`: it compares two
already-completed baseline reports rather than starting a new benchmark run
(it takes two report paths, not a config), so it doesn't fit the "start an
experiment" model below. The compare endpoint covers that use case for any
two completed experiments instead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

ExperimentType = Literal[
    "baseline",
    "quantization",
    "load_test",
    "batching",
    "context_length",
    "simulator",
    "evaluation",
    "reliability",
    "optimizer",
]

ExperimentStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


class ModelInfo(BaseModel):
    name: str
    config_path: Path
    backend_type_hint: Literal["llama-cpp", "vllm"]
    quantization: str
    context_limit: int


class BackendInfo(BaseModel):
    name: Literal["llama-cpp", "vllm"]
    available: bool
    unavailable_reason: str | None = None


class ExperimentConfigInfo(BaseModel):
    experiment_type: ExperimentType
    config_path: Path
    gpu_exclusive_default: bool


class StartExperimentRequest(BaseModel):
    experiment_type: ExperimentType
    config_path: Path
    label: str | None = None
    gpu_exclusive: bool | None = None
    """None uses the experiment type's default (see security.py). Set
    explicitly to override -- the brief's "unless intentionally configured"
    escape hatch."""


class ExperimentRecord(BaseModel):
    experiment_id: str
    experiment_type: ExperimentType
    config_path: Path
    label: str
    status: ExperimentStatus
    gpu_exclusive: bool
    command: list[str]
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    pid: int | None = None
    exit_code: int | None = None
    error: str | None = None
    report_path: Path | None = None


class MetricsResponse(BaseModel):
    experiment_id: str
    experiment_type: ExperimentType
    available: bool
    reason: str | None = None
    metrics: dict[str, object] = {}


class CompareRequest(BaseModel):
    experiment_id_a: str
    experiment_id_b: str


class CompareResponse(BaseModel):
    experiment_id_a: str
    experiment_id_b: str
    compatible: bool
    reason: str
    metrics_a: dict[str, object] = {}
    metrics_b: dict[str, object] = {}
    diff: dict[str, float | None] = {}


class RecommendedConfigResponse(BaseModel):
    available: bool
    reason: str | None = None
    candidate_id: str | None = None
    config_summary: dict[str, object] = {}
    successful_output_tokens_per_second: float | None = None
    latency_ms_p95: float | None = None
    peak_memory_mb: float | None = None
    rationale: str | None = None
    source_report_path: Path | None = None
