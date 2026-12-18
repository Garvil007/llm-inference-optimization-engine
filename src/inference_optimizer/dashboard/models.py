"""Typed view models the dashboard renders. Every optional field means
exactly "not available in the underlying result file" -- the UI layer
renders that as the literal string "N/A", never a fabricated 0 or guess.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

ExperimentKind = Literal[
    "baseline", "optimizer", "quantization", "load_test", "simulator", "eval", "reliability"
]


class KPISet(BaseModel):
    """Headline numbers for one selected experiment (brief item 3)."""

    throughput_tps: float | None = None
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    latency_p95_ms: float | None = None
    failure_rate: float | None = None


class LatencyDistribution(BaseModel):
    """Raw per-request samples for histogram plots (brief item 4). Empty
    lists mean no raw per-request data was available (only aggregates) --
    the UI shows "N/A: no per-request data in this result" rather than an
    empty chart with no explanation."""

    ttft_ms: list[float] = []
    latency_ms: list[float] = []
    tpot_ms: list[float] = []


class LatencyThroughputPoint(BaseModel):
    """One point for the latency-vs-throughput plot (brief item 5)."""

    label: str
    concurrency: int | None = None
    throughput_tps: float | None = None
    latency_p95_ms: float | None = None
    failure_rate: float | None = None


class QuantizationRow(BaseModel):
    """One row of Day 9's quantization comparison (brief item 6)."""

    experiment_id: str
    precision_label: str
    backend_type: str
    format_family: str
    peak_process_rss_mb: float | None = None
    peak_gpu_memory_used_mb: float | None = None
    ttft_ms_p50: float | None = None
    tpot_ms_p50: float | None = None
    latency_ms_p95: float | None = None
    throughput_tps_p50: float | None = None
    confounded_by_backend: bool = False


class ResourceSample(BaseModel):
    """One Day 8 profiler sample for resource utilization charts (brief
    item 7)."""

    elapsed_seconds: float
    cpu_percent: float | None = None
    process_rss_mb: float | None = None
    gpu_utilization_percent: float | None = None
    gpu_memory_used_mb: float | None = None


class QualityPerformancePoint(BaseModel):
    """One point for the quality-vs-performance plot (brief item 8):
    pairs a Day 16/17 eval task score with a throughput number measured
    for that same quantization/model choice. `quality_score` and
    `throughput_tps` are independently optional -- a point missing either
    is still returned (never dropped silently) so the UI can plot what it
    has and label what it doesn't."""

    label: str
    task_type: str | None = None
    quality_score: float | None = None
    throughput_tps: float | None = None


class ParetoPoint(BaseModel):
    """One candidate from Day 14's Pareto frontier (brief item 9) -- the
    frontier itself is read directly from `optimizer_report.json`, never
    recomputed here."""

    candidate_id: str
    throughput_tps: float | None = None
    latency_p95_ms: float | None = None
    peak_memory_mb: float | None = None
    on_frontier: bool = False
    feasible: bool = False


class ExportableArtifact(BaseModel):
    """A file the dashboard can offer for download (brief item 10) --
    always an already-existing file on disk, never generated on the fly
    with new content."""

    label: str
    path: Path
    media_type: str
