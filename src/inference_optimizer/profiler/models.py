"""Typed schemas for Day 8 resource profiling: one ResourceSample per tick
(monotonic + wall timestamps, process-specific metrics, and device-wide GPU
metrics kept in clearly separate fields so the two are never confused -- the
same distinction baseline/resources.py and hardware/detector.py already make
for GPU memory), and a ProfilerReport wrapping a full background-sampling
session with its own measured overhead.
"""

from __future__ import annotations

from pydantic import BaseModel


class ResourceSample(BaseModel):
    monotonic_seconds: float
    """time.monotonic() at sample time -- never wall-clock, so interval math
    can't be corrupted by a system clock adjustment mid-run."""
    wall_time_utc: str
    system_cpu_percent: float | None
    system_ram_used_mb: float | None
    system_ram_available_mb: float | None
    process_cpu_percent: float | None
    process_rss_mb: float | None
    gpu_available: bool
    """Whether an NVIDIA GPU was detected via pynvml. All gpu_* fields below
    are device-wide (whole-device) metrics, not attributed to this process --
    same caveat as baseline/resources.py's memory sampling and
    docs/baseline.md's pynvml note."""
    gpu_utilization_percent: float | None
    gpu_memory_used_mb: float | None
    gpu_memory_total_mb: float | None
    gpu_power_watts: float | None
    sample_duration_ms: float
    """How long this one sample took to collect -- the profiler's own
    overhead, not a measurement of the thing being profiled."""


class OverheadSummary(BaseModel):
    sample_count: int
    mean_sample_duration_ms: float | None
    max_sample_duration_ms: float | None
    configured_interval_seconds: float
    overhead_ratio: float | None
    """mean_sample_duration_ms / (configured_interval_seconds * 1000) -- the
    fraction of each sampling interval actually spent collecting the sample.
    None when sample_count is 0. This measures the profiler's own per-sample
    cost, not the slowdown it inflicts on inference requests -- isolating
    that would require a second, un-profiled run to compare against, which
    this report never fabricates."""


class ProfilerReport(BaseModel):
    run_id: str
    started_at: str
    stopped_at: str | None
    interval_seconds: float
    samples: list[ResourceSample]
    overhead: OverheadSummary
    peak_gpu_memory_used_mb: float | None
    peak_process_rss_mb: float | None
