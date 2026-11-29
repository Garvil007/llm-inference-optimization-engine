"""Day 8 hardware-level resource profiling: background CPU/RAM/process/GPU
sampling at a configurable interval, CSV (+ optional Parquet) persistence, and
a Plotly time-series visualization. Device-wide GPU metrics are always kept
distinct from process-specific CPU/memory metrics -- see profiler/models.py.
See docs/profiling.md.
"""

from inference_optimizer.profiler.background import BackgroundProfiler
from inference_optimizer.profiler.models import OverheadSummary, ProfilerReport, ResourceSample
from inference_optimizer.profiler.sampler import sample_resources
from inference_optimizer.profiler.storage import write_csv, write_parquet

__all__ = [
    "BackgroundProfiler",
    "ProfilerReport",
    "ResourceSample",
    "OverheadSummary",
    "sample_resources",
    "write_csv",
    "write_parquet",
]
