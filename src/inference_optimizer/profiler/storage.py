"""Persists a ProfilerReport's time-series samples to CSV (always available,
stdlib only) and, when pyarrow is installed, to Parquet too. write_parquet is
a genuine optional extra, not a silent fallback masquerading as success -- it
logs and returns None rather than raising when pyarrow is missing.
"""

from __future__ import annotations

import csv
from pathlib import Path

from inference_optimizer.logging import get_logger
from inference_optimizer.profiler.models import ProfilerReport

logger = get_logger(__name__)

_FIELDNAMES = [
    "monotonic_seconds",
    "wall_time_utc",
    "system_cpu_percent",
    "system_ram_used_mb",
    "system_ram_available_mb",
    "process_cpu_percent",
    "process_rss_mb",
    "gpu_available",
    "gpu_utilization_percent",
    "gpu_memory_used_mb",
    "gpu_memory_total_mb",
    "gpu_power_watts",
    "sample_duration_ms",
]


def write_csv(report: ProfilerReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_FIELDNAMES)
        writer.writeheader()
        for sample in report.samples:
            writer.writerow({field: getattr(sample, field) for field in _FIELDNAMES})
    return path


def write_parquet(report: ProfilerReport, path: Path) -> Path | None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        logger.info("profiler_parquet_skipped_pyarrow_not_installed")
        return None

    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {
        field: [getattr(sample, field) for sample in report.samples] for field in _FIELDNAMES
    }
    table = pa.table(columns)
    pq.write_table(table, path)
    return path
