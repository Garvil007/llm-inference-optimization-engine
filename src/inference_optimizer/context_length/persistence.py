"""Persists Day 12 context-length matrix results: the full report as JSON
(raw per-experiment data, for reproducibility) and the comparison table as
CSV (for the plots in plots.py and for ad hoc analysis).
"""

from __future__ import annotations

import csv
from pathlib import Path

from inference_optimizer.context_length.models import (
    ContextLengthComparisonRow,
    ContextLengthMatrixReport,
)

_CSV_FIELDNAMES = [
    "experiment_id",
    "input_length_target",
    "measured_input_tokens",
    "ttft_ms_p50",
    "tpot_ms_p50",
    "estimated_prefill_ms",
    "estimated_decode_total_ms",
    "decode_fraction",
    "sequential_latency_ms_p50",
    "sequential_failure_rate",
    "concurrency",
    "throughput_requests_per_second",
    "throughput_failure_rate",
    "peak_process_rss_mb",
    "peak_gpu_memory_used_mb",
]


def write_comparison_csv(rows: list[ContextLengthComparisonRow], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: getattr(row, field) for field in _CSV_FIELDNAMES})
    return path


def write_report_json(report: ContextLengthMatrixReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return path
