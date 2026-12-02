"""Builds the Day 9 quantization comparison table from completed experiment
results only -- an unavailable/skipped experiment contributes a note (see
runner.py) but never a row with fabricated numbers.

confounded_by_backend is computed once the full set of completed rows is
known: if two rows being compared ran on different backend_type values
(e.g. llama-cpp GGUF vs. vLLM native), any difference between them can't be
attributed to quantization format alone -- per the brief, this must be
marked explicitly, not silently presented as an apples-to-apples result.
"""

from __future__ import annotations

import csv
import statistics
from pathlib import Path

from inference_optimizer.baseline.models import BaselineReport
from inference_optimizer.quantization.models import (
    QuantizationComparisonRow,
    QuantizationExperimentResult,
)

_CSV_FIELDNAMES = [
    "experiment_id",
    "precision_label",
    "backend_type",
    "format_family",
    "model_name",
    "peak_process_rss_mb",
    "peak_gpu_memory_used_mb",
    "ttft_ms_p50",
    "tpot_ms_p50",
    "latency_ms_p95",
    "throughput_tps_p50",
    "confounded_by_backend",
]


def build_comparison_rows(
    results: list[QuantizationExperimentResult],
) -> list[QuantizationComparisonRow]:
    completed = [result for result in results if result.status == "completed"]
    backend_types = {result.spec.backend_type for result in completed}
    confounded = len(backend_types) > 1

    rows: list[QuantizationComparisonRow] = []
    for result in completed:
        report = result.baseline_report
        assert report is not None  # guaranteed by status == "completed"

        peak_process_rss_mb: float | None = None
        peak_gpu_memory_used_mb: float | None = None
        if report.resource_profile is not None:
            # Resource profile is run-level, not repeat-level -- see profiler/.
            peak_process_rss_mb = _peak(
                [repeat.memory_after.process_rss_mb for repeat in report.repeats]
            )
            peak_gpu_memory_used_mb = _peak(
                [repeat.memory_after.gpu_memory_used_mb for repeat in report.repeats]
            )

        rows.append(
            QuantizationComparisonRow(
                experiment_id=result.spec.id,
                precision_label=result.spec.precision_label,
                backend_type=result.spec.backend_type,
                format_family=result.spec.format_family,
                model_name=report.run_metadata.model_config_snapshot.name,
                peak_process_rss_mb=peak_process_rss_mb,
                peak_gpu_memory_used_mb=peak_gpu_memory_used_mb,
                ttft_ms_p50=_mean_across_repeats(report, "ttft_ms", "p50"),
                tpot_ms_p50=_mean_across_repeats(report, "tpot_ms", "p50"),
                latency_ms_p95=_mean_across_repeats(report, "latency_ms", "p95"),
                throughput_tps_p50=_mean_across_repeats(
                    report, "throughput_tokens_per_second", "p50"
                ),
                confounded_by_backend=confounded,
            )
        )
    return rows


def _mean_across_repeats(
    report: BaselineReport, summary_field: str, percentile: str
) -> float | None:
    """Averages one percentile of one metric across repeats (not just the last
    repeat) -- same repeat-to-repeat averaging idea as report/variability.py,
    so a single noisy repeat doesn't dominate the comparison table."""
    values = [
        value
        for repeat in report.repeats
        if (value := getattr(getattr(repeat.summary, summary_field), percentile)) is not None
    ]
    return statistics.fmean(values) if values else None


def _peak(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return max(present) if present else None


def write_comparison_csv(rows: list[QuantizationComparisonRow], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: getattr(row, field) for field in _CSV_FIELDNAMES})
    return path
