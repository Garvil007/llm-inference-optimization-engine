"""Writes a BatchingMatrixReport's full report (JSON, including each
experiment's low_concurrency_summary and saturation_results) to disk,
mirroring loadtest/persistence.py's convention so later tooling can
re-aggregate without re-running the matrix.
"""

from __future__ import annotations

from pathlib import Path

from inference_optimizer.batching.models import BatchingMatrixReport


def write_report_json(report: BatchingMatrixReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return path
