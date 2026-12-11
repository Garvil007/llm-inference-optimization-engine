"""Writes an OptimizerReport to JSON. Mirrors diagnostics/persistence.py and
batching/persistence.py's write_report_json pattern.
"""

from __future__ import annotations

from pathlib import Path

from inference_optimizer.optimizer.models import OptimizerReport


def write_report_json(report: OptimizerReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return path
