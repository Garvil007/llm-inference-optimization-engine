"""Writes a DiagnosticReport to JSON, same pattern as every other day's
`write_report_json` (see batching/persistence.py, context_length/persistence.py).
"""

from __future__ import annotations

import json
from pathlib import Path

from inference_optimizer.diagnostics.models import DiagnosticReport


def write_report_json(report: DiagnosticReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
    return path
