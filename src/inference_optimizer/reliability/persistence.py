"""Writes a ReliabilitySuiteReport's full report (JSON) and per-attempt
outcomes (JSONL) to disk, mirroring loadtest/persistence.py's convention.
"""

from __future__ import annotations

import json
from pathlib import Path

from inference_optimizer.reliability.models import ReliabilitySuiteReport


def write_report_json(report: ReliabilitySuiteReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return path


def write_outcomes_jsonl(report: ReliabilitySuiteReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for scenario in report.scenarios:
            for attempt in scenario.attempts:
                record: dict[str, object] = {"scenario": scenario.scenario}
                record.update(attempt.model_dump())
                handle.write(json.dumps(record) + "\n")
    return path
