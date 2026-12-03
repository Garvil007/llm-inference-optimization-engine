"""Writes a LoadTestReport's raw per-request outcomes (JSONL, one line per
request across every closed/open-loop run) and the full report (JSON) to
disk, mirroring baseline/runner.py's raw-observations-plus-aggregate
persistence convention (Day 6) so later tooling can re-aggregate without
re-running the load test.
"""

from __future__ import annotations

import json
from pathlib import Path

from inference_optimizer.loadtest.models import LoadTestReport


def write_report_json(report: LoadTestReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return path


def write_outcomes_jsonl(report: LoadTestReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for closed_result in report.closed_loop_results:
            for outcome in closed_result.outcomes:
                record: dict[str, object] = {
                    "mode": "closed_loop",
                    "concurrency": closed_result.concurrency,
                }
                record.update(outcome.model_dump())
                handle.write(json.dumps(record) + "\n")
        for open_result in report.open_loop_results:
            for outcome in open_result.outcomes:
                open_record: dict[str, object] = {
                    "mode": "open_loop",
                    "target_arrival_rate_per_second": open_result.target_arrival_rate_per_second,
                }
                open_record.update(outcome.model_dump())
                handle.write(json.dumps(open_record) + "\n")
    return path
