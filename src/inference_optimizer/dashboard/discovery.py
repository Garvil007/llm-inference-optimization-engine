"""Scans known result/report locations for experiments the dashboard's
selector (brief item 2) can list. There is no experiment database in this
project (see package docstring) -- this is a fixed registry of glob
patterns against `results/` and `reports/`, documented here rather than
hidden, so a missing directory or empty glob is expected, not an error.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel

from inference_optimizer.dashboard.models import ExperimentKind

_TIMESTAMP_RE = re.compile(r"(\d{8}T\d{6}Z)")

# (kind, glob pattern relative to the repo root). Patterns intentionally
# cover both the per-run `results/` artifacts and the single aggregate
# `reports/` artifacts each earlier day's CLI command writes -- see each
# day's docs/*.md for why a given kind's data lives where it does.
_REGISTRY: list[tuple[ExperimentKind, str]] = [
    ("baseline", "results/baseline/*_report.json"),
    ("optimizer", "reports/optimizer/optimizer_report.json"),
    ("optimizer", "reports/week3/*validation_report*.json"),
    ("quantization", "reports/quantization/comparison.csv"),
    ("load_test", "results/load_test/*_report.json"),
    ("simulator", "reports/simulator/*_report.json"),
    ("simulator", "reports/week3/*simulator_report*.json"),
    ("eval", "results/eval/eval_*_report.json"),
    ("reliability", "results/reliability/*_report.json"),
]


class ExperimentRef(BaseModel):
    experiment_id: str
    kind: ExperimentKind
    path: Path
    label: str
    timestamp: str | None = None
    """ISO-ish timestamp string, or None if truly unavailable -- never
    backfilled from file mtime (a `git checkout` or copy changes mtime
    without a new run having happened, which would be a fabricated date)."""


def _timestamp_from_filename(path: Path) -> str | None:
    match = _TIMESTAMP_RE.search(path.name)
    return match.group(1) if match else None


def _timestamp_from_json(path: Path) -> str | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    for field in ("run_started_at", "generated_at"):
        value = data.get(field)
        if isinstance(value, str):
            return value
    run_metadata = data.get("run_metadata")
    if isinstance(run_metadata, dict):
        started = run_metadata.get("started_at")
        if isinstance(started, str):
            return started
    return None


def _resolve_timestamp(path: Path) -> str | None:
    return _timestamp_from_filename(path) or (
        _timestamp_from_json(path) if path.suffix == ".json" else None
    )


def discover_experiments(repo_root: Path = Path(".")) -> list[ExperimentRef]:
    """Scan every registered pattern; return what actually exists. An
    empty return means no experiments of any kind were found -- the
    dashboard must show that state explicitly, never crash on it (brief:
    "Handle missing datasets, empty experiments... gracefully")."""

    refs: list[ExperimentRef] = []
    for kind, pattern in _REGISTRY:
        for path in sorted(repo_root.glob(pattern)):
            if not path.is_file():
                continue
            timestamp = _resolve_timestamp(path)
            refs.append(
                ExperimentRef(
                    experiment_id=path.stem,
                    kind=kind,
                    path=path,
                    label=f"{kind}: {path.stem}",
                    timestamp=timestamp,
                )
            )
    refs.sort(key=lambda r: (r.kind, r.timestamp or "", r.experiment_id))
    return refs
