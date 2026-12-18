"""Day 25 brief item 12: "Support failure recovery and partial experiment
resumption." Persists one JSON state file per run
(<output_dir>/<run_id>/state.json), same atomic-write-then-rename pattern
as Day 23's experiment_api/store.py, so a crash mid-write never leaves a
half-written, unparseable state file. A --resume call reloads this file and
skips any ChoiceResult already "completed"."""

from __future__ import annotations

import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

StageName = Literal[
    "readiness",
    "model_selection",
    "baseline",
    "concurrency_sweep",
    "quality_eval",
    "recommendation",
]
ChoiceStatus = Literal["pending", "running", "completed", "failed", "skipped"]


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


class ChoiceResult(BaseModel):
    choice_id: str
    status: ChoiceStatus = "pending"
    error: str | None = None
    baseline_report_path: str | None = None
    sweep_report_path: str | None = None
    eval_report_path: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


class SuiteState(BaseModel):
    run_id: str
    config_path: str
    readiness_ok: bool | None = None
    readiness_issues: list[str] = []
    choice_results: list[ChoiceResult] = []
    recommendation: dict[str, object] | None = None
    report_path: str | None = None
    created_at: str
    updated_at: str

    def choice(self, choice_id: str) -> ChoiceResult | None:
        for result in self.choice_results:
            if result.choice_id == choice_id:
                return result
        return None

    def upsert_choice(self, result: ChoiceResult) -> None:
        for index, existing in enumerate(self.choice_results):
            if existing.choice_id == result.choice_id:
                self.choice_results[index] = result
                return
        self.choice_results.append(result)


class SuiteStateStore:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir

    def _path(self, run_id: str) -> Path:
        return self.output_dir / run_id / "state.json"

    def load(self, run_id: str) -> SuiteState | None:
        path = self._path(run_id)
        if not path.exists():
            return None
        return SuiteState.model_validate_json(path.read_text(encoding="utf-8"))

    def new(self, run_id: str, config_path: Path) -> SuiteState:
        now = now_iso()
        return SuiteState(
            run_id=run_id,
            config_path=str(config_path),
            created_at=now,
            updated_at=now,
        )

    def save(self, state: SuiteState) -> None:
        state.updated_at = now_iso()
        path = self._path(state.run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(state.model_dump_json(indent=2))
            os.replace(tmp_name, path)
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
