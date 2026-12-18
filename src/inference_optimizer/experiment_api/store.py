"""Persistent experiment status (Day 23 brief requirement). No experiment
database exists in this project (Day 22 confirmed it, see dashboard
package) -- status persists the same way every other day's artifacts do:
one JSON file per experiment under `results/experiments/<experiment_id>/
status.json`, written atomically (tmp file + os.replace, so a crash mid-write
never leaves a half-written, unparseable status file) and readable across
API process restarts without re-deriving anything from a running subprocess.
"""

from __future__ import annotations

import os
from pathlib import Path

from inference_optimizer.experiment_api.schemas import ExperimentRecord


class ExperimentStore:
    def __init__(self, root: Path = Path("results/experiments")) -> None:
        self.root = root

    def _dir(self, experiment_id: str) -> Path:
        return self.root / experiment_id

    def _status_path(self, experiment_id: str) -> Path:
        return self._dir(experiment_id) / "status.json"

    def save(self, record: ExperimentRecord) -> None:
        directory = self._dir(record.experiment_id)
        directory.mkdir(parents=True, exist_ok=True)
        final_path = self._status_path(record.experiment_id)
        tmp_path = final_path.with_suffix(".json.tmp")
        tmp_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp_path, final_path)

    def load(self, experiment_id: str) -> ExperimentRecord | None:
        path = self._status_path(experiment_id)
        if not path.exists():
            return None
        try:
            return ExperimentRecord.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError:
            return None

    def list_all(self) -> list[ExperimentRecord]:
        if not self.root.exists():
            return []
        records = []
        for status_path in self.root.glob("*/status.json"):
            try:
                records.append(
                    ExperimentRecord.model_validate_json(status_path.read_text(encoding="utf-8"))
                )
            except (OSError, ValueError):
                continue
        records.sort(key=lambda r: r.created_at, reverse=True)
        return records
