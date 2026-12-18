"""Thin HTTP client for Day 23's experiment management API (brief: "Connect
the Streamlit dashboard to these endpoints"). This module never imports
`experiment_api` or any benchmarking module directly -- it only speaks
HTTP, the same boundary `app.py` already keeps toward `backends`/
`benchmark`/`optimizer`. When the experiment API isn't running, every
method below returns `(False, reason, None)` instead of raising, so the
dashboard section can show "experiment API unavailable" rather than crash.
"""

from __future__ import annotations

from typing import Any

import httpx


class ExperimentApiClient:
    def __init__(self, base_url: str, timeout_seconds: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _get(self, path: str) -> tuple[bool, str | None, Any]:
        try:
            resp = httpx.get(f"{self.base_url}{path}", timeout=self.timeout_seconds)
            resp.raise_for_status()
            return True, None, resp.json()
        except httpx.HTTPError as exc:
            return False, str(exc), None

    def _post(self, path: str, json_body: dict[str, Any]) -> tuple[bool, str | None, Any]:
        try:
            resp = httpx.post(
                f"{self.base_url}{path}", json=json_body, timeout=self.timeout_seconds
            )
            resp.raise_for_status()
            return True, None, resp.json()
        except httpx.HTTPError as exc:
            return False, str(exc), None

    def _delete(self, path: str) -> tuple[bool, str | None, Any]:
        try:
            resp = httpx.delete(f"{self.base_url}{path}", timeout=self.timeout_seconds)
            resp.raise_for_status()
            return True, None, resp.json()
        except httpx.HTTPError as exc:
            return False, str(exc), None

    def list_models(self) -> tuple[bool, str | None, list[dict[str, Any]]]:
        ok, reason, data = self._get("/models")
        return ok, reason, data or []

    def list_backends(self) -> tuple[bool, str | None, list[dict[str, Any]]]:
        ok, reason, data = self._get("/backends")
        return ok, reason, data or []

    def list_experiment_configs(self) -> tuple[bool, str | None, list[dict[str, Any]]]:
        ok, reason, data = self._get("/experiment-configs")
        return ok, reason, data or []

    def list_experiments(self) -> tuple[bool, str | None, list[dict[str, Any]]]:
        ok, reason, data = self._get("/experiments")
        return ok, reason, data or []

    def get_experiment(
        self, experiment_id: str
    ) -> tuple[bool, str | None, dict[str, Any] | None]:
        return self._get(f"/experiments/{experiment_id}")

    def get_metrics(self, experiment_id: str) -> tuple[bool, str | None, dict[str, Any] | None]:
        return self._get(f"/experiments/{experiment_id}/metrics")

    def get_recommended_config(self) -> tuple[bool, str | None, dict[str, Any] | None]:
        return self._get("/recommended-config")

    def start_experiment(
        self, experiment_type: str, config_path: str, label: str | None = None
    ) -> tuple[bool, str | None, dict[str, Any] | None]:
        body: dict[str, Any] = {"experiment_type": experiment_type, "config_path": config_path}
        if label:
            body["label"] = label
        return self._post("/experiments", body)

    def cancel_experiment(
        self, experiment_id: str
    ) -> tuple[bool, str | None, dict[str, Any] | None]:
        return self._delete(f"/experiments/{experiment_id}")
