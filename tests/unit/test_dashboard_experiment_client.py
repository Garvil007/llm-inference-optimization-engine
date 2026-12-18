"""Smoke test for Day 23's dashboard-to-experiment-API HTTP integration
(brief: "Connect the Streamlit dashboard to these endpoints"). Runs a real
uvicorn server for the experiment API in a background thread (not an ASGI
transport) so `ExperimentApiClient`'s real `httpx.get`/`post` calls over a
real socket are exercised, same spirit as Day 22's live `streamlit run`
smoke test -- a genuine end-to-end check beyond unit-testing the client in
isolation.
"""

from __future__ import annotations

import socket
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn

from inference_optimizer.dashboard.experiment_client import ExperimentApiClient
from inference_optimizer.experiment_api import runner as runner_module
from inference_optimizer.experiment_api.app import create_experiment_api


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def running_experiment_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "fake.yaml").write_text("placeholder: true\n")

    def _fake_build_command(_experiment_type: object, _config_path: Path) -> list[str]:
        return [sys.executable, "-c", "pass"]

    monkeypatch.setattr(runner_module, "build_command", _fake_build_command)

    app = create_experiment_api(repo_root=tmp_path, max_concurrent_jobs=1)
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


class TestDashboardExperimentClientLive:
    def test_client_can_list_configs_start_and_poll(self, running_experiment_api: str) -> None:
        client = ExperimentApiClient(running_experiment_api)

        ok, _reason, configs = client.list_experiment_configs()
        assert ok is True
        assert configs == []  # no real configs/*.yaml besides fake.yaml in this isolated repo

        ok, reason, record = client.start_experiment("baseline", "configs/fake.yaml")
        assert ok, reason
        assert record is not None
        experiment_id = record["experiment_id"]

        deadline = time.monotonic() + 5.0
        status = None
        while time.monotonic() < deadline:
            ok, _reason, got = client.get_experiment(experiment_id)
            if ok and got is not None and got["status"] in ("completed", "failed"):
                status = got["status"]
                break
            time.sleep(0.05)
        assert status == "completed"

        ok, _reason, listing = client.list_experiments()
        assert ok
        assert any(e["experiment_id"] == experiment_id for e in listing)

    def test_client_reports_unavailable_for_unreachable_server(self) -> None:
        client = ExperimentApiClient("http://127.0.0.1:1")
        ok, reason, _ = client.list_experiment_configs()
        assert ok is False
        assert reason
