"""Smoke + lifecycle tests for Day 23's experiment management API.

Registry tests (`TestRegistry`) exercise real files on this machine
(configs/models/*.yaml, configs/*.yaml) -- the same "real saved data"
pattern as Day 22's dashboard tests. Lifecycle tests use an isolated
`tmp_path` repo_root with `runner.build_command` monkeypatched to a fast,
safe stand-in command (python -c ...) instead of a real llama.cpp
benchmark subprocess -- never spawning the real backend in the unit suite.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
import pytest

from inference_optimizer.experiment_api import registry
from inference_optimizer.experiment_api import runner as runner_module
from inference_optimizer.experiment_api.app import create_experiment_api
from inference_optimizer.experiment_api.security import ConfigPathError, resolve_config_path

_REPO_ROOT = Path(__file__).resolve().parents[2]


class TestRegistry:
    def test_list_models_finds_real_configs(self) -> None:
        models = registry.list_models(_REPO_ROOT)
        assert len(models) > 0
        assert all(m.context_limit > 0 for m in models)

    def test_list_backends_marks_vllm_unavailable(self) -> None:
        backends = registry.list_backends()
        by_name = {b.name: b for b in backends}
        assert by_name["llama-cpp"].available is True
        assert by_name["vllm"].available is False
        assert by_name["vllm"].unavailable_reason

    def test_list_experiment_configs_finds_real_baseline(self) -> None:
        configs = registry.list_experiment_configs(_REPO_ROOT)
        types = {c.experiment_type for c in configs}
        assert "baseline" in types


class TestSecurity:
    def test_resolve_config_path_accepts_real_file(self) -> None:
        resolved = resolve_config_path(Path("configs/baseline.yaml"), _REPO_ROOT)
        assert resolved.is_file()

    def test_resolve_config_path_rejects_traversal(self) -> None:
        with pytest.raises(ConfigPathError):
            resolve_config_path(Path("../../../etc/passwd"), _REPO_ROOT)

    def test_resolve_config_path_rejects_outside_configs(self) -> None:
        with pytest.raises(ConfigPathError):
            resolve_config_path(Path("CLAUDE.md"), _REPO_ROOT)

    def test_resolve_config_path_rejects_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigPathError):
            resolve_config_path(Path("configs/does_not_exist.yaml"), tmp_path)


def _fake_report(tmp_path: Path) -> None:
    out_dir = tmp_path / "results" / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fake_20990101T000000Z_report.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "repeats": [
                    {
                        "summary": {
                            "throughput_tokens_per_second": {"p50": 12.5},
                            "ttft_ms": {"p50": 100.0},
                            "tpot_ms": {"p50": 20.0},
                            "latency_ms": {"p95": 500.0},
                            "failure_rate": 0.0,
                        }
                    }
                ],
            }
        )
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "fake.yaml").write_text("placeholder: true\n")
    return tmp_path


@pytest.fixture
def fast_success_command(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """Replaces the real `baseline` subcommand with a quick script that
    writes a minimal BaselineReport-shaped JSON and exits 0."""
    _fake_report(repo)

    def _fake_build_command(_experiment_type: object, _config_path: Path) -> list[str]:
        return [sys.executable, "-c", "pass"]

    monkeypatch.setattr(runner_module, "build_command", _fake_build_command)


@pytest.fixture
def slow_command(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_build_command(_experiment_type: object, _config_path: Path) -> list[str]:
        return [sys.executable, "-c", "import time; time.sleep(30)"]

    monkeypatch.setattr(runner_module, "build_command", _fake_build_command)


async def _poll_status(
    client: httpx.AsyncClient, experiment_id: str, target: str, timeout: float = 5.0
) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = await client.get(f"/experiments/{experiment_id}")
        data = resp.json()
        if data["status"] == target:
            return data
        await asyncio.sleep(0.05)
    raise AssertionError(f"experiment {experiment_id} never reached status {target!r}")


class TestLifecycleSuccess:
    @pytest.mark.asyncio
    async def test_start_then_completed_with_metrics(
        self, repo: Path, fast_success_command: None
    ) -> None:
        app = create_experiment_api(repo_root=repo, max_concurrent_jobs=1)
        transport = httpx.ASGITransport(app=app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
            app.router.lifespan_context(app),
        ):
            resp = await client.post(
                "/experiments",
                json={"experiment_type": "baseline", "config_path": "configs/fake.yaml"},
            )
            assert resp.status_code == 202
            experiment_id = resp.json()["experiment_id"]

            data = await _poll_status(client, experiment_id, "completed")
            assert data["exit_code"] == 0
            assert data["report_path"] is not None

            metrics_resp = await client.get(f"/experiments/{experiment_id}/metrics")
            metrics_body = metrics_resp.json()
            assert metrics_body["available"] is True
            assert metrics_body["metrics"]["kpis"]["throughput_tps"] == 12.5

            listing = await client.get("/experiments")
            assert any(e["experiment_id"] == experiment_id for e in listing.json())


class TestLifecycleCancel:
    @pytest.mark.asyncio
    async def test_cancel_running_experiment(self, repo: Path, slow_command: None) -> None:
        app = create_experiment_api(repo_root=repo, max_concurrent_jobs=1)
        transport = httpx.ASGITransport(app=app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
            app.router.lifespan_context(app),
        ):
            resp = await client.post(
                "/experiments",
                json={"experiment_type": "load_test", "config_path": "configs/fake.yaml"},
            )
            experiment_id = resp.json()["experiment_id"]
            await _poll_status(client, experiment_id, "running")

            cancel_resp = await client.delete(f"/experiments/{experiment_id}")
            assert cancel_resp.status_code == 200
            assert cancel_resp.json()["status"] == "cancelled"

    @pytest.mark.asyncio
    async def test_shutdown_terminates_running_subprocess(
        self, repo: Path, slow_command: None
    ) -> None:
        """Day 24: clean shutdown procedure -- exiting the lifespan context
        (same path as a container receiving SIGTERM) must terminate any
        still-running benchmark subprocess and mark it cancelled, not leave
        it orphaned."""
        app = create_experiment_api(repo_root=repo, max_concurrent_jobs=1)
        transport = httpx.ASGITransport(app=app)
        experiment_id: str
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
            app.router.lifespan_context(app),
        ):
            resp = await client.post(
                "/experiments",
                json={"experiment_type": "load_test", "config_path": "configs/fake.yaml"},
            )
            experiment_id = resp.json()["experiment_id"]
            await _poll_status(client, experiment_id, "running")
            # Deliberately exit the lifespan context (-> stop_workers()) with
            # the job still running -- no explicit cancel call here.

        from inference_optimizer.experiment_api.store import ExperimentStore

        store = ExperimentStore(root=repo / "results" / "experiments")
        record = store.load(experiment_id)
        assert record is not None
        assert record.status == "cancelled"

    @pytest.mark.asyncio
    async def test_cancel_unknown_experiment_404(self, repo: Path) -> None:
        app = create_experiment_api(repo_root=repo, max_concurrent_jobs=1)
        transport = httpx.ASGITransport(app=app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
            app.router.lifespan_context(app),
        ):
            resp = await client.delete("/experiments/does-not-exist")
            assert resp.status_code == 404


class TestLifecycleFailureAndValidation:
    @pytest.mark.asyncio
    async def test_bad_config_path_rejected_422(self, repo: Path) -> None:
        app = create_experiment_api(repo_root=repo, max_concurrent_jobs=1)
        transport = httpx.ASGITransport(app=app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
            app.router.lifespan_context(app),
        ):
            resp = await client.post(
                "/experiments",
                json={"experiment_type": "baseline", "config_path": "../../etc/passwd"},
            )
            assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_metrics_unavailable_for_queued_experiment(
        self, repo: Path, slow_command: None
    ) -> None:
        app = create_experiment_api(repo_root=repo, max_concurrent_jobs=1)
        transport = httpx.ASGITransport(app=app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
            app.router.lifespan_context(app),
        ):
            resp = await client.post(
                "/experiments",
                json={"experiment_type": "load_test", "config_path": "configs/fake.yaml"},
            )
            experiment_id = resp.json()["experiment_id"]
            metrics_resp = await client.get(f"/experiments/{experiment_id}/metrics")
            body = metrics_resp.json()
            assert body["available"] is False
            await client.delete(f"/experiments/{experiment_id}")

    @pytest.mark.asyncio
    async def test_get_unknown_experiment_404(self, repo: Path) -> None:
        app = create_experiment_api(repo_root=repo, max_concurrent_jobs=1)
        transport = httpx.ASGITransport(app=app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
            app.router.lifespan_context(app),
        ):
            resp = await client.get("/experiments/does-not-exist")
            assert resp.status_code == 404


class TestGpuExclusivity:
    @pytest.mark.asyncio
    async def test_two_gpu_exclusive_jobs_serialize(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two gpu_exclusive experiments submitted together must never be
        reported 'running' at the same instant -- the shared asyncio.Lock
        must serialize them even with max_concurrent_jobs=2."""

        def _fake_build_command(_experiment_type: object, _config_path: Path) -> list[str]:
            return [sys.executable, "-c", "import time; time.sleep(0.3)"]

        monkeypatch.setattr(runner_module, "build_command", _fake_build_command)

        app = create_experiment_api(repo_root=repo, max_concurrent_jobs=2)
        transport = httpx.ASGITransport(app=app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
            app.router.lifespan_context(app),
        ):
            ids = []
            for _ in range(2):
                resp = await client.post(
                    "/experiments",
                    json={"experiment_type": "load_test", "config_path": "configs/fake.yaml"},
                )
                ids.append(resp.json()["experiment_id"])

            await _poll_status(client, ids[0], "completed", timeout=5.0)
            # By the time the first finishes, the second must not yet be
            # "completed" (it couldn't have started until the first released
            # the GPU lock) -- it should be queued or just starting.
            second = (await client.get(f"/experiments/{ids[1]}")).json()
            assert second["status"] in ("queued", "running")
            await _poll_status(client, ids[1], "completed", timeout=5.0)


class TestRecommendedConfig:
    @pytest.mark.asyncio
    async def test_recommended_config_reads_real_optimizer_report(self) -> None:
        app = create_experiment_api(repo_root=_REPO_ROOT, max_concurrent_jobs=1)
        transport = httpx.ASGITransport(app=app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
            app.router.lifespan_context(app),
        ):
            resp = await client.get("/recommended-config")
            body = resp.json()
            assert body["available"] is True
            assert body["candidate_id"]

    @pytest.mark.asyncio
    async def test_recommended_config_unavailable_when_no_report(self, repo: Path) -> None:
        app = create_experiment_api(repo_root=repo, max_concurrent_jobs=1)
        transport = httpx.ASGITransport(app=app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
            app.router.lifespan_context(app),
        ):
            resp = await client.get("/recommended-config")
            assert resp.json()["available"] is False
