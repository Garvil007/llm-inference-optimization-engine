"""Day 25 end-to-end experiment suite orchestration tests, against a fake
InferenceBackend -- no real subprocess/model/tokenizer download. Covers:
config validation (duplicate ids, bad reference id), readiness checks
(missing workload/model config/GGUF path), the happy path through
baseline + concurrency sweep + recommendation, resume skipping an
already-completed choice without starting a new backend, and one choice's
failure not aborting the suite (item 12's failure-recovery requirement)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import yaml

from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.backends.models import BackendConfig, HealthStatus, ModelConfig
from inference_optimizer.benchmark.token_counter import FixedTokenCounter
from inference_optimizer.exceptions import BackendStartupError, ConfigurationError
from inference_optimizer.experiment_suite.config import load_suite_config
from inference_optimizer.experiment_suite.dry_run import build_dry_run_plan
from inference_optimizer.experiment_suite.readiness import check_readiness
from inference_optimizer.experiment_suite.runner import run_suite


def _fake_model_config() -> ModelConfig:
    return ModelConfig(
        name="fake-model",
        tokenizer="fake/tokenizer",
        revision="deadbeef",
        context_limit=2048,
        quantization="Q4_K_M",
        license="apache-2.0",
    )


class FakeBackend(InferenceBackend):
    def __init__(
        self,
        chunks: list[str] | None = None,
        start_error: Exception | None = None,
    ) -> None:
        super().__init__(_fake_model_config(), BackendConfig(backend_type="llama-cpp"))
        self._chunks = chunks if chunks is not None else ["Hello", " world"]
        self._start_error = start_error

    async def start(self) -> None:
        if self._start_error is not None:
            raise self._start_error

    async def stop(self) -> None:
        pass

    async def health_check(self) -> HealthStatus:
        return HealthStatus(healthy=True, backend_type="llama-cpp", detail="ok", model_loaded=True)

    async def generate_stream(self, prompt: str, **params: object) -> AsyncIterator[str]:
        for chunk in self._chunks:
            yield chunk


def _write_model_config(path: Path) -> None:
    path.write_text(
        "name: fake-model\ntokenizer: fake/tokenizer\nrevision: deadbeef\n"
        "context_limit: 2048\nquantization: Q4_K_M\nlicense: apache-2.0\n",
        encoding="utf-8",
    )


def _write_workload(path: Path) -> None:
    lines = [
        {
            "id": f"short_qa-128-{i}",
            "category": "short_qa",
            "input_length_target": 128,
            "output_target_tokens": 64,
            "prompt": f"Question {i}?",
            "input_tokens_measured": 5,
            "length_calculation_method": "approximate",
        }
        for i in range(3)
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")


def _suite_config_dict(tmp_path: Path, choice_ids: list[str]) -> dict[str, object]:
    model_path = tmp_path / "model.yaml"
    _write_model_config(model_path)
    workload_path = tmp_path / "workload.jsonl"
    _write_workload(workload_path)
    return {
        "quantization_choices": [
            {"id": choice_id, "model_config_path": str(model_path), "backend_type": "llama-cpp"}
            for choice_id in choice_ids
        ],
        "workload_path": str(workload_path),
        "sample_count": 2,
        "warmup_count": 1,
        "baseline_repeats": 1,
        "run_concurrency_sweep": True,
        "concurrency_levels": [1],
        "sweep_warmup_seconds": 0.05,
        "sweep_steady_seconds": 0.1,
        "sweep_cooldown_seconds": 0.05,
        "run_quality_eval": False,
        "output_dir": str(tmp_path / "results"),
    }


class TestLoadSuiteConfig:
    def test_rejects_duplicate_choice_ids(self, tmp_path: Path) -> None:
        raw = _suite_config_dict(tmp_path, ["a", "a"])
        path = tmp_path / "suite.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")

        with pytest.raises(ConfigurationError, match="duplicate"):
            load_suite_config(path)

    def test_rejects_unknown_eval_reference_choice_id(self, tmp_path: Path) -> None:
        raw = _suite_config_dict(tmp_path, ["a", "b"])
        raw["eval_reference_choice_id"] = "does-not-exist"
        path = tmp_path / "suite.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")

        with pytest.raises(ConfigurationError, match="eval_reference_choice_id"):
            load_suite_config(path)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigurationError, match="not found"):
            load_suite_config(tmp_path / "missing.yaml")


class TestReadiness:
    def test_missing_workload_path_is_blocking(self, tmp_path: Path) -> None:
        raw = _suite_config_dict(tmp_path, ["a"])
        raw["workload_path"] = str(tmp_path / "does_not_exist.jsonl")
        path = tmp_path / "suite.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        config = load_suite_config(path)

        report = check_readiness(config, tmp_path)

        assert not report.ok
        assert any(i.scope == "workload" for i in report.issues)

    def test_missing_model_config_path_is_blocking(self, tmp_path: Path) -> None:
        raw = _suite_config_dict(tmp_path, ["a"])
        raw["quantization_choices"][0]["model_config_path"] = str(tmp_path / "nope.yaml")
        path = tmp_path / "suite.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        config = load_suite_config(path)

        report = check_readiness(config, tmp_path)

        assert not report.ok
        assert any(i.scope == "a" and i.severity == "blocking" for i in report.issues)

    def test_well_formed_config_is_ready(self, tmp_path: Path) -> None:
        raw = _suite_config_dict(tmp_path, ["a"])
        path = tmp_path / "suite.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        config = load_suite_config(path)

        report = check_readiness(config, tmp_path)

        assert report.ok


class TestDryRun:
    def test_plan_lists_every_choice_and_its_stages(self, tmp_path: Path) -> None:
        raw = _suite_config_dict(tmp_path, ["a", "b"])
        path = tmp_path / "suite.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        config = load_suite_config(path)

        plan = build_dry_run_plan(config, tmp_path)

        assert plan.readiness.ok
        assert {p.choice_id for p in plan.choice_plans} == {"a", "b"}
        assert any("concurrency_sweep" in stage for stage in plan.choice_plans[0].stages)


class TestRunSuite:
    @pytest.mark.asyncio
    async def test_completes_and_recommends_the_only_choice(self, tmp_path: Path) -> None:
        raw = _suite_config_dict(tmp_path, ["only"])
        path = tmp_path / "suite.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        config = load_suite_config(path)

        state = await run_suite(
            config,
            path,
            repo_root=tmp_path,
            backend_factory=lambda *_a: FakeBackend(),
            token_counter=FixedTokenCounter([5] * 50),
        )

        assert state.readiness_ok
        assert len(state.choice_results) == 1
        assert state.choice_results[0].status == "completed"
        assert state.recommendation is not None
        assert state.recommendation["choice_id"] == "only"
        assert state.report_path is not None
        assert Path(state.report_path).exists()

    @pytest.mark.asyncio
    async def test_resume_skips_already_completed_choice_without_new_backend(
        self, tmp_path: Path
    ) -> None:
        raw = _suite_config_dict(tmp_path, ["only"])
        raw["run_id"] = "fixed-run-id"
        path = tmp_path / "suite.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        config = load_suite_config(path)

        await run_suite(
            config,
            path,
            repo_root=tmp_path,
            backend_factory=lambda *_a: FakeBackend(),
            token_counter=FixedTokenCounter([5] * 50),
        )

        def _fail_if_called(*_args: object) -> InferenceBackend:
            raise AssertionError(
                "backend_factory must not be called for an already-completed choice"
            )

        state = await run_suite(
            config,
            path,
            repo_root=tmp_path,
            resume=True,
            backend_factory=_fail_if_called,
        )

        assert state.choice_results[0].status == "completed"

    @pytest.mark.asyncio
    async def test_one_choice_failure_does_not_abort_the_suite(self, tmp_path: Path) -> None:
        raw = _suite_config_dict(tmp_path, ["good", "bad"])
        raw["run_concurrency_sweep"] = False  # isolate: one backend_factory call per choice
        path = tmp_path / "suite.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        config = load_suite_config(path)

        call_count = {"n": 0}

        def _selective_factory(*_args: object) -> InferenceBackend:
            call_count["n"] += 1
            # First choice processed ("good") succeeds; second ("bad") fails to start.
            if call_count["n"] == 1:
                return FakeBackend()
            return FakeBackend(start_error=BackendStartupError("simulated startup failure"))

        state = await run_suite(
            config,
            path,
            repo_root=tmp_path,
            backend_factory=_selective_factory,
            token_counter=FixedTokenCounter([5] * 50),
        )

        statuses = {r.choice_id: r.status for r in state.choice_results}
        assert statuses["good"] == "completed"
        assert statuses["bad"] == "failed"
        bad_result = state.choice("bad")
        assert bad_result is not None
        assert bad_result.error is not None
        assert state.recommendation is not None
        assert state.recommendation["choice_id"] == "good"
