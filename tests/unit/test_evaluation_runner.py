"""Evaluation runner orchestration tests against a fake InferenceBackend -- no
real subprocess/model download. Covers: unavailable-backend short circuit,
deterministic generation params reaching the backend, per-task scoring/
aggregation, and the written report JSON.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.backends.models import BackendConfig, HealthStatus, ModelConfig
from inference_optimizer.evaluation.config import EvalConfig, EvalModelSpec
from inference_optimizer.evaluation.dataset import load_eval_dataset
from inference_optimizer.evaluation.runner import run_evaluation
from inference_optimizer.exceptions import BackendStartupError


def _model_config() -> ModelConfig:
    return ModelConfig(
        name="fake-model",
        tokenizer="fake/tokenizer",
        revision="deadbeef",
        context_limit=2048,
        quantization="Q4_K_M",
        license="apache-2.0",
    )


class FakeBackend(InferenceBackend):
    """Answers every example correctly for qa, so the test can assert
    per-task accuracy rather than just "it ran"."""

    def __init__(self, healthy: bool = True, start_error: Exception | None = None) -> None:
        super().__init__(_model_config(), BackendConfig(backend_type="llama-cpp"))
        self._healthy = healthy
        self._start_error = start_error
        self.seen_params: list[dict[str, object]] = []

    async def start(self) -> None:
        if self._start_error is not None:
            raise self._start_error

    async def stop(self) -> None:
        pass

    async def health_check(self) -> HealthStatus:
        return HealthStatus(
            healthy=self._healthy,
            backend_type="llama-cpp",
            detail="ok" if self._healthy else "model not loaded",
            model_loaded=self._healthy,
        )

    async def generate_stream(self, prompt: str, **params: object) -> AsyncIterator[str]:
        self.seen_params.append(params)
        if "capital of France" in prompt:
            yield "Paris"
        elif "chemical symbol" in prompt:
            yield "Au"
        else:
            yield "unused"


@pytest.fixture
def two_example_dataset(tmp_path: Path) -> Path:
    dataset_path = tmp_path / "eval_mini.jsonl"
    dataset_path.write_text(
        '{"id": "qa-001", "task_type": "qa", "prompt": "What is the capital of France?", '
        '"reference_answer": "Paris"}\n'
        '{"id": "qa-002", "task_type": "qa", "prompt": "What is the chemical symbol for gold?", '
        '"reference_answer": "Au"}\n',
        encoding="utf-8",
    )
    (tmp_path / "eval_mini.manifest.json").write_text(
        '{"version": "test-v1", "created_at": "2026-01-01", "example_count": 2, '
        '"task_type_counts": {"qa": 2}, "description": "fixture"}',
        encoding="utf-8",
    )
    return dataset_path


def _config(dataset_path: Path, output_dir: Path) -> EvalConfig:
    model_config_path = output_dir.parent / "model.yaml"
    model_config_path.parent.mkdir(parents=True, exist_ok=True)
    model_config_path.write_text(
        "name: fake-model\ntokenizer: fake/tokenizer\nrevision: deadbeef\n"
        "context_limit: 2048\nquantization: Q4_K_M\nlicense: apache-2.0\n",
        encoding="utf-8",
    )
    return EvalConfig(
        dataset_path=dataset_path,
        output_dir=output_dir,
        models=[EvalModelSpec(label="fake", model_config_path=model_config_path)],
    )


async def _run(dataset_path: Path, output_dir: Path, backend: FakeBackend):
    examples, manifest = load_eval_dataset(dataset_path)
    config = _config(dataset_path, output_dir)
    return await run_evaluation(
        config.models[0],
        config,
        examples,
        manifest,
        backend_factory=lambda *_args, **_kwargs: backend,
    )


@pytest.mark.asyncio
async def test_run_evaluation_unavailable_backend_short_circuits(
    two_example_dataset: Path, tmp_path: Path
):
    backend = FakeBackend(start_error=BackendStartupError("boom"))
    report = await _run(two_example_dataset, tmp_path / "out", backend)
    assert report.status == "unavailable"
    assert report.predictions == []
    assert report.task_summaries == []


@pytest.mark.asyncio
async def test_run_evaluation_scores_both_examples_correct(
    two_example_dataset: Path, tmp_path: Path
):
    backend = FakeBackend()
    report = await _run(two_example_dataset, tmp_path / "out", backend)

    assert report.status == "completed"
    assert len(report.predictions) == 2
    assert all(score.correct is True for score in report.scores)

    [qa_summary] = report.task_summaries
    assert qa_summary.task_type == "qa"
    assert qa_summary.n_scored == 2
    assert qa_summary.accuracy == 1.0
    assert qa_summary.confidence_interval is not None
    assert qa_summary.confidence_interval.method == "wilson"


@pytest.mark.asyncio
async def test_run_evaluation_passes_deterministic_generation_params(
    two_example_dataset: Path, tmp_path: Path
):
    backend = FakeBackend()
    await _run(two_example_dataset, tmp_path / "out", backend)

    assert len(backend.seen_params) == 2
    for params in backend.seen_params:
        assert params["temperature"] == 0.0
        assert params["top_p"] == 1.0
        assert params["seed"] == 42


@pytest.mark.asyncio
async def test_run_evaluation_writes_report_json(two_example_dataset: Path, tmp_path: Path):
    output_dir = tmp_path / "out"
    backend = FakeBackend()
    await _run(two_example_dataset, output_dir, backend)

    written = list(output_dir.glob("eval_fake_*_report.json"))
    assert len(written) == 1
