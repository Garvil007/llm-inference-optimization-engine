"""Day 17 integration tests: optimizer/quality.py::run_quality_gate against a
fake backend -- no real subprocess/model, same FakeBackend convention as
test_optimizer_engine.py. Exercises caching (second call reuses the first
call's cached EvalRunReport instead of calling the backend again) and the
reference-id validation error, plus a minimum-quality-score violation.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.backends.models import BackendConfig, HealthStatus, ModelConfig
from inference_optimizer.exceptions import ConfigurationError
from inference_optimizer.optimizer.models import QualityGateConfig, QuantizationChoice
from inference_optimizer.optimizer.quality import run_quality_gate


def _write_eval_dataset(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '{"id": "qa-1", "task_type": "qa", "prompt": "capital of France?", '
        '"reference_answer": "Paris"}\n',
        encoding="utf-8",
    )
    manifest_path = path.with_suffix("").with_suffix(".manifest.json")
    manifest_path.write_text(
        '{"version": "v1", "created_at": "2026-01-01", "example_count": 1, '
        '"task_type_counts": {"qa": 1}, "description": "test"}',
        encoding="utf-8",
    )


def _write_model_config(path: Path) -> None:
    path.write_text(
        "name: fake-model\ntokenizer: fake/tokenizer\nrevision: deadbeef\n"
        "context_limit: 2048\nquantization: Q4_K_M\nlicense: apache-2.0\n",
        encoding="utf-8",
    )


class _CountingBackend(InferenceBackend):
    """Always outputs text that fails exact_match against "Paris", and
    counts how many times a backend was actually started -- used to prove a
    cache hit skips the backend entirely on the second run_quality_gate call.
    """

    start_count = 0

    def __init__(self, model_config: ModelConfig, backend_config: BackendConfig) -> None:
        super().__init__(model_config, backend_config)

    async def start(self) -> None:
        _CountingBackend.start_count += 1

    async def stop(self) -> None:
        pass

    async def health_check(self) -> HealthStatus:
        return HealthStatus(
            healthy=True, backend_type=self._backend_config.backend_type, detail="ok"
        )

    async def generate_stream(self, prompt: str, **params: object) -> AsyncIterator[str]:
        yield "wrong answer"


@pytest.fixture(autouse=True)
def _reset_counter() -> None:
    _CountingBackend.start_count = 0


def _quantization(tmp_path: Path, quantization_id: str) -> QuantizationChoice:
    model_config_path = tmp_path / f"{quantization_id}.yaml"
    _write_model_config(model_config_path)
    return QuantizationChoice(
        id=quantization_id,
        model_config_path=model_config_path,
        backend_type="llama-cpp",
        precision_label=quantization_id.upper(),
    )


def _gate(tmp_path: Path, **overrides: object) -> QualityGateConfig:
    dataset_path = tmp_path / "eval.jsonl"
    _write_eval_dataset(dataset_path)
    defaults: dict[str, object] = {
        "eval_dataset_path": dataset_path,
        "reference_quantization_id": "q8_0",
        "cache_dir": tmp_path / "quality_cache",
    }
    defaults.update(overrides)
    return QualityGateConfig(**defaults)  # type: ignore[arg-type]


def _backend_factory(
    _backend_type: str, model_config: ModelConfig, backend_config: BackendConfig
) -> InferenceBackend:
    return _CountingBackend(model_config, backend_config)


@pytest.mark.asyncio
async def test_run_quality_gate_caches_across_calls(tmp_path: Path) -> None:
    gate = _gate(tmp_path)
    quantizations = [_quantization(tmp_path, "q8_0")]

    first = await run_quality_gate(gate, quantizations, backend_factory=_backend_factory)
    assert first is not None
    assert first.outcomes["q8_0"].cache_hit is False
    assert _CountingBackend.start_count == 1

    second = await run_quality_gate(gate, quantizations, backend_factory=_backend_factory)
    assert second is not None
    assert second.outcomes["q8_0"].cache_hit is True
    assert _CountingBackend.start_count == 1  # unchanged -- no new backend start


@pytest.mark.asyncio
async def test_run_quality_gate_rejects_unknown_reference_id(tmp_path: Path) -> None:
    gate = _gate(tmp_path, reference_quantization_id="does-not-exist")
    quantizations = [_quantization(tmp_path, "q8_0")]

    with pytest.raises(ConfigurationError, match="reference_quantization_id"):
        await run_quality_gate(gate, quantizations, backend_factory=_backend_factory)


@pytest.mark.asyncio
async def test_run_quality_gate_disabled_returns_none(tmp_path: Path) -> None:
    gate = _gate(tmp_path, enabled=False)
    quantizations = [_quantization(tmp_path, "q8_0")]

    result = await run_quality_gate(gate, quantizations, backend_factory=_backend_factory)
    assert result is None


@pytest.mark.asyncio
async def test_run_quality_gate_flags_candidate_below_minimum_score(tmp_path: Path) -> None:
    # _CountingBackend always answers "wrong answer", so exact_match
    # accuracy on "qa" is 0.0 -- below the configured minimum.
    gate = _gate(tmp_path, min_quality_score={"qa": 0.5}, reference_quantization_id="q8_0")
    quantizations = [_quantization(tmp_path, "q8_0")]

    report = await run_quality_gate(gate, quantizations, backend_factory=_backend_factory)
    assert report is not None
    assert report.checks["q8_0"].satisfied is False
    assert any(v.kind == "below_minimum" for v in report.checks["q8_0"].violations)
