"""Quantization matrix orchestration against fake backends -- no real
subprocess/model/tokenizer download. Mirrors test_baseline_runner.py's
FakeBackend convention. Covers: a mix of completed and unavailable
experiments, the confounded_by_backend flag only flipping when >1
backend_type appears among *completed* results, and unsupported_notes
carrying the real unavailable_reason text through unchanged.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.backends.models import BackendConfig, HealthStatus, ModelConfig
from inference_optimizer.benchmark.token_counter import FixedTokenCounter
from inference_optimizer.exceptions import BackendStartupError, UnsupportedHardwareError
from inference_optimizer.quantization.config import QuantizationMatrixConfig
from inference_optimizer.quantization.models import QuantizationExperimentSpec
from inference_optimizer.quantization.runner import run_quantization_matrix
from inference_optimizer.workload.models import PromptRecord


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
    def __init__(self, backend_type: str, start_error: Exception | None = None) -> None:
        super().__init__(_model_config(), BackendConfig(backend_type=backend_type))  # type: ignore[arg-type]
        self._start_error = start_error

    async def start(self) -> None:
        if self._start_error is not None:
            raise self._start_error

    async def stop(self) -> None:
        pass

    async def health_check(self) -> HealthStatus:
        return HealthStatus(
            healthy=True, backend_type=self._backend_config.backend_type, detail="ok"
        )

    async def generate_stream(self, prompt: str, **params: object) -> AsyncIterator[str]:
        for chunk in ["Hello", " world"]:
            yield chunk


def _write_dataset(path: Path, count: int) -> None:
    records = [
        PromptRecord(
            id=f"short_qa-128-{i}",
            category="short_qa",
            input_length_target=128,
            output_target_tokens=64,
            prompt=f"Question {i}: what is {i} + {i}?",
            input_tokens_measured=10,
            length_calculation_method="approximate",
        )
        for i in range(count)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json())
            handle.write("\n")


def _write_model_config(path: Path) -> None:
    path.write_text(
        "name: fake-model\ntokenizer: fake/tokenizer\nrevision: deadbeef\n"
        "context_limit: 2048\nquantization: Q4_K_M\nlicense: apache-2.0\n",
        encoding="utf-8",
    )


def _matrix_config(
    tmp_path: Path, experiments: list[QuantizationExperimentSpec]
) -> QuantizationMatrixConfig:
    workload_path = tmp_path / "prompts.jsonl"
    _write_dataset(workload_path, count=3)
    return QuantizationMatrixConfig(
        workload_path=workload_path,
        sample_count=2,
        sample_seed=0,
        warmup_count=0,
        repeats=1,
        output_dir=tmp_path / "out",
        enable_profiling=False,
        experiments=experiments,
    )


@pytest.mark.asyncio
async def test_two_completed_experiments_same_backend_are_not_confounded(
    tmp_path: Path,
) -> None:
    model_config_path = tmp_path / "model.yaml"
    _write_model_config(model_config_path)
    experiments = [
        QuantizationExperimentSpec(
            id="q4",
            model_config_path=model_config_path,
            backend_type="llama-cpp",
            precision_label="Q4_K_M",
            format_family="gguf",
            description="4-bit",
        ),
        QuantizationExperimentSpec(
            id="q8",
            model_config_path=model_config_path,
            backend_type="llama-cpp",
            precision_label="Q8_0",
            format_family="gguf",
            description="8-bit",
        ),
    ]
    config = _matrix_config(tmp_path, experiments)
    backend = FakeBackend("llama-cpp")

    report = await run_quantization_matrix(
        config,
        token_counter=FixedTokenCounter([5] * 20),
        backend_factory=lambda *_args: backend,
    )

    assert len(report.comparison_rows) == 2
    assert report.confounded_by_backend is False
    assert all(not row.confounded_by_backend for row in report.comparison_rows)
    assert report.unsupported_notes == []


@pytest.mark.asyncio
async def test_unavailable_backend_recorded_with_real_reason_not_fabricated(
    tmp_path: Path,
) -> None:
    model_config_path = tmp_path / "model.yaml"
    _write_model_config(model_config_path)
    experiments = [
        QuantizationExperimentSpec(
            id="q4",
            model_config_path=model_config_path,
            backend_type="llama-cpp",
            precision_label="Q4_K_M",
            format_family="gguf",
            description="4-bit",
        ),
        QuantizationExperimentSpec(
            id="vllm_fp16",
            model_config_path=model_config_path,
            backend_type="vllm",
            precision_label="FP16",
            format_family="vllm_native",
            description="fp16",
        ),
    ]
    config = _matrix_config(tmp_path, experiments)

    def factory(backend_type: str, *_args: object) -> InferenceBackend:
        if backend_type == "vllm":
            return FakeBackend(
                "vllm",
                start_error=UnsupportedHardwareError(
                    "vLLM has no official Windows build; it requires Linux."
                ),
            )
        return FakeBackend("llama-cpp")

    report = await run_quantization_matrix(
        config,
        token_counter=FixedTokenCounter([5] * 20),
        backend_factory=factory,
    )

    results_by_id = {result.spec.id: result for result in report.results}
    assert results_by_id["q4"].status == "completed"
    assert results_by_id["vllm_fp16"].status == "unavailable"
    assert "Windows" in (results_by_id["vllm_fp16"].unavailable_reason or "")

    # Only the completed experiment contributes a comparison row --
    # confounded_by_backend is about completed rows spanning backends, and
    # with only one completed backend_type here, it stays False.
    assert len(report.comparison_rows) == 1
    assert report.confounded_by_backend is False
    assert len(report.unsupported_notes) == 1
    assert "vllm_fp16" in report.unsupported_notes[0]
    assert "Windows" in report.unsupported_notes[0]


@pytest.mark.asyncio
async def test_two_completed_experiments_different_backends_are_confounded(
    tmp_path: Path,
) -> None:
    model_config_path = tmp_path / "model.yaml"
    _write_model_config(model_config_path)
    experiments = [
        QuantizationExperimentSpec(
            id="q4",
            model_config_path=model_config_path,
            backend_type="llama-cpp",
            precision_label="Q4_K_M",
            format_family="gguf",
            description="4-bit",
        ),
        QuantizationExperimentSpec(
            id="vllm_fp16",
            model_config_path=model_config_path,
            backend_type="vllm",
            precision_label="FP16",
            format_family="vllm_native",
            description="fp16",
        ),
    ]
    config = _matrix_config(tmp_path, experiments)

    def factory(backend_type: str, *_args: object) -> InferenceBackend:
        return FakeBackend(backend_type)

    report = await run_quantization_matrix(
        config,
        token_counter=FixedTokenCounter([5] * 20),
        backend_factory=factory,
    )

    assert len(report.comparison_rows) == 2
    assert report.confounded_by_backend is True
    assert all(row.confounded_by_backend for row in report.comparison_rows)


@pytest.mark.asyncio
async def test_startup_crash_is_recorded_not_raised(tmp_path: Path) -> None:
    model_config_path = tmp_path / "model.yaml"
    _write_model_config(model_config_path)
    experiments = [
        QuantizationExperimentSpec(
            id="q4_crash",
            model_config_path=model_config_path,
            backend_type="llama-cpp",
            precision_label="Q4_K_M",
            format_family="gguf",
            description="4-bit",
        ),
    ]
    config = _matrix_config(tmp_path, experiments)
    backend = FakeBackend("llama-cpp", start_error=BackendStartupError("GGUF file not found"))

    report = await run_quantization_matrix(
        config,
        token_counter=FixedTokenCounter([5] * 20),
        backend_factory=lambda *_args: backend,
    )

    assert report.results[0].status == "unavailable"
    assert report.results[0].unavailable_reason == "GGUF file not found"
    assert report.comparison_rows == []
