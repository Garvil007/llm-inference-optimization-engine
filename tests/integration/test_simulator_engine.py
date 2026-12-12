"""End-to-end Day 15 workload-simulator test against a fake backend -- no
real subprocess/model/tokenizer download, same FakeBackend convention as
test_optimizer_engine.py/test_quantization_runner.py. Exercises the full
engine.run_simulator path: trace build -> replay against each
configs_to_compare entry -> comparison report, for both open_loop and
closed_loop modes, and verifies the same trace (same request_id sequence)
is replayed against every compared config.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.backends.models import BackendConfig, HealthStatus, ModelConfig
from inference_optimizer.benchmark.token_counter import FixedTokenCounter
from inference_optimizer.exceptions import BackendStartupError
from inference_optimizer.simulator.config import SimulatorConfig
from inference_optimizer.simulator.engine import run_simulator
from inference_optimizer.simulator.models import ComparisonConfigSpec
from inference_optimizer.workload.models import PromptRecord


def _write_full_dataset(path: Path) -> None:
    all_records = []
    for category in ["short_qa", "summarization", "code_generation", "long_context_qa"]:
        for i in range(3):
            all_records.append(
                PromptRecord(
                    id=f"{category}-{i}",
                    category=category,  # type: ignore[arg-type]
                    input_length_target=128,
                    output_target_tokens=64,
                    prompt=f"{category} prompt {i}",
                    input_tokens_measured=10,
                    length_calculation_method="approximate",
                )
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in all_records:
            handle.write(record.model_dump_json())
            handle.write("\n")


def _write_model_config(path: Path) -> None:
    path.write_text(
        "name: fake-model\ntokenizer: fake/tokenizer\nrevision: deadbeef\n"
        "context_limit: 2048\nquantization: Q4_K_M\nlicense: apache-2.0\n",
        encoding="utf-8",
    )


class FakeBackend(InferenceBackend):
    def __init__(self, model_config: ModelConfig, backend_config: BackendConfig) -> None:
        super().__init__(model_config, backend_config)

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def health_check(self) -> HealthStatus:
        return HealthStatus(
            healthy=True, backend_type=self._backend_config.backend_type, detail="ok"
        )

    async def generate_stream(self, prompt: str, **params: object) -> AsyncIterator[str]:
        for chunk in ["token "] * 4:
            yield chunk


def _config(tmp_path: Path, **overrides: object) -> SimulatorConfig:
    workload_path = tmp_path / "prompts.jsonl"
    _write_full_dataset(workload_path)
    model_config_path = tmp_path / "model.yaml"
    _write_model_config(model_config_path)

    defaults: dict[str, object] = {
        "mode": "open_loop",
        "warmup_seconds": 0.0,
        "steady_seconds": 0.5,
        "cooldown_seconds": 0.0,
        "arrival_rate_per_second": 10.0,
        "seed": 0,
        "category_mixture": {"short_qa": 1.0},
        "workload_path": workload_path,
        "request_timeout_seconds": 5.0,
        "profiling_interval_seconds": 0.1,
        "output_dir": tmp_path / "out",
        "configs_to_compare": [
            ComparisonConfigSpec(
                label="baseline", model_config_path=model_config_path, backend_type="llama-cpp"
            ),
            ComparisonConfigSpec(
                label="optimized", model_config_path=model_config_path, backend_type="llama-cpp"
            ),
        ],
    }
    defaults.update(overrides)
    return SimulatorConfig(**defaults)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_open_loop_comparison_replays_identical_trace_against_each_config(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)

    report = await run_simulator(
        config,
        token_counter=FixedTokenCounter([4]),
        backend_factory=lambda _backend_type, model_config, backend_config: FakeBackend(
            model_config, backend_config
        ),
    )

    assert report.trace_mode == "open_loop"
    assert len(report.results) == 2
    assert all(r.status == "completed" for r in report.results)

    request_id_sequences = [
        [o.request_id for o in result.outcomes] for result in report.results
    ]
    assert request_id_sequences[0] == request_id_sequences[1]
    assert request_id_sequences[0] != []

    for row in report.comparison_rows:
        assert row.offered_requests_per_second is not None
        assert row.successful_requests_per_second is not None
        assert row.latency_ms_p99 is not None

    assert "synthetic" in report.synthetic_data_caveat.lower()
    assert "real" in report.real_vs_synthetic_caveat.lower()


@pytest.mark.asyncio
async def test_closed_loop_mode_runs_and_records_categories(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        mode="closed_loop",
        concurrency=2,
        steady_seconds=0.3,
        category_mixture={"short_qa": 0.5, "summarization": 0.5},
    )

    report = await run_simulator(
        config,
        token_counter=FixedTokenCounter([4]),
        backend_factory=lambda _backend_type, model_config, backend_config: FakeBackend(
            model_config, backend_config
        ),
    )

    assert report.trace_mode == "closed_loop"
    result = report.results[0]
    assert result.status == "completed"
    assert result.outcomes
    assert {o.category for o in result.outcomes}.issubset({"short_qa", "summarization"})
    assert all(o.request_id for o in result.outcomes)


@pytest.mark.asyncio
async def test_backend_startup_failure_marks_every_config_unavailable_not_fabricated(
    tmp_path: Path,
) -> None:
    class CrashingBackend(FakeBackend):
        async def start(self) -> None:
            raise BackendStartupError("GGUF file not found")

    config = _config(tmp_path)

    report = await run_simulator(
        config,
        token_counter=FixedTokenCounter([4]),
        backend_factory=lambda _backend_type, model_config, backend_config: CrashingBackend(
            model_config, backend_config
        ),
    )

    assert len(report.results) == 2
    for result in report.results:
        assert result.status == "unavailable"
        assert result.unavailable_reason == "GGUF file not found"
