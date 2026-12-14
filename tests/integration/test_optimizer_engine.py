"""End-to-end Day 14 optimizer test against a fake backend -- no real
subprocess/model/tokenizer download, same FakeBackend convention as
test_quantization_runner.py and test_loadtest_closed_loop.py. Exercises the
full engine.run_optimizer path: search-space build -> grouped backend
execution -> closed-loop measurement -> constraint evaluation -> ranking ->
Pareto frontier -> recommendation (or explanation).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.backends.models import BackendConfig, HealthStatus, ModelConfig
from inference_optimizer.benchmark.token_counter import FixedTokenCounter
from inference_optimizer.optimizer.config import OptimizerSearchConfig
from inference_optimizer.optimizer.engine import run_optimizer
from inference_optimizer.optimizer.models import (
    BatchingChoice,
    CacheChoice,
    ContextChoice,
    OptimizerConstraints,
    QualityGateConfig,
    QuantizationChoice,
)
from inference_optimizer.workload.models import PromptRecord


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


def _write_dataset(path: Path, count: int = 3) -> None:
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


class FakeBackend(InferenceBackend):
    """Yields a fixed number of chunks per request -- fast, deterministic
    "tokens generated" via FixedTokenCounter below, no real generation."""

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


def _config(tmp_path: Path, **overrides: object) -> OptimizerSearchConfig:
    workload_path = tmp_path / "prompts.jsonl"
    _write_dataset(workload_path)
    model_config_path = tmp_path / "model.yaml"
    _write_model_config(model_config_path)

    defaults: dict[str, object] = {
        "workload_path": workload_path,
        "sample_seed": 0,
        "saturation_warmup_seconds": 0.0,
        "saturation_steady_seconds": 0.2,
        "saturation_cooldown_seconds": 0.0,
        "request_timeout_seconds": 5.0,
        "repeats": 2,
        "max_combinations": 24,
        "profiling_interval_seconds": 0.1,
        "output_dir": tmp_path / "out",
        "quantization_choices": [
            QuantizationChoice(
                id="q4",
                model_config_path=model_config_path,
                backend_type="llama-cpp",
                precision_label="Q4_K_M",
            )
        ],
        "batching_choices": [BatchingChoice(id="default")],
        "cache_choices": [CacheChoice(id="off")],
        "context_choices": [
            ContextChoice(id="ctx", input_length_target=128, output_target_tokens=8)
        ],
        "concurrency_levels": [1],
        "constraints": OptimizerConstraints(),
    }
    defaults.update(overrides)
    return OptimizerSearchConfig(**defaults)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_full_search_with_satisfiable_constraints_produces_recommendation(
    tmp_path: Path,
) -> None:
    config = _config(
        tmp_path,
        constraints=OptimizerConstraints(max_p95_latency_ms=60000.0, max_failure_rate=1.0),
    )

    report = await run_optimizer(
        config,
        token_counter=FixedTokenCounter([4]),
        backend_factory=lambda _backend_type, model_config, backend_config: FakeBackend(
            model_config, backend_config
        ),
    )

    assert report.rejections == []
    assert len(report.results) == 1
    assert report.results[0].status == "completed"
    assert report.results[0].aggregate is not None
    assert len(report.results[0].aggregate.repeats) == 2
    assert report.ranked_feasible != []
    assert report.recommendation is not None
    assert report.recommendation.candidate_id == report.results[0].spec.id
    assert len(report.recommendation.supporting_run_ids) == 2
    assert report.no_feasible_explanation is None
    assert len(report.pareto_frontier) == 1


@pytest.mark.asyncio
async def test_unsatisfiable_latency_constraint_yields_explanation_not_recommendation(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, constraints=OptimizerConstraints(max_p95_latency_ms=0.0001))

    report = await run_optimizer(
        config,
        token_counter=FixedTokenCounter([4]),
        backend_factory=lambda _backend_type, model_config, backend_config: FakeBackend(
            model_config, backend_config
        ),
    )

    assert report.ranked_feasible == []
    assert report.recommendation is None
    assert report.no_feasible_explanation is not None
    assert "max_p95_latency_ms" in report.no_feasible_explanation


@pytest.mark.asyncio
async def test_backend_startup_failure_marks_group_unavailable_not_fabricated(
    tmp_path: Path,
) -> None:
    from inference_optimizer.exceptions import BackendStartupError

    class CrashingBackend(FakeBackend):
        async def start(self) -> None:
            raise BackendStartupError("GGUF file not found")

    config = _config(tmp_path)
    report = await run_optimizer(
        config,
        token_counter=FixedTokenCounter([4]),
        backend_factory=lambda _backend_type, model_config, backend_config: CrashingBackend(
            model_config, backend_config
        ),
    )

    assert report.results[0].status == "unavailable"
    assert report.results[0].unavailable_reason == "GGUF file not found"
    assert report.recommendation is None
    assert "no basis" in (report.no_feasible_explanation or "")


@pytest.mark.asyncio
async def test_quality_gate_excludes_candidate_below_minimum_score(tmp_path: Path) -> None:
    # FakeBackend always answers "token token token token " regardless of
    # prompt, which fails exact_match against the eval example's reference
    # answer "Paris" -- accuracy 0.0, below the configured minimum of 0.5.
    # The candidate's performance constraints are trivially satisfiable, so
    # this isolates the quality gate as the sole reason for exclusion.
    eval_dataset_path = tmp_path / "eval.jsonl"
    _write_eval_dataset(eval_dataset_path)

    config = _config(
        tmp_path,
        constraints=OptimizerConstraints(max_p95_latency_ms=60000.0, max_failure_rate=1.0),
        quality=QualityGateConfig(
            eval_dataset_path=eval_dataset_path,
            reference_quantization_id="q4",
            min_quality_score={"qa": 0.5},
            cache_dir=tmp_path / "quality_cache",
        ),
    )

    report = await run_optimizer(
        config,
        token_counter=FixedTokenCounter([4]),
        backend_factory=lambda _backend_type, model_config, backend_config: FakeBackend(
            model_config, backend_config
        ),
    )

    assert report.quality_gate is not None
    assert report.quality_gate.checks["q4"].satisfied is False
    assert report.ranked_feasible == []
    assert report.recommendation is None
    assert "quality" in (report.no_feasible_explanation or "")
    assert report.constraint_checks[0].quality_violations != []
