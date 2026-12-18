"""ExperimentSuiteConfig: typed settings for a Day 25 end-to-end experiment
suite run, loaded from YAML (see configs/full_experiment.yaml and
configs/full_experiment_smoke.yaml). Mirrors every other day's
load_*_config pattern (baseline/config.py, loadtest/config.py, ...)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ValidationError, field_validator

from inference_optimizer.exceptions import ConfigurationError


class QuantizationChoice(BaseModel):
    id: str
    model_config_path: Path
    backend_type: Literal["llama-cpp", "vllm"] = "llama-cpp"


class ExperimentSuiteConfig(BaseModel):
    run_id: str | None = None
    """None means: mint a fresh uuid4 for this run. Set it explicitly to
    name a run whose state.json a later `--resume` call should reuse."""

    quantization_choices: list[QuantizationChoice]

    workload_path: Path = Path("data/workloads/prompts_v1.jsonl")
    sample_count: int = 5
    sample_seed: int = 0
    warmup_count: int = 1
    baseline_repeats: int = 1
    max_tokens_override: int | None = None

    run_concurrency_sweep: bool = True
    concurrency_levels: list[int] = [1, 2]
    sweep_warmup_seconds: float = 1.0
    sweep_steady_seconds: float = 3.0
    sweep_cooldown_seconds: float = 1.0
    sweep_request_timeout_seconds: float = 30.0
    sweep_prompt: str = "Name one primary color."
    sweep_max_tokens: int = 32

    run_quality_eval: bool = False
    eval_dataset_path: Path = Path("data/eval/eval_v1.jsonl")
    eval_reference_choice_id: str | None = None
    """When set, the suite also runs Day 16's reference-vs-candidate
    regression comparison between this choice and every other completed
    choice. Must name one of quantization_choices' ids."""
    eval_max_tokens: int = 64
    eval_coding_timeout_seconds: float = 5.0

    max_p95_latency_ms: float | None = None
    """Recommendation-stage constraint: a completed choice whose concurrency
    sweep's worst-level p95 latency exceeds this is excluded from
    recommendation (not from the run itself -- its measurements are still
    recorded and reported)."""
    max_failure_rate: float | None = None

    output_dir: Path = Path("results/experiment_suite")

    @field_validator("quantization_choices")
    @classmethod
    def _unique_choice_ids(cls, value: list[QuantizationChoice]) -> list[QuantizationChoice]:
        seen: set[str] = set()
        for choice in value:
            if choice.id in seen:
                raise ValueError(f"duplicate quantization_choices id: {choice.id!r}")
            seen.add(choice.id)
        if not value:
            raise ValueError("quantization_choices must have at least one entry")
        return value


def load_suite_config(path: Path) -> ExperimentSuiteConfig:
    if not path.exists():
        raise ConfigurationError(f"Experiment suite config file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        config = ExperimentSuiteConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid experiment suite config at {path}: {exc}") from exc

    if config.eval_reference_choice_id is not None:
        ids = {c.id for c in config.quantization_choices}
        if config.eval_reference_choice_id not in ids:
            raise ConfigurationError(
                f"eval_reference_choice_id={config.eval_reference_choice_id!r} "
                f"is not one of quantization_choices' ids: {sorted(ids)}"
            )

    return config
