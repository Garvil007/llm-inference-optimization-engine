"""QuantizationMatrixConfig: typed settings for a Day 9 quantization benchmark
matrix run, loaded from YAML (see configs/quantization_matrix.yaml). Mirrors
baseline/config.py's load pattern; the shared fields below are applied to
every experiment in `experiments` so every run uses identical prompts,
sampling settings, and target output lengths -- only model_config_path and
backend_type vary per experiment.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError

from inference_optimizer.exceptions import ConfigurationError
from inference_optimizer.quantization.models import QuantizationExperimentSpec
from inference_optimizer.workload.models import Category, InputLengthTarget


class QuantizationMatrixConfig(BaseModel):
    workload_path: Path = Path("data/workloads/prompts_v1.jsonl")
    sample_count: int = 10
    sample_seed: int = 0
    categories: list[Category] | None = None
    input_length_targets: list[InputLengthTarget] | None = None
    warmup_count: int = 2
    repeats: int = 3
    tokenizer_repo: str | None = None
    max_tokens_override: int | None = None
    output_dir: Path = Path("results/quantization")
    enable_profiling: bool = True
    profiling_interval_seconds: float = 0.5
    experiments: list[QuantizationExperimentSpec]


def load_quantization_matrix(path: Path) -> QuantizationMatrixConfig:
    if not path.exists():
        raise ConfigurationError(f"Quantization matrix config file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        return QuantizationMatrixConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid quantization matrix config at {path}: {exc}") from exc
