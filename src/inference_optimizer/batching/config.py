"""BatchingMatrixConfig: typed settings for a Day 11 batching benchmark
matrix run, loaded from YAML (see configs/batching_matrix.yaml). Shared
fields are applied identically to every experiment -- same sampled workload
for the low-concurrency phase, same fixed prompt and concurrency levels for
the saturation phase -- so only model_config_path/backend_type/batching
params vary per experiment. Mirrors quantization/config.py's load pattern.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError

from inference_optimizer.batching.models import BatchingExperimentSpec
from inference_optimizer.exceptions import ConfigurationError
from inference_optimizer.workload.models import Category, InputLengthTarget


class BatchingMatrixConfig(BaseModel):
    # Low-concurrency latency phase (fixed workload, concurrency = 1).
    workload_path: Path = Path("data/workloads/prompts_v1.jsonl")
    low_concurrency_sample_count: int = 6
    sample_seed: int = 0
    categories: list[Category] | None = None
    input_length_targets: list[InputLengthTarget] | None = None
    low_concurrency_warmup_count: int = 2
    low_concurrency_repeats: int = 2
    tokenizer_repo: str | None = None
    max_tokens_override: int | None = None

    # Saturation phase (fixed prompt, HTTP concurrency sweep -- reuses Day 10).
    saturation_prompt: str = "Name one primary color."
    concurrency_levels: list[int] = [1, 2, 4, 8]
    saturation_warmup_seconds: float = 1.0
    saturation_steady_seconds: float = 3.0
    saturation_cooldown_seconds: float = 1.0
    request_timeout_seconds: float = 30.0

    # Best-config selection (see findings.py): max throughput among
    # (experiment, concurrency) pairs with zero failures and p95 <= this.
    p95_latency_constraint_ms: float = 5000.0

    output_dir: Path = Path("results/batching")
    profiling_interval_seconds: float = 0.5

    experiments: list[BatchingExperimentSpec]


def load_batching_matrix(path: Path) -> BatchingMatrixConfig:
    if not path.exists():
        raise ConfigurationError(f"Batching matrix config file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        return BatchingMatrixConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid batching matrix config at {path}: {exc}") from exc
