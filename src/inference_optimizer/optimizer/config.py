"""OptimizerSearchConfig: typed settings for a Day 14 configuration-optimizer
run, loaded from YAML (see configs/optimizer_search.yaml). Mirrors
quantization/config.py's and batching/config.py's load pattern.

The four choice lists (quantization/batching/cache/context) plus
concurrency_levels define the search space; search_space.py crosses them
into OptimizerCandidateSpec grid points and applies compatibility rejection
and the max_combinations cap.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError

from inference_optimizer.exceptions import ConfigurationError
from inference_optimizer.optimizer.models import (
    BatchingChoice,
    CacheChoice,
    ContextChoice,
    OptimizerConstraints,
    QualityGateConfig,
    QuantizationChoice,
)


class OptimizerSearchConfig(BaseModel):
    workload_path: Path = Path("data/workloads/prompts_v1.jsonl")
    sample_seed: int = 0
    tokenizer_repo: str | None = None

    saturation_warmup_seconds: float = 1.0
    saturation_steady_seconds: float = 3.0
    saturation_cooldown_seconds: float = 1.0
    request_timeout_seconds: float = 30.0

    repeats: int = 2
    """Independent experiment repetitions per candidate (Day 14 requirement
    6) -- each repeat is a full closed-loop run at the candidate's
    concurrency level, never a single run assumed representative."""
    max_combinations: int = 24
    """Hard cap on the number of candidates accepted after compatibility
    filtering (Day 14 requirement "small configurable number of
    combinations"). Exceeding it raises ConfigurationError rather than
    silently truncating the grid -- see search_space.py."""

    profiling_interval_seconds: float = 0.5
    output_dir: Path = Path("results/optimizer")

    quantization_choices: list[QuantizationChoice]
    batching_choices: list[BatchingChoice]
    cache_choices: list[CacheChoice]
    context_choices: list[ContextChoice]
    concurrency_levels: list[int]

    constraints: OptimizerConstraints = OptimizerConstraints()

    quality: QualityGateConfig | None = None
    """Day 17 optional quality gate. None means quality gating was not
    configured for this run -- OptimizerReport.quality_gate stays None too,
    stated explicitly, never implying quality was checked and passed."""


def load_optimizer_config(path: Path) -> OptimizerSearchConfig:
    if not path.exists():
        raise ConfigurationError(f"Optimizer search config file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        return OptimizerSearchConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid optimizer search config at {path}: {exc}") from exc
