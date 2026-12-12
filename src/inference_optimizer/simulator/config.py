"""SimulatorConfig: typed settings for a Day 15 workload-simulator run,
loaded from YAML (see configs/simulator.yaml). Mirrors loadtest/config.py's
load pattern.

`duration_mode` ("short"/"long", requirement 5) resolves to a preset
(warmup, steady, cooldown) tuple in trace_builder.py unless explicit
`warmup_seconds`/`steady_seconds`/`cooldown_seconds` overrides are given.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError

from inference_optimizer.exceptions import ConfigurationError
from inference_optimizer.simulator.models import (
    BurstConfig,
    ComparisonConfigSpec,
    DurationMode,
    SimulatorMode,
)
from inference_optimizer.workload.models import Category

DURATION_PRESETS: dict[DurationMode, tuple[float, float, float]] = {
    "short": (2.0, 10.0, 2.0),
    "long": (5.0, 60.0, 5.0),
}
"""(warmup_seconds, steady_seconds, cooldown_seconds) per duration_mode."""


class SimulatorConfig(BaseModel):
    mode: SimulatorMode = "open_loop"
    duration_mode: DurationMode = "short"
    warmup_seconds: float | None = None
    steady_seconds: float | None = None
    cooldown_seconds: float | None = None

    arrival_rate_per_second: float = 2.0
    """Used when mode="open_loop"."""
    concurrency: int = 4
    """Used when mode="closed_loop"."""
    max_inflight: int | None = None

    seed: int = 0
    category_mixture: dict[Category, float] = {
        "short_qa": 0.4,
        "summarization": 0.2,
        "code_generation": 0.2,
        "long_context_qa": 0.2,
    }
    burst: BurstConfig | None = None

    workload_path: Path = Path("data/workloads/prompts_v1.jsonl")
    request_timeout_seconds: float = 30.0
    tokenizer_repo: str | None = None
    profiling_interval_seconds: float = 0.5
    output_dir: Path = Path("results/simulator")

    configs_to_compare: list[ComparisonConfigSpec]


def load_simulator_config(path: Path) -> SimulatorConfig:
    if not path.exists():
        raise ConfigurationError(f"Simulator config file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        return SimulatorConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid simulator config at {path}: {exc}") from exc
