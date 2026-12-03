"""LoadTestConfig: typed settings for a Day 10 load-testing run, loaded from
YAML (see configs/load_test.yaml). Mirrors baseline/config.py's load pattern.

A fixed, repeated prompt is used (not the Day 5 workload dataset) -- the
brief asks for a load-testing *engine* that varies concurrency/arrival rate
against the existing API, not a varied-prompt benchmark; keeping the prompt
fixed isolates concurrency/rate as the only variable under test, same
isolation principle as Day 9's quantization matrix.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError

from inference_optimizer.exceptions import ConfigurationError


class LoadTestConfig(BaseModel):
    base_url: str = "http://127.0.0.1:8000"
    model_config_path: Path = Path("configs/models/qwen2.5-0.5b-instruct.yaml")

    prompt: str = "Name one primary color."
    max_tokens: int | None = None
    tokenizer_repo: str | None = None
    """Defaults to model_config_path's tokenizer when None, same convention
    as baseline/benchmark CLI commands."""

    concurrency_levels: list[int] = [1, 2, 4, 8, 16, 32]
    arrival_rates_per_second: list[float] = [1.0, 2.0, 4.0]

    warmup_seconds: float = 2.0
    steady_seconds: float = 5.0
    cooldown_seconds: float = 2.0

    request_timeout_seconds: float = 30.0
    max_open_loop_inflight: int | None = None
    """Optional cap on simultaneously in-flight open-loop requests -- None
    means genuinely open-loop (arrivals never wait on completions). Set this
    to bound worst-case resource use if a high arrival rate risks overload;
    see loadtest/hardware_limits.py for the analogous closed-loop cap."""
    open_loop_seed: int = 0

    output_dir: Path = Path("results/load_test")


def load_load_test_config(path: Path) -> LoadTestConfig:
    if not path.exists():
        raise ConfigurationError(f"Load test config file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        return LoadTestConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid load test config at {path}: {exc}") from exc
