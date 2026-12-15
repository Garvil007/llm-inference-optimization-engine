"""ReliabilityConfig: typed settings for a Day 18 reliability-test run, loaded
from YAML (see configs/reliability.yaml). Mirrors loadtest/config.py's load
pattern. Unlike load-test, this suite never targets a running server over
HTTP -- every scenario is driven in-process against a FaultInjectingBackend
(no subprocess, no real model), so the only "hardware" concern is keeping
request counts and concurrency small enough to run quickly and safely.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError

from inference_optimizer.exceptions import ConfigurationError


class ReliabilityConfig(BaseModel):
    prompt: str = "Name one primary color."
    max_tokens: int = 16

    requests_per_scenario: int = 10
    concurrency_per_scenario: int = 4
    request_timeout_seconds: float = 1.0
    """Deliberately short: the suite wants to actually observe timeouts for
    the "hang" scenario within a few seconds, not wait out a production-sized
    timeout. Overridden per-scenario where a shorter/longer value is needed
    (see runner.py's excessive-concurrency and memory-pressure scenarios)."""

    excessive_concurrency_limit: int = 2
    excessive_concurrency_requests: int = 10
    slow_backend_delay_seconds: float = 0.15
    """Per-chunk delay used by the excessive-concurrency and client-cancellation
    scenarios to keep requests in flight long enough to actually overlap --
    without this, fast in-process requests could complete before the next one
    is even issued, making the admission-control behavior untestable."""

    queue_max_size: int = 2
    queue_max_wait_seconds: float = 0.5

    hang_seconds: float = 5.0
    crash_after_chunks: int = 1

    min_available_memory_mb_for_guard_test: float = 10_000_000.0
    """An intentionally absurd floor used only to deterministically trigger the
    memory-pressure guard via an injected fake reading (see
    reliability/runner.py) -- never compared against real available memory,
    so this never actually depends on, or exhausts, host RAM."""

    restart_recovery_requests_before: int = 5
    restart_recovery_requests_after: int = 5

    output_dir: Path = Path("results/reliability")


def load_reliability_config(path: Path) -> ReliabilityConfig:
    if not path.exists():
        raise ConfigurationError(f"Reliability config file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        return ReliabilityConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid reliability config at {path}: {exc}") from exc
