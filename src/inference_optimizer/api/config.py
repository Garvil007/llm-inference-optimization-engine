"""API-specific settings, separate from the core Settings (which is about CLI/results
paths, not HTTP serving). Same pydantic-settings pattern, its own env prefix so API
concerns don't collide with CLI/backend env vars.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

_DEFAULT_MODEL_CONFIG = Path("configs/models/qwen2.5-0.5b-instruct.yaml")


class ApiSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="INFERENCE_OPTIMIZER_API_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    backend_type: str = "llama-cpp"
    model_config_path: Path = _DEFAULT_MODEL_CONFIG
    concurrency_limit: int = 4
    default_request_timeout_seconds: float = 120.0
    host: str = "127.0.0.1"
    port: int = 8000

    admission_mode: Literal["reject", "queue"] = "reject"
    """Day 18: "reject" (default) fails immediately past concurrency_limit, same
    as Day 10. "queue" instead holds up to max_queue_size waiting requests."""
    max_queue_size: int = 0
    """Only used when admission_mode="queue". 0 means no queueing capacity --
    every over-limit request is rejected immediately even in queue mode."""
    max_queue_wait_seconds: float = 30.0
    """Only used when admission_mode="queue": a queued request that has not
    gotten a free slot within this many seconds is rejected (bounds worst-case
    queueing latency rather than letting it grow unboundedly)."""

    min_available_memory_mb: float = 0.0
    """Day 18 memory-pressure guard: requests are rejected with 503 when
    available system memory drops below this floor. 0 (default) disables the
    guard -- opt-in, since the right floor depends on the host and model."""


def get_api_settings() -> ApiSettings:
    """Load fresh from the environment on every call (same rationale as get_settings())."""
    return ApiSettings()
