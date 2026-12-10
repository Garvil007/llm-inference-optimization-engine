"""ContextLengthMatrixConfig: typed settings for a Day 12 context-length /
KV-cache benchmark matrix run, loaded from YAML (see
configs/context_length_matrix.yaml). Mirrors batching/config.py's load
pattern -- shared fields apply identically to every experiment (warmup/repeat
counts, the fixed concurrency level for the throughput phase); only each
experiment's input_length_target/prompt_mode/llama_cpp_cache vary.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError

from inference_optimizer.context_length.models import ContextLengthExperimentSpec
from inference_optimizer.exceptions import ConfigurationError


class ContextLengthMatrixConfig(BaseModel):
    tokenizer_repo: str | None = None
    safety_margin: int = 32
    """Tokens reserved below context_limit for the output budget plus a
    margin, same convention as workload/generator.py's DEFAULT_SAFETY_MARGIN."""

    # Sequential (concurrency = 1) latency phase.
    warmup_count: int = 1
    repeats: int = 3

    # Throughput phase: one fixed concurrency level, real HTTP sweep (reuses Day 10).
    concurrency_level: int = 4
    saturation_warmup_seconds: float = 1.0
    saturation_steady_seconds: float = 3.0
    saturation_cooldown_seconds: float = 1.0
    request_timeout_seconds: float = 60.0

    output_dir: Path = Path("results/context_length")
    profiling_interval_seconds: float = 0.5

    experiments: list[ContextLengthExperimentSpec]


def load_context_length_matrix(path: Path) -> ContextLengthMatrixConfig:
    if not path.exists():
        raise ConfigurationError(f"Context length matrix config file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        return ContextLengthMatrixConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(
            f"Invalid context length matrix config at {path}: {exc}"
        ) from exc
