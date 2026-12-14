"""EvalConfig: typed settings for a Day 16 evaluation run, loaded from YAML
(see configs/evaluation.yaml). Mirrors baseline/config.py's load pattern.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ValidationError

from inference_optimizer.exceptions import ConfigurationError


class EvalModelSpec(BaseModel):
    label: str
    """Short identifier for this model+backend combination, used as the
    EvalRunReport's `label` and as the key the regression comparison looks
    `reference_label`/`candidate_label` up by."""
    model_config_path: Path
    backend_type: Literal["llama-cpp", "vllm"] = "llama-cpp"


class EvalConfig(BaseModel):
    dataset_path: Path = Path("data/eval/eval_v1.jsonl")
    output_dir: Path = Path("results/eval")
    models: list[EvalModelSpec]
    temperature: float = 0.0
    """Deterministic by default -- generation settings only vary per model
    when a model's own config requires it."""
    top_p: float = 1.0
    seed: int = 42
    max_tokens: int = 256
    coding_timeout_seconds: float = 5.0
    regression_threshold: float = 0.10
    """Minimum accuracy-point drop (0-1) to flag a task as a regression on
    magnitude alone, independent of the confidence-interval check."""
    reference_label: str | None = None
    candidate_label: str | None = None
    """When both are set, `evaluate` also runs the reference-vs-candidate
    regression comparison after scoring every model in `models`."""


def load_eval_config(path: Path) -> EvalConfig:
    if not path.exists():
        raise ConfigurationError(f"Evaluation config file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        return EvalConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid evaluation config at {path}: {exc}") from exc
