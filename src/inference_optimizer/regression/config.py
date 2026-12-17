"""RegressionThresholds: configurable per-metric regression thresholds,
loaded from YAML (see configs/regression.yaml). Mirrors optimizer/config.py's
load pattern (yaml.safe_load + pydantic validation + ConfigurationError).
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError

from inference_optimizer.exceptions import ConfigurationError


class RegressionThresholds(BaseModel):
    throughput_decrease_pct: float = 10.0
    """A candidate throughput at least this many percent below baseline
    exceeds the threshold (higher throughput is always the improvement
    direction, so only a decrease is checked)."""
    ttft_increase_pct: float = 15.0
    tpot_increase_pct: float = 15.0
    latency_p95_increase_pct: float = 15.0

    noise_multiplier: float = 2.0
    """A percent change exceeding threshold_pct is only "confirmed" (not
    merely "inconclusive") if it also exceeds this many multiples of the
    baseline's own repeat-to-repeat coefficient of variation (as a percent).
    See comparator.py and docs/regression.md."""
    min_baseline_repeats_for_confirmation: int = 2
    """Below this many baseline repeats there is no repeat-to-repeat spread
    to judge noise against, so no metric can be "confirmed" -- only
    "inconclusive" at best. Variability needs >= 2 points by definition
    (report/variability.py)."""


def load_regression_thresholds(path: Path) -> RegressionThresholds:
    if not path.exists():
        raise ConfigurationError(f"Regression thresholds config file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        return RegressionThresholds.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid regression thresholds config at {path}: {exc}") from exc
