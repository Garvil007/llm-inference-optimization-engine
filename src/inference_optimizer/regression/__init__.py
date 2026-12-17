"""Day 20: reproducible inference performance regression detection.

Compares two already-completed Day 6 baseline runs (BaselineReport JSON
files) for compatibility and per-metric performance regressions, with a
variability-aware verdict that distinguishes a confirmed regression from
ordinary repeat-to-repeat benchmark noise. See docs/regression.md.
"""

from __future__ import annotations

from inference_optimizer.regression.config import RegressionThresholds, load_regression_thresholds
from inference_optimizer.regression.models import RegressionReport
from inference_optimizer.regression.runner import run_regression_check

__all__ = [
    "RegressionReport",
    "RegressionThresholds",
    "load_regression_thresholds",
    "run_regression_check",
]
