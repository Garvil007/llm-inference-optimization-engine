"""Typed schemas for Day 20 regression detection: compatibility checks between
a baseline and candidate run, per-metric comparisons, and the overall report.

Reuses Day 6's BaselineReport unchanged as the input on both sides (a
regression check compares two already-completed baseline runs; it never runs
inference itself). RunMetadata.run_id (baseline/metadata.py, a uuid4 minted
once at run time and never mutated) is the immutable run identifier the brief
asks for -- no new identifier scheme was needed.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

CompatibilityDimension = Literal[
    "model", "hardware", "workload", "backend_version", "sampling_config"
]

MetricName = Literal[
    "throughput_tokens_per_second", "ttft_ms", "tpot_ms", "latency_ms_p95"
]


class CompatibilityMismatch(BaseModel):
    dimension: CompatibilityDimension
    baseline_value: str
    candidate_value: str
    detail: str


class CompatibilityResult(BaseModel):
    compatible: bool
    mismatches: list[CompatibilityMismatch] = []


class MetricComparison(BaseModel):
    metric: MetricName
    baseline_value: float | None
    candidate_value: float | None
    absolute_change: float | None
    """candidate - baseline, in the metric's native unit. None if either side
    is unavailable (never computed as 0 - value)."""
    percent_change: float | None
    """100 * (candidate - baseline) / baseline. None if baseline_value is None
    or 0 (division is undefined, never silently skipped as 0%)."""
    improved_is: Literal["higher", "lower"]
    """Whether a higher or lower value is the improvement direction for this
    metric -- throughput improves upward, every latency metric improves
    downward. Needed so the same comparison code doesn't hardcode direction."""
    threshold_pct: float
    """The configured regression threshold for this metric, as a percentage
    in the "worse" direction."""
    exceeds_threshold: bool
    """percent_change crossed threshold_pct in the worsening direction.
    Distinct from `regression_confirmed` below: a threshold crossing on a
    single repeat's p50 may still be within the baseline's own measured
    repeat-to-repeat noise."""
    baseline_coefficient_of_variation: float | None
    """Repeat-to-repeat CV of the baseline's own measurements for this
    metric (reuses report/variability.py). None if the baseline has fewer
    than 2 repeats -- there is then no noise band to compare against, and
    this metric's verdict is capped at "inconclusive", never "confirmed"."""
    regression_confirmed: bool
    """True only when exceeds_threshold is True AND the baseline has >= 2
    repeats AND the percent change exceeds a multiple of the baseline's own
    coefficient of variation (see comparator.py's _EXCEEDS_NOISE_MULTIPLIER).
    A threshold crossing with insufficient repeats to judge noise is reported
    as exceeds_threshold=True, regression_confirmed=False, and surfaced in
    `inconclusive_metrics`, never silently upgraded or dropped."""
    inconclusive: bool
    """True when exceeds_threshold is True but regression_confirmed is False
    -- a possible regression that repeat-count/variability data cannot
    confirm or rule out. See docs/regression.md's noise-vs-regression section."""


RegressionStatus = Literal["incompatible", "no_regression", "inconclusive", "regression_confirmed"]


class RegressionReport(BaseModel):
    baseline_run_id: str
    candidate_run_id: str
    compatibility: CompatibilityResult
    comparisons: list[MetricComparison] = []
    status: RegressionStatus
    generated_at: str
