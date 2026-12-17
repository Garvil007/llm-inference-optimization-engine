"""Per-metric baseline-vs-candidate comparison with a variability-aware
regression verdict.

Central tendency: throughput/TTFT/TPOT compare p50 (consistent with
report/variability.py's convention); latency compares p95 specifically, per
Day 20 brief item 5. Each metric's own within-repeat p50/p95 already
aggregates many requests (see benchmark/models.py's MetricStats) -- the
repeat-to-repeat spread this module guards against is a second, independent
source of noise on top of that: did two whole runs differ because the code
got slower, or because this machine's CPU scheduler/thermal state/background
load happened to vary between them?
"""

from __future__ import annotations

from datetime import UTC, datetime

from inference_optimizer.baseline.models import BaselineReport
from inference_optimizer.regression.compatibility import check_compatibility
from inference_optimizer.regression.config import RegressionThresholds
from inference_optimizer.regression.models import (
    MetricComparison,
    MetricName,
    RegressionReport,
    RegressionStatus,
)
from inference_optimizer.report.variability import compute_variability

# (metric name, BenchmarkSummary field, central-tendency stat, improvement
# direction, threshold field on RegressionThresholds, matching
# report/variability.py VariabilityStat label).
_METRIC_SPECS: tuple[tuple[MetricName, str, str, str, str, str], ...] = (
    (
        "throughput_tokens_per_second",
        "throughput_tokens_per_second",
        "p50",
        "higher",
        "throughput_decrease_pct",
        "throughput_tokens_per_second_p50",
    ),
    ("ttft_ms", "ttft_ms", "p50", "lower", "ttft_increase_pct", "ttft_ms_p50"),
    ("tpot_ms", "tpot_ms", "p50", "lower", "tpot_increase_pct", "tpot_ms_p50"),
    (
        "latency_ms_p95",
        "latency_ms",
        "p95",
        "lower",
        "latency_p95_increase_pct",
        "latency_ms_p50",
    ),
)


def _repeat_values(report: BaselineReport, summary_field: str, stat: str) -> list[float]:
    values: list[float] = []
    for repeat in report.repeats:
        value = getattr(getattr(repeat.summary, summary_field), stat)
        if value is not None:
            values.append(value)
    return values


def _median_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    mid = len(sorted_values) // 2
    if len(sorted_values) % 2:
        return sorted_values[mid]
    return (sorted_values[mid - 1] + sorted_values[mid]) / 2


def _compare_metric(
    metric: MetricName,
    summary_field: str,
    stat: str,
    improved_is: str,
    threshold_field: str,
    variability_label: str,
    baseline: BaselineReport,
    candidate: BaselineReport,
    thresholds: RegressionThresholds,
) -> MetricComparison:
    baseline_values = _repeat_values(baseline, summary_field, stat)
    candidate_values = _repeat_values(candidate, summary_field, stat)
    baseline_value = _median_or_none(baseline_values)
    candidate_value = _median_or_none(candidate_values)
    threshold_pct = getattr(thresholds, threshold_field)

    absolute_change: float | None = None
    percent_change: float | None = None
    if baseline_value is not None and candidate_value is not None:
        absolute_change = candidate_value - baseline_value
        if baseline_value != 0:
            percent_change = 100.0 * absolute_change / baseline_value

    exceeds_threshold = False
    if percent_change is not None:
        worsening_pct = percent_change if improved_is == "higher" else -percent_change
        exceeds_threshold = worsening_pct <= -threshold_pct

    baseline_cv: float | None = None
    for stat_entry in compute_variability(baseline):
        if stat_entry.metric == variability_label:
            baseline_cv = stat_entry.coefficient_of_variation
            break

    enough_repeats = len(baseline_values) >= thresholds.min_baseline_repeats_for_confirmation
    can_confirm = (
        exceeds_threshold
        and enough_repeats
        and baseline_cv is not None
        and percent_change is not None
    )
    regression_confirmed = False
    if can_confirm:
        assert baseline_cv is not None and percent_change is not None  # noqa: S101 - narrows for mypy
        noise_band_pct = abs(baseline_cv) * 100.0 * thresholds.noise_multiplier
        regression_confirmed = abs(percent_change) > noise_band_pct

    inconclusive = exceeds_threshold and not regression_confirmed

    return MetricComparison(
        metric=metric,
        baseline_value=baseline_value,
        candidate_value=candidate_value,
        absolute_change=absolute_change,
        percent_change=percent_change,
        improved_is=improved_is,  # type: ignore[arg-type]
        threshold_pct=threshold_pct,
        exceeds_threshold=exceeds_threshold,
        baseline_coefficient_of_variation=baseline_cv,
        regression_confirmed=regression_confirmed,
        inconclusive=inconclusive,
    )


def compare_runs(
    baseline: BaselineReport,
    candidate: BaselineReport,
    thresholds: RegressionThresholds,
) -> RegressionReport:
    compatibility = check_compatibility(baseline, candidate)
    generated_at = datetime.now(UTC).isoformat()

    if not compatibility.compatible:
        return RegressionReport(
            baseline_run_id=baseline.run_metadata.run_id,
            candidate_run_id=candidate.run_metadata.run_id,
            compatibility=compatibility,
            comparisons=[],
            status="incompatible",
            generated_at=generated_at,
        )

    comparisons = [
        _compare_metric(*spec, baseline, candidate, thresholds) for spec in _METRIC_SPECS
    ]

    status: RegressionStatus
    if any(comparison.regression_confirmed for comparison in comparisons):
        status = "regression_confirmed"
    elif any(comparison.inconclusive for comparison in comparisons):
        status = "inconclusive"
    else:
        status = "no_regression"

    return RegressionReport(
        baseline_run_id=baseline.run_metadata.run_id,
        candidate_run_id=candidate.run_metadata.run_id,
        compatibility=compatibility,
        comparisons=comparisons,
        status=status,
        generated_at=generated_at,
    )
