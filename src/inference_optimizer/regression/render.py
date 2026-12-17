"""Markdown + JSON rendering for a RegressionReport. JSON is the full typed
model dumped as-is (model_dump_json); Markdown is a human-readable summary
built from the same data -- no field exists in one that isn't in the other.
"""

from __future__ import annotations

from inference_optimizer.regression.models import MetricComparison, RegressionReport

_METRIC_LABELS: dict[str, str] = {
    "throughput_tokens_per_second": "Throughput (tok/s, p50)",
    "ttft_ms": "TTFT (ms, p50)",
    "tpot_ms": "TPOT (ms, p50)",
    "latency_ms_p95": "Latency p95 (ms)",
}


def render_json(report: RegressionReport) -> str:
    return report.model_dump_json(indent=2)


def _verdict(comparison: MetricComparison) -> str:
    if comparison.regression_confirmed:
        return "REGRESSION"
    if comparison.inconclusive:
        return "INCONCLUSIVE"
    return "ok"


def _fmt(value: float | None, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:.3f}{suffix}"


def render_markdown(report: RegressionReport) -> str:
    lines = [
        "# Regression Report",
        "",
        f"- Baseline run: `{report.baseline_run_id}`",
        f"- Candidate run: `{report.candidate_run_id}`",
        f"- Generated at: {report.generated_at}",
        f"- **Status: {report.status.upper()}**",
        "",
    ]

    if not report.compatibility.compatible:
        lines.append("## Incompatible -- no comparison performed")
        lines.append("")
        lines.append("| Dimension | Baseline | Candidate | Detail |")
        lines.append("|---|---|---|---|")
        for mismatch in report.compatibility.mismatches:
            lines.append(
                f"| {mismatch.dimension} | {mismatch.baseline_value} | "
                f"{mismatch.candidate_value} | {mismatch.detail} |"
            )
        lines.append("")
        return "\n".join(lines)

    lines.append("## Metric comparison")
    lines.append("")
    lines.append(
        "| Metric | Baseline | Candidate | Abs change | % change | Threshold | "
        "Baseline CV | Verdict |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for comparison in report.comparisons:
        lines.append(
            f"| {_METRIC_LABELS[comparison.metric]} | {_fmt(comparison.baseline_value)} | "
            f"{_fmt(comparison.candidate_value)} | {_fmt(comparison.absolute_change)} | "
            f"{_fmt(comparison.percent_change, '%')} | {comparison.threshold_pct:.1f}% | "
            f"{_fmt(comparison.baseline_coefficient_of_variation)} | {_verdict(comparison)} |"
        )
    lines.append("")

    inconclusive = [c for c in report.comparisons if c.inconclusive]
    if inconclusive:
        lines.append("## Inconclusive metrics")
        lines.append(
            "A metric below exceeded its threshold but could not be confirmed as a "
            "real regression -- either the baseline has too few repeats to judge "
            "noise, or the change is within the baseline's own measured "
            "repeat-to-repeat spread. See docs/regression.md."
        )
        lines.append("")
        for comparison in inconclusive:
            lines.append(
                f"- {_METRIC_LABELS[comparison.metric]}: "
                f"{_fmt(comparison.percent_change, '%')} change, "
                f"baseline CV={_fmt(comparison.baseline_coefficient_of_variation)}"
            )
        lines.append("")

    return "\n".join(lines)
