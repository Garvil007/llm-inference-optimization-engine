"""Retrieves the recommended configuration (Day 23 brief requirement) by
reading Day 14/17's own `OptimizationRecommendation` from the latest
optimizer report -- never recomputed, for the same reason Day 22's Pareto
section never recomputes the frontier: a different code path could
silently disagree with the optimizer's own answer.
"""

from __future__ import annotations

from pathlib import Path

from inference_optimizer.optimizer.models import OptimizerReport


def get_recommended_config(
    report_path: Path = Path("reports/optimizer/optimizer_report.json"),
) -> tuple[bool, str | None, OptimizerReport | None]:
    """Returns (available, reason_if_unavailable, report)."""
    if not report_path.is_file():
        return False, f"no optimizer report found at {report_path}", None
    try:
        report = OptimizerReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"optimizer report could not be parsed: {exc}", None
    if report.recommendation is None:
        return False, report.no_feasible_explanation or "no recommendation in this report", None
    return True, None, report
