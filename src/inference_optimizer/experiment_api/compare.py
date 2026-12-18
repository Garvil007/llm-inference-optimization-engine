"""Compares two completed experiments (Day 23 brief requirement: "Comparing
compatible experiments"). Two experiments of different experiment_type are
never compatible -- a load-test run and a quantization run measure
different things, so there is nothing to diff. For "baseline"/"quantization"
kinds (both `BaselineReport`-shaped), this reuses Day 20's real
`check_compatibility` (model/hardware/workload/backend-version/sampling-
config) rather than re-deriving a weaker check. Other kinds fall back to
"same experiment_type" as the only compatibility signal, stated explicitly
in the response's `reason` field so a caller never mistakes it for the
stronger Day 20 check.
"""

from __future__ import annotations

from inference_optimizer.baseline.models import BaselineReport
from inference_optimizer.experiment_api.metrics import get_metrics
from inference_optimizer.experiment_api.schemas import ExperimentRecord
from inference_optimizer.regression.compatibility import check_compatibility

_BASELINE_SHAPED = {"baseline", "quantization"}

_DIFF_KEYS = ("throughput_tps", "ttft_ms", "tpot_ms", "latency_p95_ms", "failure_rate")


def _kpi_diff(
    metrics_a: dict[str, object], metrics_b: dict[str, object]
) -> dict[str, float | None]:
    kpis_a = metrics_a.get("kpis")
    kpis_b = metrics_b.get("kpis")
    if not isinstance(kpis_a, dict) or not isinstance(kpis_b, dict):
        return {}
    diff: dict[str, float | None] = {}
    for key in _DIFF_KEYS:
        value_a, value_b = kpis_a.get(key), kpis_b.get(key)
        if isinstance(value_a, int | float) and isinstance(value_b, int | float):
            diff[key] = value_b - value_a
        else:
            diff[key] = None
    return diff


def compare_experiments(
    record_a: ExperimentRecord, record_b: ExperimentRecord
) -> tuple[bool, str, dict[str, object], dict[str, object], dict[str, float | None]]:
    """Returns (compatible, reason, metrics_a, metrics_b, diff)."""
    available_a, reason_a, metrics_a = get_metrics(record_a)
    available_b, reason_b, metrics_b = get_metrics(record_b)
    if not available_a or not available_b:
        reason = reason_a if not available_a else reason_b
        return False, f"metrics unavailable: {reason}", metrics_a, metrics_b, {}

    if record_a.experiment_type != record_b.experiment_type:
        return (
            False,
            f"experiment_type differs ({record_a.experiment_type!r} vs "
            f"{record_b.experiment_type!r}) -- not a meaningful comparison",
            metrics_a,
            metrics_b,
            {},
        )

    if record_a.experiment_type in _BASELINE_SHAPED:
        if record_a.report_path is None or record_b.report_path is None:
            return False, "report path missing", metrics_a, metrics_b, {}
        try:
            report_a = BaselineReport.model_validate_json(
                record_a.report_path.read_text(encoding="utf-8")
            )
            report_b = BaselineReport.model_validate_json(
                record_b.report_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as exc:
            return (
                False,
                f"could not re-parse report for compatibility check: {exc}",
                metrics_a,
                metrics_b,
                {},
            )
        result = check_compatibility(report_a, report_b)
        if not result.compatible:
            detail = "; ".join(f"[{m.dimension}] {m.detail}" for m in result.mismatches)
            return False, f"incompatible: {detail}", metrics_a, metrics_b, {}
        return (
            True,
            "compatible (Day 20 model/hardware/workload/backend/sampling check)",
            metrics_a,
            metrics_b,
            _kpi_diff(metrics_a, metrics_b),
        )

    return (
        True,
        f"compatible by weaker check: same experiment_type ({record_a.experiment_type!r}) only "
        "-- no model/hardware/workload equivalence check exists for this experiment_type",
        metrics_a,
        metrics_b,
        _kpi_diff(metrics_a, metrics_b),
    )
