"""Day 25 brief item 10: "Generate optimization recommendations and
reports." Ranks only *completed* choices (never a failed/unavailable one)
by mean successful-steady-phase throughput across their concurrency sweep,
among those satisfying the configured p95-latency/failure-rate
constraints -- same "best observed ... within this tested search space"
framing Day 14's optimizer already established, not a claim of global
optimality. When nothing is feasible, names every violated constraint
instead of staying silent, same Day 14 convention."""

from __future__ import annotations

from pathlib import Path
from statistics import mean

from pydantic import BaseModel

from inference_optimizer.baseline.models import BaselineReport
from inference_optimizer.experiment_suite.config import ExperimentSuiteConfig
from inference_optimizer.experiment_suite.state import SuiteState
from inference_optimizer.experiment_suite.sweep import SweepReport


class ConstraintViolation(BaseModel):
    choice_id: str
    kind: str
    detail: str


class SuiteRecommendation(BaseModel):
    choice_id: str
    mean_throughput_tokens_per_second: float | None
    worst_p95_latency_ms: float | None
    rationale: str


class SuiteReport(BaseModel):
    run_id: str
    readiness_ok: bool
    readiness_issues: list[str]
    choice_summaries: list[dict[str, object]]
    constraint_violations: list[ConstraintViolation]
    recommendation: SuiteRecommendation | None
    no_recommendation_reason: str | None


def _sweep_metrics(sweep_path: str | None) -> tuple[float | None, float | None, float | None]:
    """Returns (mean successful throughput req/s across levels, worst p95
    latency ms, worst failure rate) from a written SweepReport JSON, or
    (None, None, None) if no sweep was run for this choice."""
    if sweep_path is None:
        return None, None, None
    sweep = SweepReport.model_validate_json(Path(sweep_path).read_text(encoding="utf-8"))
    if sweep.status != "completed" or not sweep.runs:
        return None, None, None

    throughputs = [run.summary.achieved_throughput_requests_per_second for run in sweep.runs]
    p95s = [
        run.summary.latency_ms.p95 for run in sweep.runs if run.summary.latency_ms.p95 is not None
    ]
    failure_rates = [run.summary.failure_rate for run in sweep.runs]

    return (
        mean(throughputs) if throughputs else None,
        max(p95s) if p95s else None,
        max(failure_rates) if failure_rates else None,
    )


def _baseline_metrics(baseline_path: str | None) -> tuple[float | None, float | None, float | None]:
    """Fallback used when `run_concurrency_sweep` is disabled (or a sweep is
    otherwise unavailable): mean throughput / worst p95 latency / worst
    failure rate across the baseline's own repeats (concurrency=1, so less
    informative under load than a real sweep, but still a real measurement
    -- never fabricated -- rather than leaving every completed choice
    unranked just because no sweep exists."""
    if baseline_path is None:
        return None, None, None
    baseline = BaselineReport.model_validate_json(Path(baseline_path).read_text(encoding="utf-8"))
    if baseline.status != "completed" or not baseline.repeats:
        return None, None, None

    throughputs = [
        r.summary.throughput_tokens_per_second.mean
        for r in baseline.repeats
        if r.summary.throughput_tokens_per_second.mean is not None
    ]
    p95s = [
        r.summary.latency_ms.p95 for r in baseline.repeats if r.summary.latency_ms.p95 is not None
    ]
    failure_rates = [r.summary.failure_rate for r in baseline.repeats]

    return (
        mean(throughputs) if throughputs else None,
        max(p95s) if p95s else None,
        max(failure_rates) if failure_rates else None,
    )


def build_suite_report(
    config: ExperimentSuiteConfig, state: SuiteState, run_dir: Path
) -> SuiteReport:
    del run_dir
    choice_summaries: list[dict[str, object]] = []
    violations: list[ConstraintViolation] = []
    candidates: list[tuple[str, float | None, float | None]] = []

    for choice_result in state.choice_results:
        throughput, worst_p95, worst_failure_rate = _sweep_metrics(choice_result.sweep_report_path)
        metrics_source = "concurrency_sweep"
        if throughput is None:
            throughput, worst_p95, worst_failure_rate = _baseline_metrics(
                choice_result.baseline_report_path
            )
            metrics_source = "baseline (no sweep data)"
        choice_summaries.append(
            {
                "choice_id": choice_result.choice_id,
                "status": choice_result.status,
                "error": choice_result.error,
                "metrics_source": metrics_source,
                "mean_throughput_requests_per_second": throughput,
                "worst_p95_latency_ms": worst_p95,
                "worst_failure_rate": worst_failure_rate,
                "baseline_report_path": choice_result.baseline_report_path,
                "sweep_report_path": choice_result.sweep_report_path,
                "eval_report_path": choice_result.eval_report_path,
            }
        )

        if choice_result.status != "completed":
            continue

        if (
            config.max_p95_latency_ms is not None
            and worst_p95 is not None
            and worst_p95 > config.max_p95_latency_ms
        ):
            violations.append(
                ConstraintViolation(
                    choice_id=choice_result.choice_id,
                    kind="p95_latency",
                    detail=f"{worst_p95:.1f}ms > max {config.max_p95_latency_ms:.1f}ms",
                )
            )
            continue
        if (
            config.max_failure_rate is not None
            and worst_failure_rate is not None
            and worst_failure_rate > config.max_failure_rate
        ):
            violations.append(
                ConstraintViolation(
                    choice_id=choice_result.choice_id,
                    kind="failure_rate",
                    detail=f"{worst_failure_rate:.3f} > max {config.max_failure_rate:.3f}",
                )
            )
            continue

        candidates.append((choice_result.choice_id, throughput, worst_p95))

    recommendation = None
    no_recommendation_reason = None
    feasible = [c for c in candidates if c[1] is not None]
    if feasible:
        best = max(feasible, key=lambda c: c[1] or 0.0)
        recommendation = SuiteRecommendation(
            choice_id=best[0],
            mean_throughput_tokens_per_second=best[1],
            worst_p95_latency_ms=best[2],
            rationale=(
                f"Highest measured mean successful throughput "
                f"({best[1]:.3f} req/s) among completed choices satisfying "
                "the configured constraints, within this suite run's tested "
                "quantization_choices -- not a claim of global optimality."
            ),
        )
    else:
        no_recommendation_reason = (
            "No completed choice satisfied the configured constraints "
            f"({len(violations)} violation(s)); see constraint_violations."
            if violations
            else "No quantization choice completed with sweep throughput data."
        )

    return SuiteReport(
        run_id=state.run_id,
        readiness_ok=bool(state.readiness_ok),
        readiness_issues=state.readiness_issues,
        choice_summaries=choice_summaries,
        constraint_violations=violations,
        recommendation=recommendation,
        no_recommendation_reason=no_recommendation_reason,
    )


def write_suite_report(report: SuiteReport, run_dir: Path) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "suite_report.json"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    md_path = run_dir / "suite_report.md"
    lines = [
        f"# Experiment suite report: {report.run_id}",
        "",
        f"Readiness: {'OK' if report.readiness_ok else 'FAILED'}",
    ]
    for issue in report.readiness_issues:
        lines.append(f"- {issue}")
    lines.append("")
    lines.append("## Per-choice results")
    for summary in report.choice_summaries:
        lines.append(f"- **{summary['choice_id']}**: {summary['status']}")
        if summary.get("error"):
            lines.append(f"  - error: {summary['error']}")
        if summary.get("mean_throughput_requests_per_second") is not None:
            lines.append(
                f"  - mean throughput: {summary['mean_throughput_requests_per_second']:.3f} "
                f"req/s (source: {summary.get('metrics_source')})"
            )
        if summary.get("worst_p95_latency_ms") is not None:
            lines.append(f"  - worst p95 latency: {summary['worst_p95_latency_ms']:.1f}ms")
    lines.append("")
    lines.append("## Recommendation")
    if report.recommendation is not None:
        rec = report.recommendation
        lines.append(f"**{rec.choice_id}** -- {rec.rationale}")
    else:
        lines.append(report.no_recommendation_reason or "No recommendation.")
    if report.constraint_violations:
        lines.append("")
        lines.append("## Constraint violations")
        for violation in report.constraint_violations:
            lines.append(f"- {violation.choice_id} [{violation.kind}]: {violation.detail}")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path
