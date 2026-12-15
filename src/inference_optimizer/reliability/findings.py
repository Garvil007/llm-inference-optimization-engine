"""Renders the Day 18 reliability findings document (Markdown) from a real
ReliabilitySuiteReport: one table row per scenario (requests, failures,
rejections, error types, latency) plus the restart/recovery observation,
mirroring loadtest/findings.py's rendering convention.
"""

from __future__ import annotations

from pathlib import Path

from inference_optimizer.reliability.models import ReliabilitySuiteReport, ScenarioResult


def _fmt(value: object, digits: int = 1) -> str:
    return f"{value:.{digits}f}" if isinstance(value, int | float) else "n/a"


def _scenario_table(scenarios: list[ScenarioResult]) -> str:
    header = (
        "| Scenario | Requests | Failed | Rejected | Failure rate | p95 latency (ms) | "
        "Error types |\n"
        "|---|---|---|---|---|---|---|\n"
    )
    rows = "".join(
        f"| {s.scenario} | {s.total_requests} | {s.failed_requests} | {s.rejected_requests} | "
        f"{s.failure_rate:.0%} | {_fmt(s.latency_ms.p95)} | "
        f"{', '.join(f'{k}={v}' for k, v in sorted(s.error_types.items())) or '-'} |\n"
        for s in scenarios
    )
    return header + rows


def _recovery_section(scenarios: list[ScenarioResult]) -> str:
    for scenario in scenarios:
        if scenario.recovery is None:
            continue
        r = scenario.recovery
        time_to_success = (
            f"{r.time_to_first_success_after_recovery_seconds:.3f}s"
            if r.time_to_first_success_after_recovery_seconds is not None
            else "never recovered in this run"
        )
        return (
            "## Restart and recovery\n\n"
            f"- During the fault window: {r.fault_window_failures}/"
            f"{r.fault_window_requests} requests failed.\n"
            f"- After the simulated restart: {r.post_recovery_failures}/"
            f"{r.post_recovery_requests} requests failed.\n"
            f"- Time to first successful request after restart: {time_to_success}.\n"
        )
    return "## Restart and recovery\n\nNo restart/recovery scenario was run.\n"


def render_findings_markdown(report: ReliabilitySuiteReport) -> str:
    lines = [
        "# Day 18: Reliability and Fault-Injection Findings",
        "",
        f"Run started at: {report.run_started_at}",
        "",
        f"Baseline (healthy backend) p95 latency: {_fmt(report.baseline_latency_ms.p95)}ms "
        f"over {report.baseline_latency_ms.count} request(s). Every other scenario's "
        "latency below should be read relative to this baseline, not in isolation.",
        "",
        "## Per-scenario results",
        "",
        _scenario_table(report.scenarios),
        _recovery_section(report.scenarios),
        "",
        "## Overall",
        "",
        f"- Admission-control rejection rate across all scenarios: "
        f"{report.overall_rejection_rate:.1%}.",
        f"- Error types observed: "
        f"{', '.join(f'{k}={v}' for k, v in sorted(report.overall_error_types.items())) or 'none'}"
        ".",
        "",
        "## Known limitations",
        "",
        "- This suite runs entirely in-process against a FaultInjectingBackend "
        "(no subprocess, no real model) -- it validates the API layer's fault "
        "handling (admission control, timeouts, validation, memory guard, "
        "restart recovery), not a real backend's actual failure behavior under "
        "the same conditions. See docs/reliability.md and the `real_backend` "
        "marked integration test for a safe, bounded real-backend check.",
        "- The context-limit guard uses an approximate chars-per-token heuristic, "
        "not the model's real tokenizer -- it can both under- and over-estimate "
        "the true token count near the boundary.",
        "- The memory-pressure guard checks system-wide available memory, not "
        "the backend's actual per-request allocation; it reduces exposure to "
        "OOM, it does not guarantee any specific request would or would not "
        "have exhausted memory.",
        "",
    ]
    return "\n".join(lines)


def write_findings_markdown(report: ReliabilitySuiteReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_findings_markdown(report), encoding="utf-8")
    return path
