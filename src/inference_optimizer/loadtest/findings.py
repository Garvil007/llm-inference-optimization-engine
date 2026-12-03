"""Renders the Day 10 technical findings document (Markdown) from a real
LoadTestReport: closed-loop throughput-vs-p95-latency table, open-loop
arrival-rate table, the saturation finding, hardware-aware clamping notes,
and an explanation of how server batching, client concurrency, and arrival
rate differ. Every number comes from a completed, measured run -- never
fabricated for a hardware-skipped level.
"""

from __future__ import annotations

from pathlib import Path

from inference_optimizer.loadtest.comparison import detect_saturation, throughput_vs_latency_table
from inference_optimizer.loadtest.models import LoadTestReport

_CONCEPTS_SECTION = """\
## Server batching, client concurrency, and arrival rate

These three are independent and easy to conflate:

- **Client concurrency** (this run's closed-loop axis) is how many requests
  the *client* keeps simultaneously in flight. It says nothing about what the
  server does with them -- it could serve them one at a time, in parallel
  worker threads, or batched together.
- **Server batching** is a *server-side* technique: grouping multiple
  in-flight requests' forward passes together (e.g. continuous batching in
  vLLM/TGI) so the backend's compute is shared across requests instead of
  repeated per request. This project's API (`api/concurrency.py`) does **not**
  batch -- it is a hard admission limiter (`ConcurrencyLimiter`) that either
  lets a request straight through to the backend or rejects it with 429; the
  llama.cpp backend behind it serves whatever gets through on its own terms
  (see docs/load_testing.md's measurement limitations for what that means on
  this CPU-only machine). Raising client concurrency therefore does not
  create batching here -- it only changes how many requests are competing for
  the same unbatched backend at once.
- **Arrival rate** (this run's open-loop axis) is how fast new requests show
  up, independent of how many are still being served. A closed-loop test with
  concurrency=8 and a slow backend self-limits its own request rate (each of
  the 8 clients waits for its turn); an open-loop test at 8 req/s keeps
  sending at that rate even if the backend falls behind, which is what
  actually happens to a production server under real, independent client
  traffic -- see Schroeder et al.'s "closed, open, and partly-open loop
  request systems" distinction, which this engine implements directly.
"""


def _fmt(value: object, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if isinstance(value, int | float) else "n/a"


def _closed_loop_table(report: LoadTestReport) -> str:
    rows = throughput_vs_latency_table(report.closed_loop_results)
    if not rows:
        return "No closed-loop run produced steady-state data.\n"
    header = (
        "| Concurrency | Achieved throughput (req/s) | p95 latency (ms) | "
        "TTFT p50 (ms) | Failure rate | Empty-output responses |\n"
        "|---|---|---|---|---|---|\n"
    )
    body = "".join(
        f"| {row['concurrency']} | {_fmt(row['achieved_throughput_req_s'])} | "
        f"{_fmt(row['latency_p95_ms'], 1)} | {_fmt(row['ttft_p50_ms'], 1)} | "
        f"{row['failure_rate']:.2%} | "
        f"{row['empty_output_responses']}/{row['measured_requests']} |\n"
        for row in rows
    )
    return header + body


def _open_loop_table(report: LoadTestReport) -> str:
    if not report.open_loop_results:
        return "No open-loop runs configured.\n"
    header = (
        "| Target rate (req/s) | Achieved rate (req/s) | p95 latency (ms) | "
        "Mean queue wait (ms) | Failure rate | Empty-output responses |\n"
        "|---|---|---|---|---|---|\n"
    )
    rows = []
    for result in sorted(report.open_loop_results, key=lambda r: r.target_arrival_rate_per_second):
        steady = [o for o in result.outcomes if o.phase == "steady"]
        waits = [o.queue_wait_ms for o in steady if o.queue_wait_ms is not None]
        mean_wait = sum(waits) / len(waits) if waits else None
        rows.append(
            f"| {result.target_arrival_rate_per_second:.2f} | "
            f"{result.achieved_arrival_rate_per_second:.2f} | "
            f"{_fmt(result.summary.latency_ms.p95, 1)} | {_fmt(mean_wait)} | "
            f"{result.summary.failure_rate:.2%} | "
            f"{result.summary.empty_output_responses}/{result.summary.measured_requests} |\n"
        )
    return header + "".join(rows)


def _backend_concurrency_bug_warning(report: LoadTestReport) -> list[str]:
    total_empty = sum(r.summary.empty_output_responses for r in report.closed_loop_results) + sum(
        r.summary.empty_output_responses for r in report.open_loop_results
    )
    if total_empty == 0:
        return []
    return [
        "## WARNING: backend concurrency-safety bug observed",
        "",
        f"{total_empty} otherwise-\"successful\" request(s) in this run returned zero "
        "generated tokens (empty completions) -- see the \"Empty-output responses\" "
        "column above. This was confirmed by direct reproduction outside this engine: "
        "sending 4 genuinely concurrent requests to this project's llama.cpp backend "
        "produced one HTTP 500 and the rest hung past their timeout. **This is a "
        "backend correctness bug under concurrency, not a performance effect** -- the "
        "`achieved_throughput_requests_per_second` figures above count these as "
        "successful, so they overstate real generation throughput wherever this count "
        "is nonzero. See docs/load_testing.md's measurement limitations.",
        "",
    ]


def render_findings_markdown(report: LoadTestReport) -> str:
    saturation = detect_saturation(report.closed_loop_results)
    lines: list[str] = [
        "# Day 10: Concurrent Load Testing Findings",
        "",
        f"Run started at: {report.run_started_at}",
        "",
        *_backend_concurrency_bug_warning(report),
        "## Closed-loop: throughput vs. p95 latency",
        "",
        _closed_loop_table(report),
        "## Open-loop: arrival rate vs. p95 latency and queue wait",
        "",
        _open_loop_table(report),
        "## Saturation finding",
        "",
    ]

    if saturation.observed:
        lines.append(
            f"**Observed at concurrency {saturation.concurrency_level}.** {saturation.detail}"
        )
    else:
        lines.append(f"**Not observed in this run's data.** {saturation.detail}")
    lines.append("")

    if report.hardware_skipped_concurrency_levels:
        lines += ["## Hardware-aware limits applied", ""]
        lines += [
            f"- concurrency {int(note.requested_value)}: {note.reason}"
            for note in report.hardware_skipped_concurrency_levels
        ]
        lines.append("")
    else:
        lines += [
            "## Hardware-aware limits applied",
            "",
            "None of the configured concurrency levels exceeded this run's hardware "
            "safety ceiling (see loadtest/hardware_limits.py) -- all were tested.",
            "",
        ]

    lines.append(_CONCEPTS_SECTION)
    return "\n".join(lines)


def write_findings_markdown(report: LoadTestReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_findings_markdown(report), encoding="utf-8")
    return path
