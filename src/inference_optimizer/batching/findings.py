"""Best-config selection and the Day 11 findings Markdown.

select_best_config implements the brief's exact instruction: "the best
observed batching configuration for throughput under a configurable p95
latency constraint, but do not prematurely generalize it to other hardware
or workloads." It picks the max-throughput row among rows that both had zero
request failures and met the configured p95 constraint -- nothing else. If
no row qualifies, it returns None rather than relaxing the constraint to
manufacture an answer.
"""

from __future__ import annotations

from pathlib import Path

from inference_optimizer.batching.comparison import params_label
from inference_optimizer.batching.models import (
    BatchingComparisonRow,
    BatchingMatrixReport,
    BestConfigFinding,
)

_SCOPE_CAVEAT = (
    "Observed on this machine only (see hardware-info / CLAUDE.md's ground-truth "
    "section) with this model, this workload sample, and this concurrency sweep. "
    "Not a general claim about this batching configuration on other hardware, "
    "other model sizes, or other workloads -- re-run this matrix to check any of "
    "those before relying on this result elsewhere."
)


def select_best_config(
    rows: list[BatchingComparisonRow], p95_latency_constraint_ms: float
) -> BestConfigFinding | None:
    qualifying = [row for row in rows if row.meets_latency_constraint]
    if not qualifying:
        return None

    best = max(qualifying, key=lambda row: row.achieved_throughput_requests_per_second)
    return BestConfigFinding(
        experiment_id=best.experiment_id,
        concurrency=best.concurrency,
        params_label=best.params_label,
        achieved_throughput_requests_per_second=best.achieved_throughput_requests_per_second,
        latency_ms_p95=best.latency_ms_p95,
        rationale=(
            f"Highest achieved_throughput_requests_per_second "
            f"({best.achieved_throughput_requests_per_second:.3f} req/s) among rows with zero "
            f"request failures and p95 latency <= {p95_latency_constraint_ms:.0f} ms "
            f"(observed p95: {best.latency_ms_p95:.1f} ms)."
        ),
        scope_caveat=_SCOPE_CAVEAT,
    )


def _format(value: float | None, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if value is not None else "n/a"


def _low_concurrency_table(report: BatchingMatrixReport) -> str:
    completed = [r for r in report.results if r.status == "completed"]
    if not completed:
        return "No experiment completed the low-concurrency phase.\n"

    header = (
        "| Experiment | Params | TTFT p50 (ms) | TPOT p50 (ms) | Latency p95 (ms) | "
        "Failure rate | Peak RSS (MB) | Peak GPU mem (MB) |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    rows: list[str] = []
    for result in completed:
        summary = result.low_concurrency_summary
        if summary is None:
            continue
        rows.append(
            f"| {result.spec.id} | {params_label(result.spec)} | "
            f"{_format(summary.ttft_ms.p50)} | {_format(summary.tpot_ms.p50)} | "
            f"{_format(summary.latency_ms.p95)} | {_format(summary.failure_rate, 3)} | "
            f"{_format(result.peak_process_rss_mb)} | {_format(result.peak_gpu_memory_used_mb)} |"
        )
    return header + "\n".join(rows) + "\n"


def _comparison_table(rows: list[BatchingComparisonRow]) -> str:
    if not rows:
        return "No experiment produced a measurable saturation result -- see Unsupported below.\n"

    header = (
        "| Experiment | Backend | Params | Concurrency | Throughput (req/s) | "
        "p95 Latency (ms) | TTFT p50 (ms) | TPOT p50 (ms) | Failure rate | "
        "Empty outputs | Meets constraint | Peak RSS (MB) | Peak GPU mem (MB) |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    body = "".join(
        f"| {row.experiment_id} | {row.backend_type} | {row.params_label} | "
        f"{row.concurrency} | {_format(row.achieved_throughput_requests_per_second, 3)} | "
        f"{_format(row.latency_ms_p95)} | {_format(row.ttft_ms_p50)} | "
        f"{_format(row.tpot_ms_p50)} | {_format(row.failure_rate, 3)} | "
        f"{row.empty_output_responses} | {row.meets_latency_constraint} | "
        f"{_format(row.peak_process_rss_mb)} | {_format(row.peak_gpu_memory_used_mb)} |\n"
        for row in rows
    )
    return header + body


def render_findings_markdown(report: BatchingMatrixReport) -> str:
    lines: list[str] = [
        "# Day 11: Inference Batching Findings",
        "",
        f"Run started at: {report.run_started_at}",
        f"p95 latency constraint used for best-config selection: "
        f"{report.p95_latency_constraint_ms:.0f} ms",
        "",
        "## Low-concurrency latency (direct, no HTTP layer -- concurrency = 1)",
        "",
        "Measured by driving `backend.generate_stream()` directly, with no "
        "HTTP/SSE layer in between -- unaffected by the saturation-phase "
        "measurement limitation documented below.",
        "",
        _low_concurrency_table(report),
        "",
        "## Comparison table (saturation phase: HTTP concurrency sweep)",
        "",
        "Every row is a real measured result from a completed saturation sweep "
        "on this machine (see `results/batching/<experiment_id>_*` resource "
        "profile artifacts for the raw samples).",
        "",
        _comparison_table(report.comparison_rows),
        "## Validation (configured params vs. what the server actually logged)",
        "",
    ]
    for result in report.results:
        if result.validation is None:
            continue
        lines.append(f"- **{result.spec.id}**: {result.validation.detail}")
    lines.append("")

    lines += ["## Best observed configuration", ""]
    if report.best_config is None:
        lines.append(
            "No (experiment, concurrency) pair met the latency constraint with zero "
            "request failures -- not reporting a best config rather than relaxing "
            "the constraint to manufacture one."
        )
    else:
        best = report.best_config
        lines += [
            f"**{best.experiment_id}** at concurrency **{best.concurrency}** "
            f"({best.params_label}).",
            "",
            best.rationale,
            "",
            f"**Scope:** {best.scope_caveat}",
        ]
    lines.append("")

    lines += ["## Unsupported / failed experiments", ""]
    if report.unsupported_notes:
        lines += [f"- {note}" for note in report.unsupported_notes]
    else:
        lines.append("- None: every configured experiment completed both phases.")
    lines.append("")

    lines += [
        "## Known measurement limitation: saturation-phase TTFT/p95 latency "
        "are underestimated",
        "",
        "Discovered this session by tracing one real request's SSE timing "
        "directly: `/generate/stream` is a Starlette `StreamingResponse`, "
        "which does not send HTTP headers until its body generator produces "
        "its first chunk. `httpx`'s `async with client.stream(...)` therefore "
        "blocks for the *entire* time-to-first-token before the context "
        "manager even returns -- but `_consume_sse_stream` "
        "(`benchmark/client.py`, reused by `loadtest/request.py` for every "
        "saturation request) starts its own `start_perf` clock sample only "
        "*after* that point. The real wait -- the dominant cost -- happens "
        "entirely before either clock in the SSE-consumption path starts "
        "ticking, so `ttft_ms` and `latency_ms` on every saturation-phase "
        "`RequestOutcome` measure only the (near-instantaneous, already-"
        "generated) time to relay an already-complete response, not real "
        "generation time. This is a pre-existing gap in Day 10's "
        "`loadtest`/Day 4's `benchmark.client` SSE timing code, not "
        "introduced by this day's batching work, and out of this day's scope "
        "to fix. **achieved_throughput_requests_per_second is unaffected** "
        "(computed from a count of completed requests over wall-clock "
        "`steady_seconds`, not from these clock samples) and is reliable. "
        "The low-concurrency phase's TTFT/latency are also unaffected -- it "
        "drives `backend.generate_stream()` directly with no HTTP/SSE layer "
        "at all. **Treat `latency_ms_p95`/`ttft_ms_p50` in the comparison "
        "table above as a known underestimate, and `meets_latency_constraint`"
        " accordingly as unreliable** until this is fixed; the best-config "
        "finding below is reported as the matrix computed it, not "
        "suppressed, but should be read with this caveat in mind.",
        "",
    ]

    lines += [
        "## Why llama.cpp and vLLM batching parameters are not compared directly",
        "",
        "llama_cpp.server (pinned 0.3.2, verified this session via "
        "`llama_cpp.server.settings.ModelSettings`'s field signature) exposes "
        "`n_batch`/`n_ubatch`/`n_threads_batch` -- prompt-processing batch sizes and "
        "thread count -- but has no `n_parallel`/slots setting and no continuous-"
        "batching toggle at all. True multi-sequence continuous batching is not "
        "available on this backend build, and is moot regardless because "
        "LlamaCppBackend already serializes every request through an asyncio.Lock "
        "(the Day 10 correctness fix for the shared-context corruption bug). vLLM's "
        "`max_num_seqs`/`max_num_batched_tokens`/`enable_chunked_prefill` genuinely "
        "control continuous batching and scheduling, but vLLM cannot run on this "
        "Windows machine at all (no Linux+CUDA host) -- its experiments are recorded "
        "unavailable, not fabricated. A result from one backend is never presented "
        "as equivalent to the other.",
        "",
    ]

    return "\n".join(lines)


def write_findings_markdown(report: BatchingMatrixReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_findings_markdown(report), encoding="utf-8")
    return path
