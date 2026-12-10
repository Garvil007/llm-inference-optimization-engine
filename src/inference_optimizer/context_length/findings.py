"""Cache-effect findings and the Day 12 findings Markdown.

build_cache_effect_findings only ever compares two *completed* experiments
that explicitly name each other via ContextLengthExperimentSpec.compare_against
-- it never infers a cache effect from a single experiment's numbers alone,
and never compares experiments at different input_length_target values
(that would confound the cache effect with the length effect).
"""

from __future__ import annotations

from pathlib import Path

from inference_optimizer.context_length.models import (
    CacheEffectFinding,
    ContextLengthComparisonRow,
    ContextLengthExperimentResult,
    ContextLengthMatrixReport,
)


def _first_vs_rest_note(result: ContextLengthExperimentResult) -> str:
    measured = [r for r in result.sequential_requests if not r.is_warmup and r.ttft_ms is not None]
    if len(measured) < 2:
        return "Fewer than 2 measured requests with a TTFT -- no first-vs-rest comparison possible."
    first_ttft = measured[0].ttft_ms
    rest = [r.ttft_ms for r in measured[1:] if r.ttft_ms is not None]
    if not rest:
        return "Only one measured request had a TTFT -- no first-vs-rest comparison possible."
    rest_mean = sum(rest) / len(rest)
    assert first_ttft is not None  # noqa: S101 - guarded by the ttft_ms is not None filter above
    return (
        f"First measured request TTFT={first_ttft:.1f} ms vs. mean of remaining "
        f"{len(rest)} request(s)={rest_mean:.1f} ms."
    )


def build_cache_effect_findings(
    results: list[ContextLengthExperimentResult],
) -> list[CacheEffectFinding]:
    by_id = {result.spec.id: result for result in results}
    findings: list[CacheEffectFinding] = []

    for result in results:
        baseline_id = result.spec.compare_against
        if baseline_id is None or result.status != "completed":
            continue
        baseline = by_id.get(baseline_id)
        if baseline is None or baseline.status != "completed":
            continue
        if baseline.sequential_summary is None or result.sequential_summary is None:
            continue

        own_mean = result.sequential_summary.ttft_ms.mean
        baseline_mean = baseline.sequential_summary.ttft_ms.mean
        speedup = (
            baseline_mean / own_mean
            if own_mean is not None and own_mean > 0 and baseline_mean
            else None
        )

        findings.append(
            CacheEffectFinding(
                experiment_id=result.spec.id,
                baseline_experiment_id=baseline_id,
                experiment_prompt_mode=result.spec.prompt_mode,
                baseline_prompt_mode=baseline.spec.prompt_mode,
                experiment_ttft_ms_mean=own_mean,
                baseline_ttft_ms_mean=baseline_mean,
                speedup_ratio=speedup,
                first_vs_rest_note=_first_vs_rest_note(result),
            )
        )
    return findings


def _format(value: float | None, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if value is not None else "n/a"


def _scaling_table(rows: list[ContextLengthComparisonRow]) -> str:
    if not rows:
        return "No experiment completed the sequential phase.\n"
    header = (
        "| Experiment | Input target | Measured input tokens | TTFT p50 (ms) | "
        "TPOT p50 (ms) | Est. prefill (ms) | Est. decode total (ms) | Decode fraction | "
        "Latency p50 (ms) | Failure rate | Throughput @ concurrency (req/s) | "
        "Peak RSS (MB) | Peak GPU mem (MB) |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    body = "".join(
        f"| {row.experiment_id} | {row.input_length_target} | "
        f"{row.measured_input_tokens if row.measured_input_tokens is not None else 'n/a'} | "
        f"{_format(row.ttft_ms_p50)} | {_format(row.tpot_ms_p50)} | "
        f"{_format(row.estimated_prefill_ms)} | {_format(row.estimated_decode_total_ms)} | "
        f"{_format(row.decode_fraction, 3)} | {_format(row.sequential_latency_ms_p50)} | "
        f"{_format(row.sequential_failure_rate, 3)} | "
        f"{_format(row.throughput_requests_per_second, 3)} | "
        f"{_format(row.peak_process_rss_mb)} | {_format(row.peak_gpu_memory_used_mb)} |\n"
        for row in sorted(rows, key=lambda r: r.input_length_target)
    )
    return header + body


def _prefill_decode_narrative(rows: list[ContextLengthComparisonRow]) -> str:
    scaling_rows = sorted(
        (r for r in rows if r.decode_fraction is not None), key=lambda r: r.input_length_target
    )
    if len(scaling_rows) < 2:
        return (
            "Not enough completed experiments with a measurable decode fraction to "
            "describe a scaling trend.\n"
        )
    first, last = scaling_rows[0], scaling_rows[-1]
    assert first.decode_fraction is not None  # noqa: S101 - guarded by the filter above
    assert last.decode_fraction is not None  # noqa: S101 - guarded by the filter above
    if last.decode_fraction < first.decode_fraction:
        direction = "decode time's share of total sequential latency fell"
    elif last.decode_fraction > first.decode_fraction:
        direction = "decode time's share of total sequential latency rose"
    else:
        direction = "decode time's share of total sequential latency stayed roughly flat"
    lines = [
        f"At input_length_target={first.input_length_target} ({first.measured_input_tokens} "
        f"measured tokens), the estimated decode fraction was {_format(first.decode_fraction, 3)} "
        f"(prefill~={_format(first.estimated_prefill_ms)} ms, "
        f"decode~={_format(first.estimated_decode_total_ms)} ms).",
        f"At input_length_target={last.input_length_target} ({last.measured_input_tokens} "
        f"measured tokens), it was {_format(last.decode_fraction, 3)} "
        f"(prefill~={_format(last.estimated_prefill_ms)} ms, "
        f"decode~={_format(last.estimated_decode_total_ms)} ms).",
        f"So on this run, {direction} as input length grew from "
        f"{first.input_length_target} to {last.input_length_target} tokens -- consistent with "
        "prefill cost scaling with input length while decode cost stays tied to the fixed "
        "output_target_tokens, so prefill's share of total latency should grow as the prompt "
        "gets longer (and vice versa if decode fraction instead grew).",
    ]
    return "\n".join(lines) + "\n"


def _cache_findings_table(findings: list[CacheEffectFinding]) -> str:
    if not findings:
        return "No experiment in this matrix named a `compare_against` baseline.\n"
    header = (
        "| Experiment (mode) | Baseline (mode) | Experiment TTFT mean (ms) | "
        "Baseline TTFT mean (ms) | Speedup | Within-experiment first-vs-rest |\n"
        "|---|---|---|---|---|---|\n"
    )
    body = "".join(
        f"| {f.experiment_id} ({f.experiment_prompt_mode}) | "
        f"{f.baseline_experiment_id} ({f.baseline_prompt_mode}) | "
        f"{_format(f.experiment_ttft_ms_mean)} | {_format(f.baseline_ttft_ms_mean)} | "
        f"{_format(f.speedup_ratio, 3)}x | {f.first_vs_rest_note} |\n"
        for f in findings
    )
    return header + body


def render_findings_markdown(report: ContextLengthMatrixReport) -> str:
    lines: list[str] = [
        "# Day 12: Context Length and KV-Cache Findings",
        "",
        f"Run started at: {report.run_started_at}",
        "",
        "## Scaling table (TTFT/TPOT/latency/throughput/memory vs. input length)",
        "",
        _scaling_table(report.comparison_rows),
        "",
        "## Prefill vs. decode: which dominates at larger contexts",
        "",
        "`estimated_prefill_ms` is TTFT p50 (time to first token: dominated by prompt "
        "processing plus one decode step). `estimated_decode_total_ms` is "
        "TPOT p50 * (output_target_tokens - 1) (the remaining decode steps). This is an "
        "estimate built from already-measured TTFT/TPOT, not a profiler-measured "
        "phase-level split inside llama.cpp -- see comparison.py's docstring.",
        "",
        _prefill_decode_narrative(report.comparison_rows),
        "## KV-cache / prefix-reuse findings",
        "",
        "Each row below compares one experiment against the `compare_against` baseline "
        "named in its config, at the *same* input_length_target, so the only thing that "
        "differs is the cache setting or prompt_mode -- never a length effect. "
        "`experiment_prompt_mode`/`baseline_prompt_mode` show whether the comparison is "
        "`repeated_identical` (same literal text, isolates \"does caching help\" from "
        "\"is the text the same\") or `shared_prefix_unique_suffix` vs. "
        "`unique_per_request` (never byte-identical prompts, isolates genuine prefix-level "
        "KV-cache reuse from any literal-text effect).",
        "",
        _cache_findings_table(report.cache_effect_findings),
        "",
        "## Unsupported / failed experiments",
        "",
    ]
    if report.unsupported_notes:
        lines += [f"- {note}" for note in report.unsupported_notes]
    else:
        lines.append("- None: every configured experiment completed.")
    lines.append("")

    lines += [
        "## Known measurement limitations",
        "",
        "- **Throughput-phase TTFT/latency are a known underestimate**, same root cause "
        "as Day 11's batching module: `/generate/stream` is a Starlette `StreamingResponse` "
        "that withholds HTTP headers until its first body chunk, so "
        "`benchmark/client.py`'s `_consume_sse_stream` (reused by `loadtest/request.py`) "
        "starts its clock after the real wait already happened. "
        "`achieved_throughput_requests_per_second` is unaffected (a request count over "
        "wall-clock `steady_seconds`); the sequential phase's TTFT/TPOT/latency are also "
        "unaffected (no HTTP/SSE layer -- `backend.generate_stream()` is driven directly).",
        "- **Peak GPU memory is device-wide**, not this process's own allocation (Day 8's "
        "limitation, unchanged here) -- see docs/profiling.md.",
        "- **The prefill/decode split is an estimate**, not a measured phase boundary -- see "
        "the section above.",
        "- **The llama.cpp prompt/KV cache (`LlamaRAMCache`/`LlamaDiskCache`) caches an "
        "entire evaluated prompt+completion keyed by its longest shared token prefix** "
        "(verified this session via `llama_cpp/llama.py`'s `_create_completion`), and is a "
        "whole-backend launch setting on this server build -- there is no per-request "
        "`cache_prompt` toggle on `/v1/chat/completions` here, so on/off comparisons in this "
        "matrix are between two separate backend launches, not two requests to the same one.",
        "",
    ]

    return "\n".join(lines)


def write_findings_markdown(report: ContextLengthMatrixReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_findings_markdown(report), encoding="utf-8")
    return path
