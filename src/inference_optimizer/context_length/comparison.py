"""Builds the Day 12 context-length comparison table: one row per completed
experiment, with an estimated prefill/decode split.

The prefill/decode split is an *estimate*, not a profiler-measured
phase-level breakdown: this project has no instrumentation inside llama.cpp
itself (no access to its internal prompt-eval vs. token-eval timers from the
outside), so it is derived from already-measured quantities --
ttft_ms_p50 (time to first token, dominated by prompt processing/prefill plus
one decode step) and tpot_ms_p50 * (output_tokens - 1) (the remaining decode
steps) -- and labeled as an estimate throughout, never presented as a
directly measured split.
"""

from __future__ import annotations

from inference_optimizer.context_length.models import (
    ContextLengthComparisonRow,
    ContextLengthExperimentResult,
)


def _estimate_prefill_decode(
    ttft_ms_p50: float | None, tpot_ms_p50: float | None, output_target_tokens: int
) -> tuple[float | None, float | None, float | None]:
    if ttft_ms_p50 is None:
        return None, None, None
    decode_total = (
        tpot_ms_p50 * max(output_target_tokens - 1, 0) if tpot_ms_p50 is not None else None
    )
    if decode_total is None:
        return ttft_ms_p50, None, None
    total = ttft_ms_p50 + decode_total
    decode_fraction = decode_total / total if total > 0 else None
    return ttft_ms_p50, decode_total, decode_fraction


def build_comparison_rows(
    results: list[ContextLengthExperimentResult], concurrency_level: int
) -> list[ContextLengthComparisonRow]:
    rows: list[ContextLengthComparisonRow] = []
    for result in results:
        if result.status != "completed" or result.sequential_summary is None:
            continue
        summary = result.sequential_summary
        prefill_ms, decode_ms, decode_fraction = _estimate_prefill_decode(
            summary.ttft_ms.p50, summary.tpot_ms.p50, result.spec.output_target_tokens
        )

        throughput_rps: float | None = None
        throughput_failure_rate: float | None = None
        if result.throughput_result is not None:
            throughput_rps = (
                result.throughput_result.summary.achieved_throughput_requests_per_second
            )
            throughput_failure_rate = result.throughput_result.summary.failure_rate

        rows.append(
            ContextLengthComparisonRow(
                experiment_id=result.spec.id,
                input_length_target=result.spec.input_length_target,
                measured_input_tokens=(
                    result.prompt_detail.measured_tokens if result.prompt_detail else None
                ),
                ttft_ms_p50=summary.ttft_ms.p50,
                tpot_ms_p50=summary.tpot_ms.p50,
                estimated_prefill_ms=prefill_ms,
                estimated_decode_total_ms=decode_ms,
                decode_fraction=decode_fraction,
                sequential_latency_ms_p50=summary.latency_ms.p50,
                sequential_failure_rate=summary.failure_rate,
                concurrency=concurrency_level if result.throughput_result is not None else None,
                throughput_requests_per_second=throughput_rps,
                throughput_failure_rate=throughput_failure_rate,
                peak_process_rss_mb=result.peak_process_rss_mb,
                peak_gpu_memory_used_mb=result.peak_gpu_memory_used_mb,
            )
        )
    return rows
