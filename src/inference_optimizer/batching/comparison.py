"""Builds the Day 11 batching comparison table: one row per (experiment,
concurrency level) from a completed experiment's real saturation sweep --
never fabricated for an unavailable experiment or a concurrency level with
zero successful requests to measure.
"""

from __future__ import annotations

import csv
from pathlib import Path

from inference_optimizer.batching.models import (
    BatchingComparisonRow,
    BatchingExperimentResult,
    BatchingExperimentSpec,
)

_CSV_FIELDNAMES = [
    "experiment_id",
    "backend_type",
    "params_label",
    "concurrency",
    "achieved_throughput_requests_per_second",
    "latency_ms_p95",
    "ttft_ms_p50",
    "tpot_ms_p50",
    "failure_rate",
    "empty_output_responses",
    "meets_latency_constraint",
    "peak_process_rss_mb",
    "peak_gpu_memory_used_mb",
]


def params_label(spec: BatchingExperimentSpec) -> str:
    if spec.llama_cpp_batching is not None:
        b = spec.llama_cpp_batching
        return f"n_batch={b.n_batch},n_ubatch={b.n_ubatch},n_threads_batch={b.n_threads_batch}"
    if spec.vllm_batching is not None:
        v = spec.vllm_batching
        return (
            f"max_num_seqs={v.max_num_seqs},max_num_batched_tokens={v.max_num_batched_tokens},"
            f"enable_chunked_prefill={v.enable_chunked_prefill}"
        )
    return "defaults"


def build_comparison_rows(
    results: list[BatchingExperimentResult],
    p95_latency_constraint_ms: float,
) -> list[BatchingComparisonRow]:
    rows: list[BatchingComparisonRow] = []
    for result in results:
        if result.status != "completed":
            continue
        for closed_loop in result.saturation_results:
            summary = closed_loop.summary
            latency_p95 = summary.latency_ms.p95
            meets_constraint = (
                summary.failure_rate == 0.0
                and latency_p95 is not None
                and latency_p95 <= p95_latency_constraint_ms
            )
            rows.append(
                BatchingComparisonRow(
                    experiment_id=result.spec.id,
                    backend_type=result.spec.backend_type,
                    params_label=params_label(result.spec),
                    concurrency=closed_loop.concurrency,
                    achieved_throughput_requests_per_second=(
                        summary.achieved_throughput_requests_per_second
                    ),
                    latency_ms_p95=latency_p95,
                    ttft_ms_p50=summary.ttft_ms.p50,
                    tpot_ms_p50=summary.tpot_ms.p50,
                    failure_rate=summary.failure_rate,
                    empty_output_responses=summary.empty_output_responses,
                    meets_latency_constraint=meets_constraint,
                    peak_process_rss_mb=result.peak_process_rss_mb,
                    peak_gpu_memory_used_mb=result.peak_gpu_memory_used_mb,
                )
            )
    return rows


def write_comparison_csv(rows: list[BatchingComparisonRow], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: getattr(row, field) for field in _CSV_FIELDNAMES})
    return path
