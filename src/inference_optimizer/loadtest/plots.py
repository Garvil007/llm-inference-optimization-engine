"""Throughput-vs-p95-latency plot across closed-loop concurrency levels
(requirement 10), plus an arrival-rate-vs-p95-latency/queue-wait plot for the
open-loop runs. Uses matplotlib's non-interactive Agg backend, same
convention as report/plots.py and quantization/plots.py.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402 - backend must be set before this import

from inference_optimizer.loadtest.models import ClosedLoopRunResult, OpenLoopRunResult


def _line_chart(
    x_values: list[float], y_values: list[float], xlabel: str, ylabel: str, output_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x_values, y_values, marker="o", color="#4C72B0")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} vs. {xlabel}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def generate_closed_loop_plot(
    results: list[ClosedLoopRunResult], output_dir: Path
) -> Path | None:
    usable = [
        r
        for r in sorted(results, key=lambda r: r.concurrency)
        if r.summary.achieved_throughput_requests_per_second > 0 and r.summary.latency_ms.p95
    ]
    if len(usable) < 2:
        return None  # not enough points for a meaningful line

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "throughput_vs_latency_p95.png"
    throughput = [r.summary.achieved_throughput_requests_per_second for r in usable]
    latency_p95 = [p95 for r in usable if (p95 := r.summary.latency_ms.p95) is not None]
    _line_chart(
        throughput,
        latency_p95,
        xlabel="Achieved throughput (req/s)",
        ylabel="p95 latency (ms)",
        output_path=output_path,
    )
    return output_path


def generate_open_loop_plot(results: list[OpenLoopRunResult], output_dir: Path) -> Path | None:
    usable = [
        r
        for r in sorted(results, key=lambda r: r.target_arrival_rate_per_second)
        if r.summary.latency_ms.p95
    ]
    if len(usable) < 2:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "arrival_rate_vs_latency_p95.png"
    rates = [r.target_arrival_rate_per_second for r in usable]
    latency_p95 = [p95 for r in usable if (p95 := r.summary.latency_ms.p95) is not None]
    _line_chart(
        rates,
        latency_p95,
        xlabel="Target arrival rate (req/s)",
        ylabel="p95 latency (ms)",
        output_path=output_path,
    )
    return output_path
