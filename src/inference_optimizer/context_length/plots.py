"""Day 12 requirement: graphs showing scaling behavior -- TTFT, TPOT, and
estimated prefill/decode split vs. measured input token length. Uses
matplotlib's non-interactive Agg backend, same convention as
batching/plots.py, quantization/plots.py, and loadtest/plots.py.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402 - backend must be set before this import

from inference_optimizer.context_length.models import ContextLengthComparisonRow


def _usable_rows(rows: list[ContextLengthComparisonRow]) -> list[ContextLengthComparisonRow]:
    usable = [r for r in rows if r.measured_input_tokens is not None]
    usable.sort(key=lambda r: r.measured_input_tokens)  # type: ignore[arg-type,return-value]
    return usable


def generate_ttft_tpot_plot(
    rows: list[ContextLengthComparisonRow], output_dir: Path
) -> Path | None:
    usable = [r for r in _usable_rows(rows) if r.ttft_ms_p50 is not None]
    if len(usable) < 2:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "ttft_tpot_vs_input_length.png"

    x = [r.measured_input_tokens for r in usable]
    ttft = [r.ttft_ms_p50 for r in usable]
    tpot = [r.tpot_ms_p50 for r in usable]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(x, ttft, marker="o", color="#4C72B0")
    ax1.set_xlabel("Measured input tokens")
    ax1.set_ylabel("TTFT p50 (ms)")
    ax1.set_title("Time to first token vs. input length")

    ax2.plot(x, tpot, marker="o", color="#DD8452")
    ax2.set_xlabel("Measured input tokens")
    ax2.set_ylabel("TPOT p50 (ms)")
    ax2.set_title("Time per output token vs. input length")

    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


def generate_prefill_decode_plot(
    rows: list[ContextLengthComparisonRow], output_dir: Path
) -> Path | None:
    usable = [r for r in _usable_rows(rows) if r.estimated_prefill_ms is not None]
    if len(usable) < 2:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "prefill_vs_decode_vs_input_length.png"

    x: list[int] = [r.measured_input_tokens for r in usable if r.measured_input_tokens is not None]
    prefill = [r.estimated_prefill_ms or 0.0 for r in usable]
    decode = [r.estimated_decode_total_ms or 0.0 for r in usable]
    widths = [v * 0.15 for v in x]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x, prefill, width=widths, label="Estimated prefill", color="#4C72B0")
    ax.bar(
        x,
        decode,
        width=widths,
        bottom=prefill,
        label="Estimated decode total",
        color="#55A868",
    )
    ax.set_xlabel("Measured input tokens")
    ax.set_ylabel("Estimated time (ms)")
    ax.set_title("Estimated prefill vs. decode time by input length")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


def generate_throughput_memory_plot(
    rows: list[ContextLengthComparisonRow], output_dir: Path
) -> Path | None:
    usable = [
        r
        for r in _usable_rows(rows)
        if r.throughput_requests_per_second is not None or r.peak_process_rss_mb is not None
    ]
    if len(usable) < 2:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "throughput_memory_vs_input_length.png"

    x: list[int] = [r.measured_input_tokens for r in usable if r.measured_input_tokens is not None]
    throughput = [r.throughput_requests_per_second or 0.0 for r in usable]
    rss = [r.peak_process_rss_mb or 0.0 for r in usable]

    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(x, throughput, marker="o", color="#C44E52", label="Throughput @ fixed concurrency")
    ax1.set_xlabel("Measured input tokens")
    ax1.set_ylabel("Throughput (req/s)", color="#C44E52")
    ax1.tick_params(axis="y", labelcolor="#C44E52")

    ax2 = ax1.twinx()
    ax2.plot(x, rss, marker="s", color="#8172B2", label="Peak process RSS (MB)")
    ax2.set_ylabel("Peak process RSS (MB)", color="#8172B2")
    ax2.tick_params(axis="y", labelcolor="#8172B2")

    ax1.set_title("Throughput and process memory vs. input length")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


def generate_all_plots(rows: list[ContextLengthComparisonRow], output_dir: Path) -> dict[str, Path]:
    plots: dict[str, Path] = {}
    if (path := generate_ttft_tpot_plot(rows, output_dir)) is not None:
        plots["ttft_tpot"] = path
    if (path := generate_prefill_decode_plot(rows, output_dir)) is not None:
        plots["prefill_decode"] = path
    if (path := generate_throughput_memory_plot(rows, output_dir)) is not None:
        plots["throughput_memory"] = path
    return plots
