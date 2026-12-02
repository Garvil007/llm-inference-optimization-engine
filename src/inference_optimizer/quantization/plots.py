"""Bar-chart comparisons across quantization experiments, one bar per
completed experiment (never fabricated for unavailable ones). Uses
matplotlib's non-interactive Agg backend, same convention as
report/plots.py. Needs the `report` extra (matplotlib); callers should
catch ImportError and skip plotting -- see quantization/runner.py's CLI
caller in cli/main.py.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402 - backend must be set before this import

from inference_optimizer.quantization.models import QuantizationComparisonRow

_BAR_COLOR = "#4C72B0"

_METRICS: tuple[tuple[str, str, str], ...] = (
    ("latency_ms_p95", "comparison_latency_p95.png", "p95 End-to-End Latency (ms)"),
    ("throughput_tps_p50", "comparison_throughput_p50.png", "p50 Throughput (tokens/sec)"),
    ("peak_process_rss_mb", "comparison_peak_process_rss.png", "Peak Process RSS (MB)"),
    ("peak_gpu_memory_used_mb", "comparison_peak_gpu_memory.png", "Peak GPU Memory Used (MB)"),
)


def _bar_chart(labels: list[str], values: list[float], ylabel: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(4, len(labels) * 1.5), 4))
    ax.bar(labels, values, color=_BAR_COLOR, edgecolor="white")
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def generate_comparison_plots(
    rows: list[QuantizationComparisonRow], output_dir: Path
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = [f"{row.precision_label}\n({row.backend_type})" for row in rows]

    plot_paths: dict[str, Path] = {}
    for field_name, filename, ylabel in _METRICS:
        pairs = [
            (label, value)
            for label, row in zip(labels, rows, strict=True)
            if (value := getattr(row, field_name)) is not None
        ]
        if len(pairs) < 1:
            continue  # nothing measured for this metric across any experiment
        output_path = output_dir / filename
        _bar_chart([p[0] for p in pairs], [p[1] for p in pairs], ylabel, output_path)
        plot_paths[field_name] = output_path
    return plot_paths
