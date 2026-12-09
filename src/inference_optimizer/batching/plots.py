"""Day 11 requirement 8: a throughput-vs-p95-latency tradeoff visualization,
one line per experiment (batching configuration) across its concurrency
sweep, so the shape of the tradeoff curve is visible per config, not just a
single number. Uses matplotlib's non-interactive Agg backend, same
convention as quantization/plots.py and loadtest/plots.py.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402 - backend must be set before this import

from inference_optimizer.batching.models import BatchingComparisonRow

_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860"]


def generate_tradeoff_plot(rows: list[BatchingComparisonRow], output_dir: Path) -> Path | None:
    usable = [row for row in rows if row.latency_ms_p95 is not None]
    if len(usable) < 2:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "throughput_vs_latency_by_config.png"

    by_experiment: dict[str, list[BatchingComparisonRow]] = {}
    for row in usable:
        by_experiment.setdefault(f"{row.experiment_id} ({row.params_label})", []).append(row)

    fig, ax = plt.subplots(figsize=(7, 5))
    for index, (label, experiment_rows) in enumerate(sorted(by_experiment.items())):
        experiment_rows.sort(key=lambda r: r.concurrency)
        x: list[float] = []
        y: list[float] = []
        for r in experiment_rows:
            assert r.latency_ms_p95 is not None  # guaranteed by the `usable` filter above
            x.append(r.latency_ms_p95)
            y.append(r.achieved_throughput_requests_per_second)
        color = _COLORS[index % len(_COLORS)]
        ax.plot(x, y, marker="o", color=color, label=label)
        for x_value, y_value, r in zip(x, y, experiment_rows, strict=True):
            ax.annotate(
                f"c={r.concurrency}",
                (x_value, y_value),
                fontsize=7,
                textcoords="offset points",
                xytext=(4, 4),
            )

    ax.set_xlabel("p95 end-to-end latency (ms)")
    ax.set_ylabel("Achieved throughput (req/s)")
    ax.set_title("Batching tradeoff: throughput vs. p95 latency (per config, by concurrency)")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path
