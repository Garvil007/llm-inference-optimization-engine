"""Plotly visualization of a ProfilerReport: CPU%, memory, and (when a GPU was
detected) GPU utilization/memory/power over time, written as a standalone
interactive HTML file. GPU traces are omitted entirely -- not drawn as a flat
zero line -- when no GPU was detected, so the plot never implies a
measurement that doesn't exist. Requires the `profiling` extra (plotly);
callers that don't have it installed should catch ImportError and skip
plotting rather than fail the whole run (see baseline/runner.py).
"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from inference_optimizer.profiler.models import ProfilerReport

_MIN_SAMPLES_FOR_A_PLOT = 2


def build_resource_plot(report: ProfilerReport, output_path: Path) -> Path | None:
    if len(report.samples) < _MIN_SAMPLES_FOR_A_PLOT:
        return None

    start = report.samples[0].monotonic_seconds
    elapsed = [sample.monotonic_seconds - start for sample in report.samples]
    gpu_present = any(sample.gpu_available for sample in report.samples)

    row_count = 3 if gpu_present else 2
    titles = ["CPU utilization (%)", "Memory (MB)"]
    if gpu_present:
        titles.append("GPU (device-wide, not process-attributed)")
    fig = make_subplots(rows=row_count, cols=1, shared_xaxes=True, subplot_titles=titles)

    fig.add_trace(
        go.Scatter(
            x=elapsed, y=[s.system_cpu_percent for s in report.samples], name="System CPU %"
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=elapsed, y=[s.process_cpu_percent for s in report.samples], name="Process CPU %"
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=elapsed, y=[s.process_rss_mb for s in report.samples], name="Process RSS (MB)"
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=elapsed,
            y=[s.system_ram_used_mb for s in report.samples],
            name="System RAM used (MB)",
        ),
        row=2,
        col=1,
    )

    if gpu_present:
        fig.add_trace(
            go.Scatter(
                x=elapsed,
                y=[s.gpu_utilization_percent for s in report.samples],
                name="GPU utilization %",
            ),
            row=3,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=elapsed,
                y=[s.gpu_memory_used_mb for s in report.samples],
                name="GPU memory used (MB)",
            ),
            row=3,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=elapsed, y=[s.gpu_power_watts for s in report.samples], name="GPU power (W)"
            ),
            row=3,
            col=1,
        )

    fig.update_xaxes(title_text="Elapsed time (s)", row=row_count, col=1)
    fig.update_layout(
        title=f"Resource usage over time -- run {report.run_id}", height=300 * row_count
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return output_path
