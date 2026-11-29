"""Tests for profiler/plot.py's build_resource_plot: writes a real Plotly HTML
file from a fixture ProfilerReport, skips (returns None, no file) below the
2-sample minimum, and omits GPU traces entirely -- not a flat zero line --
when no GPU was detected in the samples. Fixture values below are
explicitly synthetic, used only to exercise the plotting mechanics (same
labeling convention as tests/unit/test_report_plots.py from Day 7).
"""

from __future__ import annotations

from pathlib import Path

from inference_optimizer.profiler.models import OverheadSummary, ProfilerReport, ResourceSample
from inference_optimizer.profiler.plot import build_resource_plot

# Fixture data for visualization tests only -- never a real measurement.
_FIXTURE_CPU_PERCENT = [10.0, 15.0, 55.0, 20.0]
_FIXTURE_RSS_MB = [200.0, 210.0, 400.0, 220.0]


def _samples(gpu_available: bool) -> list[ResourceSample]:
    return [
        ResourceSample(
            monotonic_seconds=float(i),
            wall_time_utc="2026-01-01T00:00:00+00:00",
            system_cpu_percent=_FIXTURE_CPU_PERCENT[i],
            system_ram_used_mb=1000.0,
            system_ram_available_mb=2000.0,
            process_cpu_percent=5.0,
            process_rss_mb=_FIXTURE_RSS_MB[i],
            gpu_available=gpu_available,
            gpu_utilization_percent=30.0 if gpu_available else None,
            gpu_memory_used_mb=512.0 if gpu_available else None,
            gpu_memory_total_mb=4096.0 if gpu_available else None,
            gpu_power_watts=20.0 if gpu_available else None,
            sample_duration_ms=1.0,
        )
        for i in range(len(_FIXTURE_CPU_PERCENT))
    ]


def _report(gpu_available: bool) -> ProfilerReport:
    samples = _samples(gpu_available)
    return ProfilerReport(
        run_id="run-plot",
        started_at="2026-01-01T00:00:00+00:00",
        stopped_at="2026-01-01T00:00:04+00:00",
        interval_seconds=1.0,
        samples=samples,
        overhead=OverheadSummary(
            sample_count=len(samples),
            mean_sample_duration_ms=1.0,
            max_sample_duration_ms=1.0,
            configured_interval_seconds=1.0,
            overhead_ratio=0.001,
        ),
        peak_gpu_memory_used_mb=512.0 if gpu_available else None,
        peak_process_rss_mb=max(_FIXTURE_RSS_MB),
    )


def test_build_resource_plot_writes_html_with_gpu_traces_when_gpu_available(
    tmp_path: Path,
) -> None:
    output_path = build_resource_plot(_report(gpu_available=True), tmp_path / "plot.html")

    assert output_path is not None
    assert output_path.exists()
    html = output_path.read_text(encoding="utf-8")
    assert "GPU utilization" in html
    assert "run-plot" in html


def test_build_resource_plot_omits_gpu_traces_when_no_gpu_detected(tmp_path: Path) -> None:
    output_path = build_resource_plot(_report(gpu_available=False), tmp_path / "plot.html")

    assert output_path is not None
    html = output_path.read_text(encoding="utf-8")
    assert "GPU utilization" not in html


def test_build_resource_plot_skips_below_minimum_sample_count(tmp_path: Path) -> None:
    report = _report(gpu_available=True)
    report.samples = report.samples[:1]

    output_path = build_resource_plot(report, tmp_path / "plot.html")

    assert output_path is None
    assert not (tmp_path / "plot.html").exists()
