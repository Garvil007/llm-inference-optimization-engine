"""generate_comparison_plots tests against fixture-labeled synthetic rows --
never a real measurement. Mirrors tests/unit/test_report_plots.py's
convention for the Day 7 distribution plots.
"""

from __future__ import annotations

from pathlib import Path

from inference_optimizer.quantization.models import QuantizationComparisonRow
from inference_optimizer.quantization.plots import generate_comparison_plots

_FIXTURE_LATENCY_MS_A = 100.0
_FIXTURE_LATENCY_MS_B = 200.0


def _row(
    experiment_id: str, latency_ms_p95: float | None, gpu_mb: float | None
) -> QuantizationComparisonRow:
    return QuantizationComparisonRow(
        experiment_id=experiment_id,
        precision_label="Q4_K_M",
        backend_type="llama-cpp",
        format_family="gguf",
        model_name="fake-model",
        peak_process_rss_mb=50.0,
        peak_gpu_memory_used_mb=gpu_mb,
        ttft_ms_p50=10.0,
        tpot_ms_p50=5.0,
        latency_ms_p95=latency_ms_p95,
        throughput_tps_p50=30.0,
        confounded_by_backend=False,
    )


def test_generates_plots_for_metrics_present_in_at_least_one_row(tmp_path: Path) -> None:
    rows = [
        _row("q4", _FIXTURE_LATENCY_MS_A, gpu_mb=None),
        _row("q8", _FIXTURE_LATENCY_MS_B, gpu_mb=None),
    ]

    plot_paths = generate_comparison_plots(rows, tmp_path)

    assert "latency_ms_p95" in plot_paths
    assert "throughput_tps_p50" in plot_paths
    assert "peak_process_rss_mb" in plot_paths
    assert "peak_gpu_memory_used_mb" not in plot_paths  # never present -> skipped, not zeroed
    for path in plot_paths.values():
        assert path.exists()
        assert path.stat().st_size > 0


def test_no_rows_produces_no_plots(tmp_path: Path) -> None:
    plot_paths = generate_comparison_plots([], tmp_path)

    assert plot_paths == {}
