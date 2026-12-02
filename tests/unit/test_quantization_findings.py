"""render_findings_markdown tests against fixture-labeled synthetic
QuantizationComparisonRow/QuantizationMatrixReport data -- never claimed as
a real measurement, see module docstring below.

_FIXTURE_* constants are synthetic values for exercising the renderer only.
"""

from __future__ import annotations

from inference_optimizer.quantization.findings import render_findings_markdown
from inference_optimizer.quantization.models import (
    QuantizationComparisonRow,
    QuantizationMatrixReport,
)

_FIXTURE_LATENCY_MS = 123.45
_FIXTURE_THROUGHPUT_TPS = 42.0


def _row(experiment_id: str, backend_type: str, confounded: bool) -> QuantizationComparisonRow:
    return QuantizationComparisonRow(
        experiment_id=experiment_id,
        precision_label="Q4_K_M",
        backend_type=backend_type,
        format_family="gguf",
        model_name="fake-model",
        peak_process_rss_mb=100.0,
        peak_gpu_memory_used_mb=None,
        ttft_ms_p50=50.0,
        tpot_ms_p50=10.0,
        latency_ms_p95=_FIXTURE_LATENCY_MS,
        throughput_tps_p50=_FIXTURE_THROUGHPUT_TPS,
        confounded_by_backend=confounded,
    )


def test_single_backend_report_states_no_confound() -> None:
    report = QuantizationMatrixReport(
        run_started_at="2026-01-01T00:00:00+00:00",
        results=[],
        comparison_rows=[_row("q4", "llama-cpp", confounded=False)],
        confounded_by_backend=False,
        unsupported_notes=[],
    )

    markdown = render_findings_markdown(report)

    assert "## Backend confound" in markdown
    assert "Confounded by backend differences" not in markdown
    assert str(_FIXTURE_LATENCY_MS) in markdown
    assert "- None: every configured experiment completed." in markdown


def test_multi_backend_report_discloses_confound() -> None:
    report = QuantizationMatrixReport(
        run_started_at="2026-01-01T00:00:00+00:00",
        results=[],
        comparison_rows=[
            _row("q4", "llama-cpp", confounded=True),
            _row("fp16", "vllm", confounded=True),
        ],
        confounded_by_backend=True,
        unsupported_notes=["vllm_int8: vLLM has no official Windows build."],
    )

    markdown = render_findings_markdown(report)

    assert "## Confounded by backend differences" in markdown
    assert "llama-cpp" in markdown and "vllm" in markdown
    assert "vllm_int8: vLLM has no official Windows build." in markdown
    assert "not interchangeable" in markdown


def test_no_completed_experiments_falls_back_to_unsupported_notice() -> None:
    report = QuantizationMatrixReport(
        run_started_at="2026-01-01T00:00:00+00:00",
        results=[],
        comparison_rows=[],
        confounded_by_backend=False,
        unsupported_notes=["everything failed: no GPU"],
    )

    markdown = render_findings_markdown(report)

    assert "No experiment completed on this machine" in markdown
    assert "everything failed: no GPU" in markdown
