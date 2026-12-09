"""select_best_config/render_findings_markdown tests against fixture-labeled
synthetic BatchingComparisonRow/BatchingMatrixReport data -- never claimed as
a real measurement, same convention as test_quantization_findings.py.
"""

from __future__ import annotations

from inference_optimizer.batching.findings import render_findings_markdown, select_best_config
from inference_optimizer.batching.models import BatchingComparisonRow, BatchingMatrixReport

_FIXTURE_CONSTRAINT_MS = 100.0


def _row(
    experiment_id: str,
    concurrency: int,
    throughput: float,
    latency_p95: float | None,
    meets_constraint: bool,
) -> BatchingComparisonRow:
    return BatchingComparisonRow(
        experiment_id=experiment_id,
        backend_type="llama-cpp",
        params_label="n_batch=512,n_ubatch=512,n_threads_batch=None",
        concurrency=concurrency,
        achieved_throughput_requests_per_second=throughput,
        latency_ms_p95=latency_p95,
        ttft_ms_p50=10.0,
        tpot_ms_p50=1.0,
        failure_rate=0.0,
        empty_output_responses=0,
        meets_latency_constraint=meets_constraint,
        peak_process_rss_mb=100.0,
        peak_gpu_memory_used_mb=None,
    )


class TestSelectBestConfig:
    def test_picks_max_throughput_among_qualifying_rows(self) -> None:
        rows = [
            _row("a", 1, throughput=2.0, latency_p95=50.0, meets_constraint=True),
            _row("b", 4, throughput=5.0, latency_p95=90.0, meets_constraint=True),
            _row("c", 8, throughput=9.0, latency_p95=150.0, meets_constraint=False),
        ]

        best = select_best_config(rows, _FIXTURE_CONSTRAINT_MS)

        assert best is not None
        assert best.experiment_id == "b"
        assert best.concurrency == 4
        assert best.achieved_throughput_requests_per_second == 5.0

    def test_returns_none_when_nothing_qualifies(self) -> None:
        rows = [_row("a", 1, throughput=2.0, latency_p95=150.0, meets_constraint=False)]

        best = select_best_config(rows, _FIXTURE_CONSTRAINT_MS)

        assert best is None


class TestRenderFindingsMarkdown:
    def test_reports_no_qualifying_config(self) -> None:
        report = BatchingMatrixReport(
            run_started_at="2026-01-01T00:00:00+00:00",
            p95_latency_constraint_ms=_FIXTURE_CONSTRAINT_MS,
            results=[],
            comparison_rows=[],
            best_config=None,
            unsupported_notes=["vllm_x: vLLM has no official Windows build."],
        )

        markdown = render_findings_markdown(report)

        assert "No (experiment, concurrency) pair met the latency constraint" in markdown
        assert "vllm_x: vLLM has no official Windows build." in markdown
        assert "are underestimated" in markdown  # measurement-limitation section present

    def test_reports_best_config_with_scope_caveat(self) -> None:
        rows = [_row("a", 2, throughput=3.0, latency_p95=40.0, meets_constraint=True)]
        best = select_best_config(rows, _FIXTURE_CONSTRAINT_MS)
        assert best is not None
        report = BatchingMatrixReport(
            run_started_at="2026-01-01T00:00:00+00:00",
            p95_latency_constraint_ms=_FIXTURE_CONSTRAINT_MS,
            results=[],
            comparison_rows=rows,
            best_config=best,
            unsupported_notes=[],
        )

        markdown = render_findings_markdown(report)

        assert "**a** at concurrency **2**" in markdown
        assert "Not a general claim about this batching configuration" in markdown
