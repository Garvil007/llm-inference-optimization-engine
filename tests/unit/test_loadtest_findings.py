"""Unit tests for the Day 10 findings document renderer."""

from __future__ import annotations

from inference_optimizer.benchmark.models import MetricStats
from inference_optimizer.loadtest.comparison import detect_saturation
from inference_optimizer.loadtest.findings import render_findings_markdown
from inference_optimizer.loadtest.models import (
    ClosedLoopRunResult,
    HardwareCapNote,
    LoadTestReport,
    RunSummary,
)

_FIXTURE_LATENCY_MS = 150.0
_FIXTURE_THROUGHPUT_RPS = 4.0


def _closed_loop_result(concurrency: int) -> ClosedLoopRunResult:
    empty = MetricStats(count=0)
    return ClosedLoopRunResult(
        concurrency=concurrency,
        outcomes=[],
        summary=RunSummary(
            measured_requests=1,
            successful_requests=1,
            failed_requests=0,
            failure_rate=0.0,
            empty_output_responses=0,
            achieved_throughput_requests_per_second=_FIXTURE_THROUGHPUT_RPS,
            ttft_ms=empty,
            latency_ms=MetricStats(
                count=1,
                p50=_FIXTURE_LATENCY_MS,
                p95=_FIXTURE_LATENCY_MS,
                p99=_FIXTURE_LATENCY_MS,
                mean=_FIXTURE_LATENCY_MS,
                stddev=0.0,
            ),
            tpot_ms=empty,
            throughput_tokens_per_second=empty,
        ),
        run_started_at="2026-01-01T00:00:00+00:00",
    )


def _report(skipped: list[HardwareCapNote]) -> LoadTestReport:
    closed = [_closed_loop_result(1), _closed_loop_result(2)]
    return LoadTestReport(
        run_started_at="2026-01-01T00:00:00+00:00",
        hardware_snapshot={},
        hardware_skipped_concurrency_levels=skipped,
        closed_loop_results=closed,
        open_loop_results=[],
        saturation=detect_saturation(closed),
    )


class TestRenderFindingsMarkdown:
    def test_includes_concepts_section(self) -> None:
        markdown = render_findings_markdown(_report([]))
        assert "server batching" in markdown.lower()
        assert "client concurrency" in markdown.lower()
        assert "arrival rate" in markdown.lower()

    def test_reports_no_hardware_skips_when_none(self) -> None:
        markdown = render_findings_markdown(_report([]))
        assert "all were tested" in markdown.lower()

    def test_reports_hardware_skips_when_present(self) -> None:
        note = HardwareCapNote(requested_value=32.0, reason="exceeds ceiling")
        markdown = render_findings_markdown(_report([note]))
        assert "concurrency 32: exceeds ceiling" in markdown
