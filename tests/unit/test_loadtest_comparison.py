"""Unit tests for saturation detection (requirement 10 / the "report the
concurrency level where throughput begins saturating" requirement).
"""

from __future__ import annotations

from inference_optimizer.benchmark.models import MetricStats
from inference_optimizer.loadtest.comparison import detect_saturation
from inference_optimizer.loadtest.models import ClosedLoopRunResult, RunSummary


def _result(concurrency: int, throughput_req_s: float, p95_ms: float) -> ClosedLoopRunResult:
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
            achieved_throughput_requests_per_second=throughput_req_s,
            ttft_ms=empty,
            latency_ms=MetricStats(
                count=1, p50=p95_ms, p95=p95_ms, p99=p95_ms, mean=p95_ms, stddev=0.0
            ),
            tpot_ms=empty,
            throughput_tokens_per_second=empty,
        ),
        run_started_at="2026-01-01T00:00:00+00:00",
    )


class TestDetectSaturation:
    def test_reports_not_observed_with_fewer_than_two_runs(self) -> None:
        finding = detect_saturation([_result(1, 10.0, 100.0)])
        assert finding.observed is False
        assert finding.concurrency_level is None

    def test_scaling_throughput_with_stable_latency_is_not_saturation(self) -> None:
        results = [_result(1, 5.0, 100.0), _result(2, 10.0, 105.0), _result(4, 19.0, 110.0)]
        finding = detect_saturation(results)
        assert finding.observed is False

    def test_latency_spike_with_flat_throughput_is_detected(self) -> None:
        results = [
            _result(1, 5.0, 100.0),
            _result(2, 9.5, 110.0),
            _result(4, 9.6, 400.0),  # throughput barely moved, p95 nearly 4x
        ]
        finding = detect_saturation(results)
        assert finding.observed is True
        assert finding.concurrency_level == 4
