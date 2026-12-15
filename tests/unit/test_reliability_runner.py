"""Day 18: the reliability suite runner produces a sane, internally-consistent
report over a small (fast) configuration. Not a re-test of every scenario's
exact HTTP behavior (test_api_reliability.py already covers that in detail)
-- this checks the aggregation/report-shape contract instead.
"""

from __future__ import annotations

import pytest

from inference_optimizer.reliability.config import ReliabilityConfig
from inference_optimizer.reliability.runner import run_reliability_suite


def _fast_config() -> ReliabilityConfig:
    return ReliabilityConfig(
        requests_per_scenario=3,
        excessive_concurrency_requests=4,
        excessive_concurrency_limit=1,
        slow_backend_delay_seconds=0.02,
        queue_max_size=1,
        queue_max_wait_seconds=0.1,
        hang_seconds=0.2,
        request_timeout_seconds=0.05,
        restart_recovery_requests_before=2,
        restart_recovery_requests_after=2,
    )


class TestRunReliabilitySuite:
    @pytest.mark.asyncio
    async def test_runs_every_scenario_and_aggregates(self) -> None:
        report = await run_reliability_suite(_fast_config())

        scenario_names = {s.scenario for s in report.scenarios}
        assert scenario_names == {
            "baseline",
            "backend_not_responding",
            "request_timeout",
            "worker_crash",
            "excessive_concurrency_reject",
            "excessive_concurrency_queue",
            "invalid_input",
            "context_limit_exceeded",
            "partial_streaming",
            "client_cancellation",
            "memory_pressure",
            "backend_restart_recovery",
        }
        assert 0.0 <= report.overall_rejection_rate <= 1.0
        assert report.baseline_latency_ms.count == 3

    @pytest.mark.asyncio
    async def test_baseline_scenario_has_no_failures(self) -> None:
        report = await run_reliability_suite(_fast_config())
        baseline = next(s for s in report.scenarios if s.scenario == "baseline")
        assert baseline.failed_requests == 0
        assert baseline.successful_requests == baseline.total_requests

    @pytest.mark.asyncio
    async def test_backend_not_responding_scenario_fails_every_request(self) -> None:
        report = await run_reliability_suite(_fast_config())
        scenario = next(s for s in report.scenarios if s.scenario == "backend_not_responding")
        assert scenario.successful_requests == 0
        assert scenario.error_types.get("BackendConnectionError") == scenario.total_requests

    @pytest.mark.asyncio
    async def test_restart_recovery_scenario_reports_a_recovery_observation(self) -> None:
        report = await run_reliability_suite(_fast_config())
        scenario = next(s for s in report.scenarios if s.scenario == "backend_restart_recovery")
        assert scenario.recovery is not None
        assert scenario.recovery.fault_window_failures == scenario.recovery.fault_window_requests
        assert scenario.recovery.post_recovery_failures == 0
        assert scenario.recovery.time_to_first_success_after_recovery_seconds is not None

    @pytest.mark.asyncio
    async def test_excessive_concurrency_queue_mode_rejects_no_more_than_reject_mode(
        self,
    ) -> None:
        report = await run_reliability_suite(_fast_config())
        reject_mode = next(
            s for s in report.scenarios if s.scenario == "excessive_concurrency_reject"
        )
        queue_mode = next(
            s for s in report.scenarios if s.scenario == "excessive_concurrency_queue"
        )
        assert queue_mode.successful_requests >= reject_mode.successful_requests
