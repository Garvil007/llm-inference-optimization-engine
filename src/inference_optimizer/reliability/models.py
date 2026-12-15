"""Typed result schemas for Day 18's reliability/fault-injection runner.

Mirrors loadtest/models.py's RequestOutcome/RunSummary split: per-attempt
records (ScenarioAttempt) plus one aggregate per scenario (ScenarioResult),
reusing benchmark/models.py's MetricStats for latency percentiles so this
report is comparable with Day 10's load-test report.
"""

from __future__ import annotations

from pydantic import BaseModel

from inference_optimizer.benchmark.models import MetricStats


class ScenarioAttempt(BaseModel):
    """One request issued during a scenario run."""

    index: int
    success: bool
    status_code: int | None = None
    error_type: str | None = None
    """Exception class name or HTTP error code label (e.g. "too_many_requests"),
    never the raw exception message -- kept short and groupable."""
    latency_ms: float
    """Wall-clock time from just before the request was issued to just after
    it completed or failed -- captured for every attempt, success or not, so
    latency degradation under a fault is visible even when most requests fail."""
    after_recovery: bool = False
    """True for attempts issued after a scenario's simulated recovery point
    (see runner.py's restart/recovery scenario); False otherwise, including
    for every scenario that has no recovery point."""


class RecoveryObservation(BaseModel):
    """Summarizes the "controlled backend restart and recovery" scenario
    (requirement 10): how the fault window behaved vs. the window after the
    simulated restart, and how long recovery took."""

    fault_window_requests: int
    fault_window_failures: int
    post_recovery_requests: int
    post_recovery_failures: int
    time_to_first_success_after_recovery_seconds: float | None
    """None if no post-recovery request succeeded (recovery did not actually
    restore service) -- never fabricated as 0."""


class ScenarioResult(BaseModel):
    scenario: str
    description: str
    total_requests: int
    successful_requests: int
    failed_requests: int
    rejected_requests: int
    """Subset of failed_requests whose error_type is an admission-control
    rejection (too_many_requests / insufficient_memory / context_limit_exceeded)
    rather than a backend failure -- kept separate so "the server protected
    itself" is distinguishable from "the backend actually failed."""
    failure_rate: float
    rejection_rate: float
    error_types: dict[str, int]
    latency_ms: MetricStats
    attempts: list[ScenarioAttempt]
    recovery: RecoveryObservation | None = None
    notes: str = ""


class ReliabilitySuiteReport(BaseModel):
    run_started_at: str
    scenarios: list[ScenarioResult]
    overall_rejection_rate: float
    overall_error_types: dict[str, int]
    baseline_latency_ms: MetricStats
    """The "none" scenario's latency, kept at top level so every other
    scenario's degradation can be read as a ratio against one shared baseline."""
