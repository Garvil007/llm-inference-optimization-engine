"""Deterministic unit tests for Day 15's trace builder
(simulator/trace_builder.py) -- requirements 1, 2, 3, 4, 5, 6, 7.
"""

from __future__ import annotations

import pytest

from inference_optimizer.exceptions import ConfigurationError
from inference_optimizer.simulator.config import SimulatorConfig
from inference_optimizer.simulator.models import BurstConfig, ComparisonConfigSpec
from inference_optimizer.simulator.trace_builder import build_trace
from inference_optimizer.workload.models import Category, PromptRecord


def _records(category: Category, count: int = 5) -> list[PromptRecord]:
    return [
        PromptRecord(
            id=f"{category}-{i}",
            category=category,
            input_length_target=128,
            output_target_tokens=64,
            prompt=f"{category} prompt {i}",
            input_tokens_measured=10,
            length_calculation_method="approximate",
        )
        for i in range(count)
    ]


def _all_records() -> list[PromptRecord]:
    return (
        _records("short_qa")
        + _records("summarization")
        + _records("code_generation")
        + _records("long_context_qa")
    )


def _config(**overrides: object) -> SimulatorConfig:
    defaults: dict[str, object] = {
        "configs_to_compare": [
            ComparisonConfigSpec(
                label="baseline",
                model_config_path="configs/models/fake.yaml",
                backend_type="llama-cpp",
            )
        ],
        "warmup_seconds": 0.0,
        "steady_seconds": 5.0,
        "cooldown_seconds": 0.0,
    }
    defaults.update(overrides)
    return SimulatorConfig(**defaults)  # type: ignore[arg-type]


def test_same_seed_produces_identical_trace() -> None:
    config = _config(seed=42, arrival_rate_per_second=5.0)
    trace_a = build_trace(config, _all_records())
    trace_b = build_trace(config, _all_records())
    assert [r.request_id for r in trace_a.scheduled_requests] == [
        r.request_id for r in trace_b.scheduled_requests
    ]
    assert [r.category for r in trace_a.scheduled_requests] == [
        r.category for r in trace_b.scheduled_requests
    ]
    assert [r.scheduled_offset_seconds for r in trace_a.scheduled_requests] == [
        r.scheduled_offset_seconds for r in trace_b.scheduled_requests
    ]


def test_different_seeds_produce_different_traces() -> None:
    trace_a = build_trace(_config(seed=1, arrival_rate_per_second=5.0), _all_records())
    trace_b = build_trace(_config(seed=2, arrival_rate_per_second=5.0), _all_records())
    assert [r.request_id for r in trace_a.scheduled_requests] != [
        r.request_id for r in trace_b.scheduled_requests
    ]


def test_category_mixture_only_draws_configured_categories() -> None:
    config = _config(
        arrival_rate_per_second=10.0,
        category_mixture={"short_qa": 1.0},
    )
    trace = build_trace(config, _all_records())
    assert trace.scheduled_requests
    assert {r.category for r in trace.scheduled_requests} == {"short_qa"}


def test_missing_category_in_workload_raises_configuration_error() -> None:
    config = _config(category_mixture={"short_qa": 1.0})
    with pytest.raises(ConfigurationError, match="short_qa"):
        build_trace(config, _records("summarization"))


def test_arrivals_scheduled_within_total_duration() -> None:
    config = _config(arrival_rate_per_second=20.0, warmup_seconds=1.0, steady_seconds=3.0)
    trace = build_trace(config, _all_records())
    total = 1.0 + 3.0 + 0.0
    assert all(r.scheduled_offset_seconds < total for r in trace.scheduled_requests)
    offsets = [r.scheduled_offset_seconds for r in trace.scheduled_requests]
    assert offsets == sorted(offsets)


def test_burst_window_is_flagged_and_increases_local_density() -> None:
    config = _config(
        arrival_rate_per_second=1.0,
        steady_seconds=20.0,
        burst=BurstConfig(
            enabled=True, interval_seconds=10.0, duration_seconds=2.0, rate_multiplier=20.0
        ),
    )
    trace = build_trace(config, _all_records())
    burst_requests = [r for r in trace.scheduled_requests if r.in_burst]
    non_burst_requests = [r for r in trace.scheduled_requests if not r.in_burst]
    assert burst_requests
    assert non_burst_requests
    # Burst windows cover 2s out of every 10s (20% of wall time) but, with a
    # 20x rate multiplier, should carry far more than 20% of all requests.
    assert len(burst_requests) / len(trace.scheduled_requests) > 0.5


def test_duration_mode_presets_resolve_without_explicit_overrides() -> None:
    config = SimulatorConfig(
        duration_mode="short",
        configs_to_compare=[
            ComparisonConfigSpec(
                label="baseline",
                model_config_path="configs/models/fake.yaml",
                backend_type="llama-cpp",
            )
        ],
    )
    trace = build_trace(config, _all_records())
    assert trace.warmup_seconds == 2.0
    assert trace.steady_seconds == 10.0
    assert trace.cooldown_seconds == 2.0


def test_closed_loop_mode_ignores_arrival_rate_and_sets_concurrency() -> None:
    config = _config(mode="closed_loop", concurrency=3, steady_seconds=2.0)
    trace = build_trace(config, _all_records())
    assert trace.mode == "closed_loop"
    assert trace.concurrency == 3
    assert trace.arrival_rate_per_second is None
    assert trace.scheduled_requests
    assert all(r.scheduled_offset_seconds == 0.0 for r in trace.scheduled_requests)
