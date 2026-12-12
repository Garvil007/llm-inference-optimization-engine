"""Deterministic unit tests for Day 15's workload validation
(simulator/validation.py) -- requirement 10.
"""

from __future__ import annotations

import pytest

from inference_optimizer.exceptions import ConfigurationError
from inference_optimizer.simulator.config import SimulatorConfig
from inference_optimizer.simulator.models import BurstConfig, ComparisonConfigSpec
from inference_optimizer.simulator.validation import validate_simulator_config


def _config(**overrides: object) -> SimulatorConfig:
    defaults: dict[str, object] = {
        "configs_to_compare": [
            ComparisonConfigSpec(
                label="baseline",
                model_config_path="configs/models/fake.yaml",
                backend_type="llama-cpp",
            )
        ],
    }
    defaults.update(overrides)
    return SimulatorConfig(**defaults)  # type: ignore[arg-type]


def test_valid_default_config_passes() -> None:
    validate_simulator_config(_config())


def test_mixture_not_summing_to_one_is_rejected() -> None:
    config = _config(category_mixture={"short_qa": 0.5, "summarization": 0.2})
    with pytest.raises(ConfigurationError, match="sum to 1.0"):
        validate_simulator_config(config)


def test_negative_mixture_weight_is_rejected() -> None:
    config = _config(category_mixture={"short_qa": 1.2, "summarization": -0.2})
    with pytest.raises(ConfigurationError, match=">= 0"):
        validate_simulator_config(config)


def test_zero_arrival_rate_for_open_loop_is_rejected() -> None:
    config = _config(mode="open_loop", arrival_rate_per_second=0.0)
    with pytest.raises(ConfigurationError, match="arrival_rate_per_second"):
        validate_simulator_config(config)


def test_zero_concurrency_for_closed_loop_is_rejected() -> None:
    config = _config(mode="closed_loop", concurrency=0)
    with pytest.raises(ConfigurationError, match="concurrency"):
        validate_simulator_config(config)


def test_burst_duration_longer_than_interval_is_rejected() -> None:
    config = _config(
        burst=BurstConfig(enabled=True, interval_seconds=5.0, duration_seconds=10.0)
    )
    with pytest.raises(ConfigurationError, match="duration_seconds must be"):
        validate_simulator_config(config)


def test_disabled_burst_with_bad_values_is_not_checked() -> None:
    config = _config(
        burst=BurstConfig(enabled=False, interval_seconds=1.0, duration_seconds=99.0)
    )
    validate_simulator_config(config)  # should not raise


def test_empty_configs_to_compare_is_rejected() -> None:
    config = _config(configs_to_compare=[])
    with pytest.raises(ConfigurationError, match="configs_to_compare"):
        validate_simulator_config(config)


def test_duplicate_labels_in_configs_to_compare_are_rejected() -> None:
    config = _config(
        configs_to_compare=[
            ComparisonConfigSpec(
                label="dup", model_config_path="configs/models/fake.yaml", backend_type="llama-cpp"
            ),
            ComparisonConfigSpec(
                label="dup", model_config_path="configs/models/fake.yaml", backend_type="llama-cpp"
            ),
        ]
    )
    with pytest.raises(ConfigurationError, match="unique"):
        validate_simulator_config(config)
