"""Day 15 requirement 10: workload validation. Checked once, right after
config load, before any trace is built or backend started -- every failure
is a clear, specific ConfigurationError, never a silent clamp or a
downstream crash.
"""

from __future__ import annotations

from inference_optimizer.exceptions import ConfigurationError
from inference_optimizer.simulator.config import SimulatorConfig

_MIXTURE_SUM_TOLERANCE = 1e-6


def validate_simulator_config(config: SimulatorConfig) -> None:
    if not config.category_mixture:
        raise ConfigurationError("category_mixture must have at least one category.")

    mixture_sum = sum(config.category_mixture.values())
    if abs(mixture_sum - 1.0) > _MIXTURE_SUM_TOLERANCE:
        raise ConfigurationError(
            f"category_mixture weights must sum to 1.0, got {mixture_sum} "
            f"({config.category_mixture})."
        )
    for category, weight in config.category_mixture.items():
        if weight < 0:
            raise ConfigurationError(
                f"category_mixture weight for {category!r} must be >= 0, got {weight}."
            )

    if config.mode == "open_loop" and config.arrival_rate_per_second <= 0:
        raise ConfigurationError(
            f"arrival_rate_per_second must be > 0 for mode=open_loop, "
            f"got {config.arrival_rate_per_second}."
        )
    if config.mode == "closed_loop" and config.concurrency < 1:
        raise ConfigurationError(
            f"concurrency must be >= 1 for mode=closed_loop, got {config.concurrency}."
        )

    if config.burst is not None and config.burst.enabled:
        if config.burst.duration_seconds <= 0:
            raise ConfigurationError("burst.duration_seconds must be > 0 when burst is enabled.")
        if config.burst.interval_seconds <= 0:
            raise ConfigurationError("burst.interval_seconds must be > 0 when burst is enabled.")
        if config.burst.duration_seconds > config.burst.interval_seconds:
            raise ConfigurationError(
                "burst.duration_seconds must be <= burst.interval_seconds "
                f"(got duration={config.burst.duration_seconds}, "
                f"interval={config.burst.interval_seconds})."
            )
        if config.burst.rate_multiplier <= 0:
            raise ConfigurationError("burst.rate_multiplier must be > 0 when burst is enabled.")

    for field_name, value in (
        ("warmup_seconds", config.warmup_seconds),
        ("steady_seconds", config.steady_seconds),
        ("cooldown_seconds", config.cooldown_seconds),
    ):
        if value is not None and value < 0:
            raise ConfigurationError(f"{field_name} override must be >= 0, got {value}.")

    if not config.configs_to_compare:
        raise ConfigurationError("configs_to_compare must list at least one configuration.")
    labels = [spec.label for spec in config.configs_to_compare]
    if len(labels) != len(set(labels)):
        raise ConfigurationError(f"configs_to_compare labels must be unique, got {labels}.")
