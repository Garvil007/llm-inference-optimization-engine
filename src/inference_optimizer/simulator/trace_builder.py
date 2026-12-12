"""Day 15 requirements 1-7: builds one TrafficTrace deterministically from a
seed, independent of any backend. The same trace is replayed verbatim
against every config in configs_to_compare (engine.py) -- building it here,
once, up front, is what makes that comparison "under identical traffic
traces" rather than merely similarly-distributed ones.

Arrival process: a single `random.Random(seed)` instance drives every
random choice in order (inter-arrival gap, category, prompt selection,
request_id) so the same seed always reproduces the same trace bit-for-bit
(requirement 6). Inter-arrival gaps are drawn from `rng.expovariate(rate)`
-- a Poisson arrival process (requirement 3), same model as Day 10's
open_loop.py, generalized here to a time-varying rate for bursts
(requirement 4): during a burst window the rate is multiplied by
`burst.rate_multiplier`. In "closed_loop" mode (requirement 7) arrival
offsets are not used for scheduling -- only the category/prompt/request_id
sequence is kept, replayed back-to-back by `concurrency` workers in
runner.py.
"""

from __future__ import annotations

import random

from inference_optimizer.exceptions import ConfigurationError
from inference_optimizer.simulator.config import DURATION_PRESETS, SimulatorConfig
from inference_optimizer.simulator.models import ScheduledRequest, TrafficTrace
from inference_optimizer.workload.models import Category, PromptRecord


def _resolve_durations(config: SimulatorConfig) -> tuple[float, float, float]:
    preset_warmup, preset_steady, preset_cooldown = DURATION_PRESETS[config.duration_mode]
    return (
        config.warmup_seconds if config.warmup_seconds is not None else preset_warmup,
        config.steady_seconds if config.steady_seconds is not None else preset_steady,
        config.cooldown_seconds if config.cooldown_seconds is not None else preset_cooldown,
    )


def _group_by_category(records: list[PromptRecord]) -> dict[Category, list[PromptRecord]]:
    grouped: dict[Category, list[PromptRecord]] = {}
    for record in records:
        grouped.setdefault(record.category, []).append(record)
    return grouped


def _rate_at(offset: float, base_rate: float, config: SimulatorConfig) -> tuple[float, bool]:
    burst = config.burst
    if burst is None or not burst.enabled:
        return base_rate, False
    phase_in_cycle = offset % burst.interval_seconds
    if phase_in_cycle < burst.duration_seconds:
        return base_rate * burst.rate_multiplier, True
    return base_rate, False


def build_trace(config: SimulatorConfig, records: list[PromptRecord]) -> TrafficTrace:
    warmup_seconds, steady_seconds, cooldown_seconds = _resolve_durations(config)
    total_seconds = warmup_seconds + steady_seconds + cooldown_seconds

    grouped = _group_by_category(records)
    categories = list(config.category_mixture.keys())
    weights = list(config.category_mixture.values())
    missing = [c for c in categories if c not in grouped or not grouped[c]]
    if missing:
        raise ConfigurationError(
            f"category_mixture references categories with no matching workload "
            f"records in {config.workload_path}: {missing}"
        )

    rng = random.Random(config.seed)
    scheduled: list[ScheduledRequest] = []

    if config.mode == "closed_loop":
        # No arrival-rate scheduling; generate a long enough category/prompt
        # sequence for `runner.py`'s closed-loop workers to consume
        # back-to-back for the full duration. Sized generously (arbitrary
        # safety factor over a 1 req/sec/worker floor) -- runner.py simply
        # stops pulling once total_seconds has elapsed, so an oversized
        # sequence costs nothing but a slightly larger trace file.
        count = max(int(total_seconds * config.concurrency * 10), config.concurrency)
        for request_index in range(count):
            category = rng.choices(categories, weights=weights, k=1)[0]
            record = rng.choice(grouped[category])
            scheduled.append(
                ScheduledRequest(
                    request_id=f"sim-{request_index:06d}-{rng.getrandbits(32):08x}",
                    request_index=request_index,
                    scheduled_offset_seconds=0.0,
                    category=category,
                    prompt=record.prompt,
                    output_target_tokens=record.output_target_tokens,
                    in_burst=False,
                )
            )
        return TrafficTrace(
            seed=config.seed,
            mode=config.mode,
            warmup_seconds=warmup_seconds,
            steady_seconds=steady_seconds,
            cooldown_seconds=cooldown_seconds,
            arrival_rate_per_second=None,
            concurrency=config.concurrency,
            category_mixture=config.category_mixture,
            burst=config.burst,
            scheduled_requests=scheduled,
        )

    request_index = 0
    offset = 0.0
    while offset < total_seconds:
        rate, in_burst = _rate_at(offset, config.arrival_rate_per_second, config)
        category = rng.choices(categories, weights=weights, k=1)[0]
        record = rng.choice(grouped[category])
        scheduled.append(
            ScheduledRequest(
                request_id=f"sim-{request_index:06d}-{rng.getrandbits(32):08x}",
                request_index=request_index,
                scheduled_offset_seconds=offset,
                category=category,
                prompt=record.prompt,
                output_target_tokens=record.output_target_tokens,
                in_burst=in_burst,
            )
        )
        request_index += 1
        offset += rng.expovariate(rate)

    return TrafficTrace(
        seed=config.seed,
        mode=config.mode,
        warmup_seconds=warmup_seconds,
        steady_seconds=steady_seconds,
        cooldown_seconds=cooldown_seconds,
        arrival_rate_per_second=config.arrival_rate_per_second,
        concurrency=None,
        category_mixture=config.category_mixture,
        burst=config.burst,
        scheduled_requests=scheduled,
    )
