"""Hardware-aware clamping of configured concurrency levels, per the Day 10
brief's "hardware-aware limits to avoid overload" requirement.

Rationale: this project's only runnable backend on this machine (llama.cpp,
CPU-only -- see CLAUDE.md) has no more parallelism available to it than the
host's logical core count; driving client concurrency far beyond that risks
starving the backend subprocess (and the rest of this machine) rather than
measuring it. The ceiling is 2x logical_cores -- generous enough to let a run
actually observe contention building, not so tight that it refuses to test
near the core count at all. Always computed from a *fresh* detect_hardware()
call (see runner.py), never a cached snapshot, per CLAUDE.md's hardware rule.
"""

from __future__ import annotations

from inference_optimizer.hardware.models import HardwareReport
from inference_optimizer.loadtest.models import HardwareCapNote

_CEILING_MULTIPLE_OF_LOGICAL_CORES = 2


def safe_concurrency_ceiling(hardware: HardwareReport) -> int:
    cores = hardware.cpu.logical_cores or 1
    return max(1, cores * _CEILING_MULTIPLE_OF_LOGICAL_CORES)


def clamp_concurrency_levels(
    requested: list[int], hardware: HardwareReport
) -> tuple[list[int], list[HardwareCapNote]]:
    """Returns (allowed_levels, skipped_notes). A skipped level is never
    silently dropped -- it's recorded with its real reason in the returned
    notes and surfaced in LoadTestReport.hardware_skipped_concurrency_levels."""
    ceiling = safe_concurrency_ceiling(hardware)
    allowed = [level for level in requested if level <= ceiling]
    skipped = [
        HardwareCapNote(
            requested_value=float(level),
            reason=(
                f"concurrency {level} exceeds hardware safety ceiling "
                f"({ceiling} = {_CEILING_MULTIPLE_OF_LOGICAL_CORES}x "
                f"{hardware.cpu.logical_cores} logical cores)"
            ),
        )
        for level in requested
        if level > ceiling
    ]
    return allowed, skipped
