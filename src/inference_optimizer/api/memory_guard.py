"""Pre-admission memory pressure guard (Day 18, requirement 9).

Rejects new requests with 503 when available system memory is below a
configured floor, rather than admitting a request that is likely to fail
mid-generation (or push the host toward a real OOM) once the backend
allocates its KV cache. This is a cheap, approximate guard -- it checks
system-wide available memory, not the backend's actual per-request
allocation, so it can neither guarantee a request would have OOM'd nor that
one admitted will succeed; it only reduces exposure to a known failure mode.

`available_mb_fn` is injectable so tests can simulate low-memory conditions
deterministically, without actually exhausting the host's RAM (the project's
hard rule: never intentionally exhaust the host machine).
"""

from __future__ import annotations

from collections.abc import Callable

import psutil


def _real_available_mb() -> float:
    return psutil.virtual_memory().available / (1024 * 1024)


class MemoryPressureRejected(Exception):
    """Raised when available memory is below the configured floor."""


class MemoryGuard:
    def __init__(
        self,
        min_available_mb: float,
        available_mb_fn: Callable[[], float] = _real_available_mb,
    ) -> None:
        self._min_available_mb = min_available_mb
        self._available_mb_fn = available_mb_fn

    @property
    def min_available_mb(self) -> float:
        return self._min_available_mb

    def check(self) -> None:
        """Raises MemoryPressureRejected if available memory is below the floor.
        A `min_available_mb` of 0 disables the guard entirely (default)."""
        if self._min_available_mb <= 0:
            return
        available_mb = self._available_mb_fn()
        if available_mb < self._min_available_mb:
            raise MemoryPressureRejected(
                f"Available memory ({available_mb:.0f} MiB) below configured floor "
                f"({self._min_available_mb:.0f} MiB)."
            )
