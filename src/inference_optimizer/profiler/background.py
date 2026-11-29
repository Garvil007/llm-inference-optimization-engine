"""Background sampling thread: ticks sample_resources() at a configurable
interval on a daemon thread so it never blocks the asyncio event loop (or
anything else) driving actual inference requests. Collects its own per-sample
timing as profiling overhead rather than claiming to measure the inference
path's slowdown from being profiled -- that would require a second,
un-profiled run to compare against, which this module never does.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from datetime import UTC, datetime

import psutil

from inference_optimizer.logging import get_logger
from inference_optimizer.profiler.models import OverheadSummary, ProfilerReport, ResourceSample
from inference_optimizer.profiler.sampler import prime_cpu_percent, sample_resources

logger = get_logger(__name__)


def _peak(values: Iterable[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return max(present) if present else None


def _summarize_overhead(
    samples: list[ResourceSample], interval_seconds: float
) -> OverheadSummary:
    if not samples:
        return OverheadSummary(
            sample_count=0,
            mean_sample_duration_ms=None,
            max_sample_duration_ms=None,
            configured_interval_seconds=interval_seconds,
            overhead_ratio=None,
        )
    durations = [sample.sample_duration_ms for sample in samples]
    mean_duration = sum(durations) / len(durations)
    return OverheadSummary(
        sample_count=len(samples),
        mean_sample_duration_ms=round(mean_duration, 4),
        max_sample_duration_ms=round(max(durations), 4),
        configured_interval_seconds=interval_seconds,
        overhead_ratio=round(mean_duration / (interval_seconds * 1000), 6),
    )


class BackgroundProfiler:
    """Starts a daemon thread that samples resources every `interval_seconds`
    until stop() is called. start()/stop() are the only thread-safety
    boundary: samples are appended under a lock so stop() can read a
    consistent snapshot while the loop is winding down.
    """

    def __init__(self, run_id: str, interval_seconds: float = 0.5) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be > 0")
        self._run_id = run_id
        self._interval_seconds = interval_seconds
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[ResourceSample] = []
        self._started_at: str | None = None
        self._lock = threading.Lock()

    def _loop(self) -> None:
        process = psutil.Process()
        prime_cpu_percent(process)
        while not self._stop_event.is_set():
            sample = sample_resources(process)
            with self._lock:
                self._samples.append(sample)
            self._stop_event.wait(self._interval_seconds)

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("BackgroundProfiler already started")
        self._started_at = datetime.now(UTC).isoformat()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop, name=f"resource-profiler-{self._run_id}", daemon=True
        )
        self._thread.start()

    def stop(self, timeout_seconds: float = 5.0) -> ProfilerReport:
        if self._thread is None:
            raise RuntimeError("BackgroundProfiler was never started")
        self._stop_event.set()
        self._thread.join(timeout_seconds)
        if self._thread.is_alive():
            logger.warning("profiler_thread_join_timed_out", run_id=self._run_id)
        self._thread = None

        with self._lock:
            samples = list(self._samples)

        stopped_at = datetime.now(UTC).isoformat()
        return ProfilerReport(
            run_id=self._run_id,
            started_at=self._started_at or stopped_at,
            stopped_at=stopped_at,
            interval_seconds=self._interval_seconds,
            samples=samples,
            overhead=_summarize_overhead(samples, self._interval_seconds),
            peak_gpu_memory_used_mb=_peak(s.gpu_memory_used_mb for s in samples),
            peak_process_rss_mb=_peak(s.process_rss_mb for s in samples),
        )
