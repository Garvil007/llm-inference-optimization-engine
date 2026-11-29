"""Tests for profiler/background.py's BackgroundProfiler: monotonic, strictly
non-decreasing sample timestamps; non-blocking start/stop; overhead summary
correctness; and the start-twice/stop-without-start misuse guards. Patches
sample_resources to a deterministic fake so timing assertions aren't flaky on
a loaded CI/dev machine (real-hardware sampling is already covered by
test_profiler_sampler.py).
"""

from __future__ import annotations

import threading
import time

import pytest

from inference_optimizer.profiler import background as background_module
from inference_optimizer.profiler.background import BackgroundProfiler
from inference_optimizer.profiler.models import ResourceSample


def _fake_sample(duration_ms: float, monotonic_seconds: float) -> ResourceSample:
    return ResourceSample(
        monotonic_seconds=monotonic_seconds,
        wall_time_utc="2026-01-01T00:00:00+00:00",
        system_cpu_percent=1.0,
        system_ram_used_mb=1.0,
        system_ram_available_mb=1.0,
        process_cpu_percent=1.0,
        process_rss_mb=1.0,
        gpu_available=False,
        gpu_utilization_percent=None,
        gpu_memory_used_mb=None,
        gpu_memory_total_mb=None,
        gpu_power_watts=None,
        sample_duration_ms=duration_ms,
    )


def test_background_profiler_collects_monotonic_non_decreasing_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counter = {"n": 0}

    def _stub_sample_resources(process: object) -> ResourceSample:
        counter["n"] += 1
        return _fake_sample(duration_ms=1.0, monotonic_seconds=time.monotonic())

    monkeypatch.setattr(background_module, "sample_resources", _stub_sample_resources)

    profiler = BackgroundProfiler(run_id="run-1", interval_seconds=0.02)
    profiler.start()
    time.sleep(0.12)
    report = profiler.stop()

    assert report.run_id == "run-1"
    assert len(report.samples) >= 2
    timestamps = [s.monotonic_seconds for s in report.samples]
    assert timestamps == sorted(timestamps)
    assert report.overhead.sample_count == len(report.samples)
    assert report.overhead.mean_sample_duration_ms == pytest.approx(1.0)
    assert report.overhead.overhead_ratio is not None


def test_background_profiler_does_not_block_the_caller() -> None:
    def _slow_sample(process: object) -> ResourceSample:
        time.sleep(0.5)
        return _fake_sample(duration_ms=500.0, monotonic_seconds=time.monotonic())

    profiler = BackgroundProfiler(run_id="run-2", interval_seconds=0.5)
    main_thread_blocked = threading.Event()

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(background_module, "sample_resources", _slow_sample)
        started = time.perf_counter()
        profiler.start()
        elapsed = time.perf_counter() - started
        main_thread_blocked.set()

    profiler.stop()
    assert elapsed < 0.1  # start() returns immediately; sampling happens on its own thread


def test_background_profiler_rejects_non_positive_interval() -> None:
    with pytest.raises(ValueError):
        BackgroundProfiler(run_id="run-3", interval_seconds=0)


def test_background_profiler_rejects_double_start() -> None:
    profiler = BackgroundProfiler(run_id="run-4", interval_seconds=1.0)
    profiler.start()
    with pytest.raises(RuntimeError):
        profiler.start()
    profiler.stop()


def test_background_profiler_rejects_stop_without_start() -> None:
    profiler = BackgroundProfiler(run_id="run-5", interval_seconds=1.0)
    with pytest.raises(RuntimeError):
        profiler.stop()


def test_background_profiler_overhead_is_empty_summary_with_zero_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An interval longer than the run means the loop may tick zero times
    # before stop() fires -- overhead must report None, not a fabricated 0.
    profiler = BackgroundProfiler(run_id="run-6", interval_seconds=10.0)
    profiler.start()
    report = profiler.stop()

    if report.overhead.sample_count == 0:
        assert report.overhead.mean_sample_duration_ms is None
        assert report.overhead.overhead_ratio is None
