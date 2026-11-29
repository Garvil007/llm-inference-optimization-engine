"""Tests for profiler/storage.py: CSV round-trip (always available, stdlib
only) and Parquet's two paths -- graceful skip (returns None, doesn't raise)
when pyarrow isn't installed, and a real round-trip when it is (pyarrow is in
this project's `dev`/`profiling` extras, see pyproject.toml).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

from inference_optimizer.profiler.models import OverheadSummary, ProfilerReport, ResourceSample
from inference_optimizer.profiler.storage import write_csv, write_parquet


def _report() -> ProfilerReport:
    samples = [
        ResourceSample(
            monotonic_seconds=float(i),
            wall_time_utc="2026-01-01T00:00:00+00:00",
            system_cpu_percent=10.0 + i,
            system_ram_used_mb=1000.0,
            system_ram_available_mb=2000.0,
            process_cpu_percent=5.0,
            process_rss_mb=256.0,
            gpu_available=False,
            gpu_utilization_percent=None,
            gpu_memory_used_mb=None,
            gpu_memory_total_mb=None,
            gpu_power_watts=None,
            sample_duration_ms=2.0,
        )
        for i in range(3)
    ]
    return ProfilerReport(
        run_id="run-storage",
        started_at="2026-01-01T00:00:00+00:00",
        stopped_at="2026-01-01T00:00:01+00:00",
        interval_seconds=0.5,
        samples=samples,
        overhead=OverheadSummary(
            sample_count=3,
            mean_sample_duration_ms=2.0,
            max_sample_duration_ms=2.0,
            configured_interval_seconds=0.5,
            overhead_ratio=0.004,
        ),
        peak_gpu_memory_used_mb=None,
        peak_process_rss_mb=256.0,
    )


def test_write_csv_round_trips_all_samples(tmp_path: Path) -> None:
    report = _report()
    path = write_csv(report, tmp_path / "samples.csv")

    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 3
    assert rows[0]["monotonic_seconds"] == "0.0"
    assert rows[2]["system_cpu_percent"] == "12.0"
    assert rows[0]["gpu_available"] == "False"


def test_write_parquet_skips_gracefully_without_raising_when_pyarrow_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)

    result = write_parquet(_report(), tmp_path / "samples.parquet")

    assert result is None
    assert not (tmp_path / "samples.parquet").exists()


def test_write_parquet_round_trips_when_pyarrow_is_installed(tmp_path: Path) -> None:
    pq = pytest.importorskip("pyarrow.parquet")

    report = _report()
    path = write_parquet(report, tmp_path / "samples.parquet")

    assert path is not None
    table = pq.read_table(path)
    assert table.num_rows == 3
    assert table.column("process_rss_mb").to_pylist() == [256.0, 256.0, 256.0]
