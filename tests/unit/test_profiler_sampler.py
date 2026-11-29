"""Mocked-hardware tests for profiler/sampler.py: psutil success/failure paths
and every pynvml success/partial-failure/missing-package path, verifying GPU
metrics are always device-wide (never process-attributed) and every metric
degrades to None independently rather than crashing or fabricating a value.
"""

from __future__ import annotations

import sys
import types

import psutil
import pytest

from inference_optimizer.profiler.sampler import prime_cpu_percent, sample_resources


class _FakeProcess:
    def cpu_percent(self, interval: float | None = None) -> float:
        return 12.5

    def memory_info(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(rss=256 * 1_000_000)


def test_sample_resources_populates_process_and_system_fields_on_success() -> None:
    sample = sample_resources(_FakeProcess())  # type: ignore[arg-type]

    assert sample.process_cpu_percent == 12.5
    assert sample.process_rss_mb == 256.0
    assert sample.system_cpu_percent is not None
    assert sample.system_ram_used_mb is not None
    assert sample.sample_duration_ms >= 0.0


def test_sample_resources_degrades_process_fields_to_none_on_psutil_error() -> None:
    class _FailingProcess:
        def cpu_percent(self, interval: float | None = None) -> float:
            raise psutil.Error("process gone")

        def memory_info(self) -> types.SimpleNamespace:
            raise psutil.Error("process gone")

    sample = sample_resources(_FailingProcess())  # type: ignore[arg-type]

    assert sample.process_cpu_percent is None
    assert sample.process_rss_mb is None


def test_sample_resources_reports_gpu_unavailable_when_pynvml_not_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", None)

    sample = sample_resources(_FakeProcess())  # type: ignore[arg-type]

    assert sample.gpu_available is False
    assert sample.gpu_utilization_percent is None
    assert sample.gpu_memory_used_mb is None
    assert sample.gpu_memory_total_mb is None
    assert sample.gpu_power_watts is None


def _fake_pynvml_module() -> types.ModuleType:
    module = types.ModuleType("pynvml")
    module.nvmlInit = lambda: None  # type: ignore[attr-defined]
    module.nvmlShutdown = lambda: None  # type: ignore[attr-defined]
    module.nvmlDeviceGetCount = lambda: 1  # type: ignore[attr-defined]
    module.nvmlDeviceGetHandleByIndex = lambda index: "handle"  # type: ignore[attr-defined]
    module.nvmlDeviceGetUtilizationRates = lambda handle: types.SimpleNamespace(  # type: ignore[attr-defined]
        gpu=42, memory=10
    )
    module.nvmlDeviceGetMemoryInfo = lambda handle: types.SimpleNamespace(  # type: ignore[attr-defined]
        used=1_000_000_000, total=4_000_000_000
    )
    module.nvmlDeviceGetPowerUsage = lambda handle: 15_000  # type: ignore[attr-defined]
    return module


def test_sample_resources_reports_device_wide_gpu_metrics_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", _fake_pynvml_module())

    sample = sample_resources(_FakeProcess())  # type: ignore[arg-type]

    assert sample.gpu_available is True
    assert sample.gpu_utilization_percent == 42.0
    assert sample.gpu_memory_used_mb == 1000.0
    assert sample.gpu_memory_total_mb == 4000.0
    assert sample.gpu_power_watts == 15.0


def test_sample_resources_degrades_power_alone_when_power_read_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _fake_pynvml_module()

    def _raise_power(handle: str) -> float:
        raise RuntimeError("power metric not supported on this GPU")

    module.nvmlDeviceGetPowerUsage = _raise_power  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pynvml", module)

    sample = sample_resources(_FakeProcess())  # type: ignore[arg-type]

    assert sample.gpu_available is True
    assert sample.gpu_utilization_percent == 42.0
    assert sample.gpu_memory_used_mb == 1000.0
    assert sample.gpu_power_watts is None


def test_sample_resources_reports_gpu_unavailable_when_device_count_is_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _fake_pynvml_module()
    module.nvmlDeviceGetCount = lambda: 0  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pynvml", module)

    sample = sample_resources(_FakeProcess())  # type: ignore[arg-type]

    assert sample.gpu_available is False
    assert sample.gpu_utilization_percent is None


def test_prime_cpu_percent_does_not_raise() -> None:
    prime_cpu_percent(_FakeProcess())  # type: ignore[arg-type]
