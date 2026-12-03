"""Unit tests for the hardware-aware concurrency clamp (requirement 2)."""

from __future__ import annotations

from inference_optimizer.hardware.models import (
    CPUInfo,
    DiskInfo,
    GPUInfo,
    HardwareReport,
    MemoryInfo,
    SoftwareInfo,
)
from inference_optimizer.loadtest.hardware_limits import (
    clamp_concurrency_levels,
    safe_concurrency_ceiling,
)


def _hardware(logical_cores: int | None) -> HardwareReport:
    return HardwareReport(
        os_name="Windows",
        os_version="11",
        python_version="3.12.0",
        cpu=CPUInfo(
            physical_cores=logical_cores, logical_cores=logical_cores, architecture="AMD64"
        ),
        memory=MemoryInfo(total_gb=16.0, available_gb=8.0),
        gpu=GPUInfo(available=False),
        disk=DiskInfo(total_gb=100.0, free_gb=50.0, path="C:\\"),
        software=SoftwareInfo(docker_available=False),
    )


class TestSafeConcurrencyCeiling:
    def test_ceiling_is_2x_logical_cores(self) -> None:
        assert safe_concurrency_ceiling(_hardware(4)) == 8

    def test_ceiling_falls_back_to_1_when_cores_unknown(self) -> None:
        assert safe_concurrency_ceiling(_hardware(None)) == 2


class TestClampConcurrencyLevels:
    def test_levels_within_ceiling_all_allowed(self) -> None:
        allowed, skipped = clamp_concurrency_levels([1, 2, 4], _hardware(4))
        assert allowed == [1, 2, 4]
        assert skipped == []

    def test_levels_above_ceiling_are_skipped_with_real_reason(self) -> None:
        allowed, skipped = clamp_concurrency_levels([1, 2, 4, 8, 16, 32], _hardware(4))
        assert allowed == [1, 2, 4, 8]
        assert [note.requested_value for note in skipped] == [16.0, 32.0]
        assert "8 = 2x 4 logical cores" in skipped[0].reason
