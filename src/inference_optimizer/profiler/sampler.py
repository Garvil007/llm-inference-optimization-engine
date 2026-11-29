"""Single-tick resource sampling: psutil for CPU/RAM (system-wide and
process-specific), pynvml for GPU utilization/memory/power. Every metric
degrades to None independently on any read failure or missing hardware/driver
-- a profiling run must never report a fabricated resource number. GPU
metrics are device-wide (whole-GPU), never process-attributed; see
hardware/detector.py and baseline/resources.py for the same caveat applied
elsewhere in this project.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

import psutil

from inference_optimizer.logging import get_logger
from inference_optimizer.profiler.models import ResourceSample

logger = get_logger(__name__)


def prime_cpu_percent(process: psutil.Process) -> None:
    """psutil's cpu_percent(interval=None) reports the delta since the
    *previous* call on that same Process/global state -- the first call is
    meaningless (always 0.0) and must be discarded before sampling starts.
    """
    psutil.cpu_percent(interval=None)
    process.cpu_percent(interval=None)


def _gpu_sample() -> tuple[bool, float | None, float | None, float | None, float | None]:
    try:
        import pynvml
    except ImportError:
        return False, None, None, None, None

    try:
        pynvml.nvmlInit()
    except Exception as exc:  # pynvml raises its own NVMLError hierarchy
        logger.warning("profiler_gpu_init_failed", error=str(exc))
        return False, None, None, None, None

    try:
        if pynvml.nvmlDeviceGetCount() == 0:
            return False, None, None, None, None
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)

        utilization_percent: float | None = None
        try:
            utilization_percent = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        except Exception as exc:
            logger.warning("profiler_gpu_utilization_unavailable", error=str(exc))

        memory_used_mb: float | None = None
        memory_total_mb: float | None = None
        try:
            memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            memory_used_mb = round(memory_info.used / 1e6, 2)
            memory_total_mb = round(memory_info.total / 1e6, 2)
        except Exception as exc:
            logger.warning("profiler_gpu_memory_unavailable", error=str(exc))

        power_watts: float | None = None
        try:
            power_watts = round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000, 2)
        except Exception as exc:
            logger.warning("profiler_gpu_power_unavailable", error=str(exc))

        return True, utilization_percent, memory_used_mb, memory_total_mb, power_watts
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception as exc:
            logger.warning("profiler_gpu_shutdown_failed", error=str(exc))


def sample_resources(process: psutil.Process) -> ResourceSample:
    sample_start = time.perf_counter()
    monotonic_seconds = time.monotonic()
    wall_time_utc = datetime.now(UTC).isoformat()

    system_cpu_percent: float | None = None
    system_ram_used_mb: float | None = None
    system_ram_available_mb: float | None = None
    try:
        system_cpu_percent = psutil.cpu_percent(interval=None)
        virtual_memory = psutil.virtual_memory()
        system_ram_used_mb = round(virtual_memory.used / 1e6, 2)
        system_ram_available_mb = round(virtual_memory.available / 1e6, 2)
    except psutil.Error as exc:
        logger.warning("profiler_system_sample_failed", error=str(exc))

    process_cpu_percent: float | None = None
    process_rss_mb: float | None = None
    try:
        process_cpu_percent = process.cpu_percent(interval=None)
        process_rss_mb = round(process.memory_info().rss / 1e6, 2)
    except psutil.Error as exc:
        logger.warning("profiler_process_sample_failed", error=str(exc))

    gpu_available, gpu_util, gpu_mem_used, gpu_mem_total, gpu_power = _gpu_sample()

    sample_duration_ms = (time.perf_counter() - sample_start) * 1000
    return ResourceSample(
        monotonic_seconds=monotonic_seconds,
        wall_time_utc=wall_time_utc,
        system_cpu_percent=system_cpu_percent,
        system_ram_used_mb=system_ram_used_mb,
        system_ram_available_mb=system_ram_available_mb,
        process_cpu_percent=process_cpu_percent,
        process_rss_mb=process_rss_mb,
        gpu_available=gpu_available,
        gpu_utilization_percent=gpu_util,
        gpu_memory_used_mb=gpu_mem_used,
        gpu_memory_total_mb=gpu_mem_total,
        gpu_power_watts=gpu_power,
        sample_duration_ms=sample_duration_ms,
    )
