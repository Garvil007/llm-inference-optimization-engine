"""Unit tests for the mocked fault-injecting backend double itself (Day 18) --
separate from tests/unit/test_api_reliability.py, which exercises it through
the real FastAPI app.
"""

from __future__ import annotations

import pytest

from inference_optimizer.exceptions import BackendConnectionError, ResourceExhaustedError
from inference_optimizer.reliability.fault_backend import FaultInjectingBackend


class TestNotResponding:
    @pytest.mark.asyncio
    async def test_health_check_reports_unhealthy(self) -> None:
        backend = FaultInjectingBackend(scenario="not_responding")
        await backend.start()
        status = await backend.health_check()
        assert status.healthy is False

    @pytest.mark.asyncio
    async def test_generate_stream_raises_connection_error(self) -> None:
        backend = FaultInjectingBackend(scenario="not_responding")
        await backend.start()
        with pytest.raises(BackendConnectionError):
            await backend.generate("hi")


class TestProcessTerminated:
    @pytest.mark.asyncio
    async def test_generate_fails_when_never_started(self) -> None:
        backend = FaultInjectingBackend(scenario="none")
        with pytest.raises(BackendConnectionError):
            await backend.generate("hi")

    @pytest.mark.asyncio
    async def test_generate_fails_after_stop(self) -> None:
        backend = FaultInjectingBackend(scenario="none")
        await backend.start()
        assert (await backend.generate("hi")).text
        await backend.stop()
        with pytest.raises(BackendConnectionError):
            await backend.generate("hi")

    @pytest.mark.asyncio
    async def test_restart_recovers(self) -> None:
        backend = FaultInjectingBackend(scenario="none")
        await backend.start()
        await backend.stop()
        await backend.start()
        result = await backend.generate("hi")
        assert result.text


class TestCrashMidStream:
    @pytest.mark.asyncio
    async def test_yields_configured_chunks_then_raises(self) -> None:
        backend = FaultInjectingBackend(
            scenario="crash_mid_stream", chunks=["a", "b", "c"], crash_after_chunks=2
        )
        await backend.start()
        seen: list[str] = []
        with pytest.raises(BackendConnectionError):
            async for chunk in backend.generate_stream("hi"):
                seen.append(chunk)
        assert seen == ["a", "b"]


class TestOom:
    @pytest.mark.asyncio
    async def test_raises_resource_exhausted(self) -> None:
        backend = FaultInjectingBackend(scenario="oom")
        await backend.start()
        with pytest.raises(ResourceExhaustedError):
            await backend.generate("hi")


class TestHang:
    @pytest.mark.asyncio
    async def test_never_yields_within_a_short_deadline(self) -> None:
        import asyncio

        backend = FaultInjectingBackend(scenario="hang", hang_seconds=10.0)
        await backend.start()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(backend.generate("hi"), timeout=0.05)


class TestSetScenario:
    @pytest.mark.asyncio
    async def test_set_scenario_changes_behavior_without_a_new_instance(self) -> None:
        backend = FaultInjectingBackend(scenario="not_responding")
        await backend.start()
        with pytest.raises(BackendConnectionError):
            await backend.generate("hi")
        backend.set_scenario("none")
        result = await backend.generate("hi")
        assert result.text
