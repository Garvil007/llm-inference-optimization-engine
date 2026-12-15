"""Day 18: API-level reliability tests against a mocked (FaultInjectingBackend)
backend -- extends tests/unit/test_api.py's coverage with the ten Day 18
failure conditions: backend not responding, request timeout, worker crash,
excessive concurrency (reject and bounded-queue admission control), invalid
input, context-limit, partial streaming, client cancellation, memory
pressure, and controlled restart/recovery.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from inference_optimizer.api.app import create_app
from inference_optimizer.api.config import ApiSettings
from inference_optimizer.api.memory_guard import MemoryGuard
from inference_optimizer.reliability.fault_backend import (
    FaultInjectingBackend,
    default_fault_model_config,
)


@asynccontextmanager
async def _running_async_client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


class TestBackendNotResponding:
    def test_generate_returns_503(self) -> None:
        backend = FaultInjectingBackend(scenario="not_responding")
        app = create_app(settings=ApiSettings(), backend=backend)
        with TestClient(app) as client:
            response = client.post("/generate", json={"prompt": "hi"})
        assert response.status_code == 503
        assert response.json()["error"] == "BackendConnectionError"

    def test_health_reports_unhealthy(self) -> None:
        backend = FaultInjectingBackend(scenario="not_responding")
        app = create_app(settings=ApiSettings(), backend=backend)
        with TestClient(app) as client:
            response = client.get("/health")
        assert response.json()["healthy"] is False


class TestRequestTimeout:
    def test_hanging_backend_returns_504(self) -> None:
        backend = FaultInjectingBackend(scenario="hang", hang_seconds=10.0)
        app = create_app(
            settings=ApiSettings(default_request_timeout_seconds=0.05), backend=backend
        )
        with TestClient(app) as client:
            response = client.post("/generate", json={"prompt": "hi"})
        assert response.status_code == 504


class TestWorkerCrash:
    @pytest.mark.asyncio
    async def test_requests_fail_cleanly_after_backend_stops(self) -> None:
        backend = FaultInjectingBackend(scenario="none")
        app = create_app(settings=ApiSettings(), backend=backend)
        async with _running_async_client(app) as client:
            ok = await client.post("/generate", json={"prompt": "hi"})
            assert ok.status_code == 200
            await backend.stop()
            crashed = await client.post("/generate", json={"prompt": "hi"})
        assert crashed.status_code == 503


class TestExcessiveConcurrency:
    @pytest.mark.asyncio
    async def test_reject_mode_returns_429_past_limit(self) -> None:
        backend = FaultInjectingBackend(scenario="none", delay_seconds=0.2)
        app = create_app(
            settings=ApiSettings(concurrency_limit=1, admission_mode="reject"), backend=backend
        )
        async with _running_async_client(app) as client:
            first = asyncio.create_task(client.post("/generate", json={"prompt": "hi"}))
            await asyncio.sleep(0.05)
            second = await client.post("/generate", json={"prompt": "hi"})
            first_response = await first
        assert first_response.status_code == 200
        assert second.status_code == 429

    @pytest.mark.asyncio
    async def test_queue_mode_admits_a_queued_request_once_a_slot_frees(self) -> None:
        backend = FaultInjectingBackend(scenario="none", delay_seconds=0.1)
        app = create_app(
            settings=ApiSettings(
                concurrency_limit=1,
                admission_mode="queue",
                max_queue_size=1,
                max_queue_wait_seconds=1.0,
            ),
            backend=backend,
        )
        async with _running_async_client(app) as client:
            first = asyncio.create_task(client.post("/generate", json={"prompt": "hi"}))
            await asyncio.sleep(0.02)
            second = await client.post("/generate", json={"prompt": "hi"})
            first_response = await first
        assert first_response.status_code == 200
        assert second.status_code == 200  # queued, then admitted once the slot freed

    @pytest.mark.asyncio
    async def test_queue_mode_still_rejects_when_queue_itself_is_full(self) -> None:
        backend = FaultInjectingBackend(scenario="none", delay_seconds=0.2)
        app = create_app(
            settings=ApiSettings(
                concurrency_limit=1,
                admission_mode="queue",
                max_queue_size=0,
                max_queue_wait_seconds=1.0,
            ),
            backend=backend,
        )
        async with _running_async_client(app) as client:
            first = asyncio.create_task(client.post("/generate", json={"prompt": "hi"}))
            await asyncio.sleep(0.02)
            second = await client.post("/generate", json={"prompt": "hi"})
            await first
        assert second.status_code == 429


class TestInvalidInput:
    @pytest.mark.parametrize(
        "payload",
        [
            {},
            {"prompt": ""},
            {"prompt": "hi", "temperature": 5.0},
            {"prompt": "hi", "max_tokens": -1},
            {"prompt": "hi", "top_p": 2.0},
        ],
    )
    def test_malformed_requests_are_rejected(self, payload: dict[str, object]) -> None:
        backend = FaultInjectingBackend(scenario="none")
        app = create_app(settings=ApiSettings(), backend=backend)
        with TestClient(app) as client:
            response = client.post("/generate", json=payload)
        assert response.status_code == 422
        assert backend.call_count == 0  # never reached the backend


class TestContextLimitExceeded:
    def test_oversized_prompt_is_rejected_before_reaching_backend(self) -> None:
        backend = FaultInjectingBackend(
            scenario="none", model_config=default_fault_model_config(context_limit=64)
        )
        app = create_app(settings=ApiSettings(), backend=backend)
        with TestClient(app) as client:
            response = client.post(
                "/generate", json={"prompt": "word " * 500, "max_tokens": 16}
            )
        assert response.status_code == 422
        assert response.json()["error"] == "context_limit_exceeded"
        assert backend.call_count == 0

    def test_prompt_within_limit_still_succeeds(self) -> None:
        backend = FaultInjectingBackend(
            scenario="none", model_config=default_fault_model_config(context_limit=64)
        )
        app = create_app(settings=ApiSettings(), backend=backend)
        with TestClient(app) as client:
            response = client.post("/generate", json={"prompt": "hi", "max_tokens": 8})
        assert response.status_code == 200


class TestPartialStreaming:
    def test_partial_chunks_precede_an_explicit_error_event(self) -> None:
        backend = FaultInjectingBackend(
            scenario="crash_mid_stream", chunks=["The", " answer", " is", " red"],
            crash_after_chunks=2,
        )
        app = create_app(settings=ApiSettings(), backend=backend)
        with TestClient(app) as client, client.stream(
            "POST", "/generate/stream", json={"prompt": "hi"}
        ) as response:
            assert response.status_code == 200
            lines = [line for line in response.iter_lines() if line]
        assert any('"text": "The"' in line for line in lines)
        assert any('"text": " answer"' in line for line in lines)
        assert any('"error"' in line for line in lines)
        assert lines[-1] != "data: [DONE]"  # stream ended on the error, not completion


class TestClientCancellation:
    @pytest.mark.asyncio
    async def test_cancelling_a_stream_releases_its_admission_slot(self) -> None:
        backend = FaultInjectingBackend(
            scenario="none", chunks=["a", "b", "c", "d", "e"], delay_seconds=0.2
        )
        app = create_app(settings=ApiSettings(concurrency_limit=1), backend=backend)
        async with _running_async_client(app) as client:

            async def _consume() -> None:
                async with client.stream(
                    "POST", "/generate/stream", json={"prompt": "hi"}
                ) as response:
                    async for _line in response.aiter_lines():
                        pass

            task = asyncio.create_task(_consume())
            await asyncio.sleep(0.05)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

            # A follow-up should not be rejected (429) just because the first
            # request was cancelled rather than completed -- the slot must be
            # released, not leaked.
            follow_up = await client.post("/generate", json={"prompt": "hi"})
        assert follow_up.status_code == 200


class TestMemoryPressure:
    def test_requests_rejected_with_503_under_simulated_low_memory(self) -> None:
        backend = FaultInjectingBackend(scenario="none")
        guard = MemoryGuard(min_available_mb=1000.0, available_mb_fn=lambda: 1.0)
        app = create_app(settings=ApiSettings(), backend=backend, memory_guard=guard)
        with TestClient(app) as client:
            response = client.post("/generate", json={"prompt": "hi"})
        assert response.status_code == 503
        assert response.json()["error"] == "insufficient_memory"
        assert backend.call_count == 0

    def test_disabled_guard_never_rejects(self) -> None:
        backend = FaultInjectingBackend(scenario="none")
        guard = MemoryGuard(min_available_mb=0.0, available_mb_fn=lambda: 1.0)
        app = create_app(settings=ApiSettings(), backend=backend, memory_guard=guard)
        with TestClient(app) as client:
            response = client.post("/generate", json={"prompt": "hi"})
        assert response.status_code == 200


class TestRestartRecovery:
    @pytest.mark.asyncio
    async def test_service_recovers_after_a_controlled_restart(self) -> None:
        backend = FaultInjectingBackend(scenario="none")
        app = create_app(settings=ApiSettings(), backend=backend)
        async with _running_async_client(app) as client:
            before = await client.post("/generate", json={"prompt": "hi"})
            await backend.stop()
            during_fault = await client.post("/generate", json={"prompt": "hi"})
            await backend.start()
            after_restart = await client.post("/generate", json={"prompt": "hi"})
        assert before.status_code == 200
        assert during_fault.status_code == 503
        assert after_restart.status_code == 200
