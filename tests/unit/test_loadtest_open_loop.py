"""Open-loop tests against the real FastAPI app over an ASGITransport-backed
httpx client, same fake-HTTP-server approach as test_loadtest_closed_loop.py.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi import FastAPI

from inference_optimizer.api.app import create_app
from inference_optimizer.api.config import ApiSettings
from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.backends.models import BackendConfig, HealthStatus, ModelConfig
from inference_optimizer.benchmark.token_counter import FixedTokenCounter
from inference_optimizer.loadtest.open_loop import run_open_loop


def _model_config() -> ModelConfig:
    return ModelConfig(
        name="fake-model",
        tokenizer="fake/tokenizer",
        revision="deadbeef",
        context_limit=2048,
        quantization="Q4_K_M",
        license="apache-2.0",
    )


class FakeBackend(InferenceBackend):
    def __init__(self, delay: float = 0.0) -> None:
        super().__init__(_model_config(), BackendConfig(backend_type="llama-cpp"))
        self._delay = delay

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def health_check(self) -> HealthStatus:
        return HealthStatus(healthy=True, backend_type="llama-cpp", detail="ok", model_loaded=True)

    async def generate_stream(self, prompt: str, **params: object) -> AsyncIterator[str]:
        if self._delay:
            await asyncio.sleep(self._delay)
        yield "a"
        yield "b"


@asynccontextmanager
async def _client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


class TestOpenLoop:
    @pytest.mark.asyncio
    async def test_scheduled_request_count_matches_target_rate(self) -> None:
        app = create_app(settings=ApiSettings(concurrency_limit=50), backend=FakeBackend())
        async with _client(app) as client:
            result = await run_open_loop(
                client=client,
                arrival_rate_per_second=10.0,
                prompt="hi",
                generate_params={},
                warmup_seconds=0.0,
                steady_seconds=0.5,
                cooldown_seconds=0.0,
                request_timeout_seconds=5.0,
                token_counter=FixedTokenCounter([5] * 200),
                seed=42,
            )

        # Poisson arrivals at 10/s over 0.5s: expect roughly 5 requests, not an
        # exact count (that's the nature of a Poisson process -- hence a wide
        # tolerance, not an exact assertion).
        assert 1 <= len(result.outcomes) <= 20
        assert result.achieved_arrival_rate_per_second > 0

    @pytest.mark.asyncio
    async def test_queue_wait_recorded_when_max_inflight_saturated(self) -> None:
        app = create_app(settings=ApiSettings(concurrency_limit=50), backend=FakeBackend(delay=0.1))
        async with _client(app) as client:
            result = await run_open_loop(
                client=client,
                arrival_rate_per_second=20.0,  # fast enough to saturate max_inflight=1
                prompt="hi",
                generate_params={},
                warmup_seconds=0.0,
                steady_seconds=0.3,
                cooldown_seconds=0.0,
                request_timeout_seconds=5.0,
                token_counter=FixedTokenCounter([5] * 200),
                seed=7,
                max_inflight=1,
            )

        waits = [o.queue_wait_ms for o in result.outcomes if o.queue_wait_ms is not None]
        assert len(waits) == len(result.outcomes)
        assert any(wait > 0 for wait in waits)

    @pytest.mark.asyncio
    async def test_no_scheduled_requests_returns_empty_outcomes(self) -> None:
        app = create_app(settings=ApiSettings(), backend=FakeBackend())
        async with _client(app) as client:
            result = await run_open_loop(
                client=client,
                arrival_rate_per_second=1.0,
                prompt="hi",
                generate_params={},
                warmup_seconds=0.0,
                steady_seconds=0.0,
                cooldown_seconds=0.0,
                request_timeout_seconds=5.0,
                token_counter=FixedTokenCounter([5] * 200),
            )

        assert result.outcomes == []
        assert result.summary.measured_requests == 0
