"""Closed-loop tests against the real FastAPI app (api/app.py) over an
ASGITransport-backed httpx client -- the "fake HTTP server" the Day 10 brief
asks for: a real app/router/concurrency-limiter stack with a controllable
fake backend swapped in, no real subprocess or network socket involved.
"""

from __future__ import annotations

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
from inference_optimizer.loadtest.closed_loop import run_closed_loop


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
    def __init__(self, chunks: list[str] | None = None) -> None:
        super().__init__(_model_config(), BackendConfig(backend_type="llama-cpp"))
        self._chunks = chunks if chunks is not None else ["a", "b", "c"]

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def health_check(self) -> HealthStatus:
        return HealthStatus(healthy=True, backend_type="llama-cpp", detail="ok", model_loaded=True)

    async def generate_stream(self, prompt: str, **params: object) -> AsyncIterator[str]:
        for chunk in self._chunks:
            yield chunk


@asynccontextmanager
async def _client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


class TestClosedLoop:
    @pytest.mark.asyncio
    async def test_runs_at_fixed_concurrency_and_tags_phases(self) -> None:
        app = create_app(settings=ApiSettings(concurrency_limit=8), backend=FakeBackend())
        async with _client(app) as client:
            result = await run_closed_loop(
                client=client,
                concurrency=3,
                prompt="hi",
                generate_params={},
                warmup_seconds=0.1,
                steady_seconds=0.2,
                cooldown_seconds=0.1,
                request_timeout_seconds=5.0,
                token_counter=FixedTokenCounter([5] * 200),
            )

        assert result.concurrency == 3
        assert {o.client_id for o in result.outcomes} <= {0, 1, 2}
        assert {o.phase for o in result.outcomes} <= {"warmup", "steady", "cooldown"}
        assert all(o.success for o in result.outcomes)
        assert result.summary.measured_requests == sum(
            1 for o in result.outcomes if o.phase == "steady"
        )
        assert result.summary.empty_output_responses == 0

    @pytest.mark.asyncio
    async def test_excludes_warmup_and_cooldown_from_summary(self) -> None:
        app = create_app(settings=ApiSettings(concurrency_limit=4), backend=FakeBackend())
        async with _client(app) as client:
            result = await run_closed_loop(
                client=client,
                concurrency=1,
                prompt="hi",
                generate_params={},
                warmup_seconds=0.15,
                steady_seconds=0.15,
                cooldown_seconds=0.15,
                request_timeout_seconds=5.0,
                token_counter=FixedTokenCounter([5] * 200),
            )

        non_steady = [o for o in result.outcomes if o.phase != "steady"]
        assert len(non_steady) > 0
        assert result.summary.measured_requests == len(
            [o for o in result.outcomes if o.phase == "steady"]
        )

    @pytest.mark.asyncio
    async def test_failed_requests_are_recorded_not_retried(self) -> None:
        app = create_app(settings=ApiSettings(concurrency_limit=1), backend=FakeBackend())
        async with _client(app) as client:
            result = await run_closed_loop(
                client=client,
                concurrency=5,  # deliberately above the server's concurrency_limit=1
                prompt="hi",
                generate_params={},
                warmup_seconds=0.0,
                steady_seconds=0.3,
                cooldown_seconds=0.0,
                request_timeout_seconds=5.0,
                token_counter=FixedTokenCounter([5] * 200),
            )

        statuses = {o.status_code for o in result.outcomes}
        assert 429 in statuses  # admission-rejected responses, recorded, not retried
        assert any(not o.success for o in result.outcomes)
