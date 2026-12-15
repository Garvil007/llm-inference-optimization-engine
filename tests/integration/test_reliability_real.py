"""Day 18: safe real-backend reliability check -- a small, bounded sustained
load against the real llama.cpp backend (concurrency capped low, short
duration, generous timeout) plus a controlled stop/start restart, run
through the real FastAPI app over an ASGI transport (no network socket, no
extra process beyond llama_cpp.server itself). Skipped by default: needs the
`serving` extra and the downloaded GGUF, same convention as
test_llama_cpp_smoke.py.

Deliberately conservative limits (concurrency_limit=2, 6 total requests,
short prompt/max_tokens) -- this is a safety check that the real backend
degrades/recovers cleanly under a brief restart, not a capacity benchmark
(see Day 10's load-test engine for that).

Run explicitly with:
    RUN_REAL_BACKEND_TESTS=1 pytest tests/integration/test_reliability_real.py -v -s
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

from inference_optimizer.api.app import create_app
from inference_optimizer.api.config import ApiSettings
from inference_optimizer.backends.config_loader import load_model_config
from inference_optimizer.backends.registry import create_backend

_DEFAULT_CONFIG_PATH = Path("configs/models/qwen2.5-0.5b-instruct.yaml")

pytestmark = pytest.mark.real_backend

_SKIP_REASON = "Set RUN_REAL_BACKEND_TESTS=1 to run the real reliability check."


@pytest.mark.skipif(os.environ.get("RUN_REAL_BACKEND_TESTS") != "1", reason=_SKIP_REASON)
class TestRealBackendReliability:
    @pytest.mark.asyncio
    async def test_small_bounded_load_then_controlled_restart_recovers(self) -> None:
        model_config = load_model_config(_DEFAULT_CONFIG_PATH)
        assert model_config.llama_cpp is not None
        if not model_config.llama_cpp.model_path.exists():
            pytest.skip(
                f"GGUF not found at {model_config.llama_cpp.model_path}; download it "
                "first (see README.md)."
            )

        backend = create_backend("llama-cpp", model_config)
        settings = ApiSettings(
            backend_type="llama-cpp",
            concurrency_limit=2,
            default_request_timeout_seconds=60.0,
        )
        app = create_app(settings=settings, backend=backend)

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://real-reliability-test"
            ) as client:
                payload = {"prompt": "Say the single word: hello", "max_tokens": 8}

                before_statuses = [
                    (await client.post("/generate", json=payload)).status_code
                    for _ in range(3)
                ]
                assert before_statuses == [200, 200, 200]

                await backend.stop()
                during_fault = await client.post("/generate", json=payload)
                assert during_fault.status_code == 503

                await backend.start()
                after_statuses = [
                    (await client.post("/generate", json=payload)).status_code
                    for _ in range(3)
                ]
                assert after_statuses == [200, 200, 200]
