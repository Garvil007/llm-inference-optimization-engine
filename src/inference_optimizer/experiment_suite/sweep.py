"""Day 25 brief item 6 (concurrency half): a small, self-contained
concurrency sweep for one quantization choice, reusing Day 14's own
backend-start -> in-process ASGI app -> Day 10 run_closed_loop pattern
(optimizer/runner.py::_run_group) rather than re-implementing it. Unlike
the baseline stage (which drives the backend directly), this measures
through the real Day 4 FastAPI app, in-process over httpx.ASGITransport --
no real network hop, no separately-running `serve` process needed, same
reasoning Day 14 and Day 15 already documented."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import httpx
from pydantic import BaseModel

from inference_optimizer.api.app import create_app
from inference_optimizer.api.config import ApiSettings
from inference_optimizer.backends import (
    BackendConfig,
    ModelConfig,
    create_backend,
    load_model_config,
)
from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.exceptions import InferenceOptimizerError
from inference_optimizer.experiment_suite.config import ExperimentSuiteConfig, QuantizationChoice
from inference_optimizer.loadtest.closed_loop import run_closed_loop
from inference_optimizer.loadtest.models import ClosedLoopRunResult
from inference_optimizer.logging import get_logger

logger = get_logger(__name__)


class SweepReport(BaseModel):
    choice_id: str
    status: str
    unavailable_reason: str | None = None
    runs: list[ClosedLoopRunResult] = []


async def run_concurrency_sweep(
    choice: QuantizationChoice,
    config: ExperimentSuiteConfig,
    backend_factory: Callable[[str, ModelConfig, BackendConfig], InferenceBackend] | None = None,
) -> SweepReport:
    """`backend_factory` defaults to the real backend registry; tests inject
    a fake, same convention as baseline/runner.py::run_baseline."""
    model_config = load_model_config(choice.model_config_path)
    backend_config = BackendConfig(backend_type=choice.backend_type)
    resolved_backend_factory = backend_factory or create_backend
    backend = resolved_backend_factory(choice.backend_type, model_config, backend_config)

    try:
        await backend.start()
        health = await backend.health_check()
        if not health.healthy:
            raise InferenceOptimizerError(f"Backend reported unhealthy: {health.detail}")
    except InferenceOptimizerError as exc:
        logger.warning("suite_sweep_backend_unavailable", choice_id=choice.id, error=str(exc))
        return SweepReport(choice_id=choice.id, status="unavailable", unavailable_reason=str(exc))

    try:
        api_settings = ApiSettings(
            backend_type=backend.backend_config.backend_type,
            concurrency_limit=max(config.concurrency_levels) + 16,
        )
        app = create_app(settings=api_settings, backend=backend)
        runs: list[ClosedLoopRunResult] = []
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://experiment-suite"
            ) as client:
                for concurrency in config.concurrency_levels:
                    result = await run_closed_loop(
                        client=client,
                        concurrency=concurrency,
                        prompt=config.sweep_prompt,
                        generate_params={"max_tokens": config.sweep_max_tokens},
                        warmup_seconds=config.sweep_warmup_seconds,
                        steady_seconds=config.sweep_steady_seconds,
                        cooldown_seconds=config.sweep_cooldown_seconds,
                        request_timeout_seconds=config.sweep_request_timeout_seconds,
                        token_counter=None,
                    )
                    runs.append(result)
        return SweepReport(choice_id=choice.id, status="completed", runs=runs)
    finally:
        await backend.stop()


def write_sweep_report(report: SweepReport, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{report.choice_id}_sweep.json"
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return path
