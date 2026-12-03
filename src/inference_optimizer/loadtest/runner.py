"""Orchestrates a full Day 10 load-test run: hardware-aware clamping of the
configured concurrency levels, one closed-loop run per allowed level, one
open-loop run per configured arrival rate, and the resulting saturation
finding. Always calls detect_hardware() fresh (never a cached snapshot) per
CLAUDE.md's hardware rule.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

import httpx

from inference_optimizer.backends import load_model_config
from inference_optimizer.benchmark.token_counter import HFTokenizerCounter, TokenCounter
from inference_optimizer.hardware import detect_hardware
from inference_optimizer.loadtest.closed_loop import run_closed_loop
from inference_optimizer.loadtest.comparison import detect_saturation
from inference_optimizer.loadtest.config import LoadTestConfig
from inference_optimizer.loadtest.hardware_limits import clamp_concurrency_levels
from inference_optimizer.loadtest.models import (
    ClosedLoopRunResult,
    LoadTestReport,
    OpenLoopRunResult,
)
from inference_optimizer.loadtest.open_loop import run_open_loop
from inference_optimizer.logging import get_logger

logger = get_logger(__name__)

HttpClientFactory = Callable[[], httpx.AsyncClient]


def _default_http_client_factory(config: LoadTestConfig) -> Callable[[], httpx.AsyncClient]:
    def _factory() -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=config.base_url, timeout=config.request_timeout_seconds)

    return _factory


async def run_load_test(
    config: LoadTestConfig,
    http_client_factory: HttpClientFactory | None = None,
    token_counter: TokenCounter | None = None,
) -> LoadTestReport:
    """`http_client_factory`/`token_counter` default to a real httpx client
    against `config.base_url` and the real HF tokenizer; tests inject an
    ASGITransport-backed client and a fixed counter, same convention as
    baseline/runner.py's backend_factory injection point.
    """
    run_started_at = datetime.now(UTC).isoformat()
    hardware = detect_hardware()
    allowed_levels, skipped_notes = clamp_concurrency_levels(config.concurrency_levels, hardware)
    for note in skipped_notes:
        logger.warning("loadtest_concurrency_level_skipped", reason=note.reason)

    if token_counter is None:
        repo_id = config.tokenizer_repo or load_model_config(config.model_config_path).tokenizer
        token_counter = HFTokenizerCounter(repo_id)

    generate_params: dict[str, object] = (
        {"max_tokens": config.max_tokens} if config.max_tokens is not None else {}
    )

    factory = http_client_factory or _default_http_client_factory(config)

    closed_loop_results: list[ClosedLoopRunResult] = []
    open_loop_results: list[OpenLoopRunResult] = []
    async with factory() as client:
        for concurrency in allowed_levels:
            logger.info("loadtest_closed_loop_starting", concurrency=concurrency)
            closed_result = await run_closed_loop(
                client=client,
                concurrency=concurrency,
                prompt=config.prompt,
                generate_params=generate_params,
                warmup_seconds=config.warmup_seconds,
                steady_seconds=config.steady_seconds,
                cooldown_seconds=config.cooldown_seconds,
                request_timeout_seconds=config.request_timeout_seconds,
                token_counter=token_counter,
            )
            closed_loop_results.append(closed_result)

        for rate in config.arrival_rates_per_second:
            logger.info("loadtest_open_loop_starting", arrival_rate_per_second=rate)
            open_result = await run_open_loop(
                client=client,
                arrival_rate_per_second=rate,
                prompt=config.prompt,
                generate_params=generate_params,
                warmup_seconds=config.warmup_seconds,
                steady_seconds=config.steady_seconds,
                cooldown_seconds=config.cooldown_seconds,
                request_timeout_seconds=config.request_timeout_seconds,
                token_counter=token_counter,
                seed=config.open_loop_seed,
                max_inflight=config.max_open_loop_inflight,
            )
            open_loop_results.append(open_result)

    saturation = detect_saturation(closed_loop_results)

    return LoadTestReport(
        run_started_at=run_started_at,
        hardware_snapshot=hardware.model_dump(),
        hardware_skipped_concurrency_levels=skipped_notes,
        closed_loop_results=closed_loop_results,
        open_loop_results=open_loop_results,
        saturation=saturation,
    )
