"""Day 18 reliability/fault-injection scenario runner. Drives the real FastAPI
app (inference_optimizer.api.app.create_app) in-process over an ASGI
transport -- same httpx.ASGITransport pattern loadtest/runner.py uses against
a real server, except here there is no server: every scenario wires a
FaultInjectingBackend (see fault_backend.py) and, for the memory-pressure
scenario, a MemoryGuard with an injected fake reading, so nothing here ever
depends on or exhausts real host resources.

Each `_run_*` function implements exactly one Day 18 requirement (1-10 in
the brief) and returns one ScenarioResult; `run_reliability_suite` runs all
of them and aggregates. Requirement 5 (invalid input) and 6 (context limit)
need no backend fault at all -- they exercise validation that already runs
before any backend call, so both use a healthy FaultInjectingBackend.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from datetime import UTC, datetime

import httpx
from fastapi import FastAPI

from inference_optimizer.api.app import create_app
from inference_optimizer.api.config import ApiSettings
from inference_optimizer.api.memory_guard import MemoryGuard
from inference_optimizer.benchmark.aggregate import _stats
from inference_optimizer.reliability.config import ReliabilityConfig
from inference_optimizer.reliability.fault_backend import (
    FaultInjectingBackend,
    default_fault_model_config,
)
from inference_optimizer.reliability.models import (
    RecoveryObservation,
    ReliabilitySuiteReport,
    ScenarioAttempt,
    ScenarioResult,
)

_REJECTION_ERROR_TYPES = {"too_many_requests", "insufficient_memory", "context_limit_exceeded"}


def _classify_error(status_code: int, body: dict[str, object]) -> str:
    label = body.get("error")
    if isinstance(label, str):
        return label
    return f"http_{status_code}"


async def _issue(
    client: httpx.AsyncClient,
    index: int,
    payload: dict[str, object],
    timeout_seconds: float,
    after_recovery: bool = False,
    path: str = "/generate",
) -> ScenarioAttempt:
    start = time.perf_counter()
    try:
        response = await client.post(path, json=payload, timeout=timeout_seconds + 5.0)
    except httpx.TimeoutException:
        return ScenarioAttempt(
            index=index,
            success=False,
            error_type="client_timeout",
            latency_ms=(time.perf_counter() - start) * 1000,
            after_recovery=after_recovery,
        )
    latency_ms = (time.perf_counter() - start) * 1000
    if response.status_code == 200:
        return ScenarioAttempt(
            index=index, success=True, status_code=200, latency_ms=latency_ms,
            after_recovery=after_recovery,
        )
    if response.status_code == 422:
        error_type = "validation_error"
        try:
            body = response.json()
            detail = body.get("error") or body.get("detail")
            if isinstance(detail, str):
                error_type = detail
        except ValueError:
            pass
    else:
        try:
            body = response.json()
        except ValueError:
            body = {}
        error_type = _classify_error(response.status_code, body if isinstance(body, dict) else {})
    return ScenarioAttempt(
        index=index, success=False, status_code=response.status_code, error_type=error_type,
        latency_ms=latency_ms, after_recovery=after_recovery,
    )


async def _issue_stream(
    client: httpx.AsyncClient, index: int, payload: dict[str, object], timeout_seconds: float
) -> ScenarioAttempt:
    """Like _issue, but for /generate/stream: a mid-stream crash still returns
    HTTP 200 -- the failure shows up as an "error" SSE event inside the body
    (see api/app.py's event_source()), so success requires both status 200
    and no error event, not status alone."""
    start = time.perf_counter()
    saw_error = False
    try:
        async with client.stream(
            "POST", "/generate/stream", json=payload, timeout=timeout_seconds + 5.0
        ) as response:
            if response.status_code != 200:
                return ScenarioAttempt(
                    index=index, success=False, status_code=response.status_code,
                    error_type=f"http_{response.status_code}",
                    latency_ms=(time.perf_counter() - start) * 1000,
                )
            async for line in response.aiter_lines():
                if '"error"' in line:
                    saw_error = True
    except httpx.TimeoutException:
        return ScenarioAttempt(
            index=index, success=False, error_type="client_timeout",
            latency_ms=(time.perf_counter() - start) * 1000,
        )
    latency_ms = (time.perf_counter() - start) * 1000
    return ScenarioAttempt(
        index=index, success=not saw_error, status_code=200,
        error_type="stream_crash_mid_stream" if saw_error else None, latency_ms=latency_ms,
    )


def _summarize(scenario: str, description: str, attempts: list[ScenarioAttempt]) -> ScenarioResult:
    successful = [a for a in attempts if a.success]
    failed = [a for a in attempts if not a.success]
    rejected = [a for a in failed if a.error_type in _REJECTION_ERROR_TYPES]
    error_types: dict[str, int] = {}
    for attempt in failed:
        key = attempt.error_type or "unknown"
        error_types[key] = error_types.get(key, 0) + 1
    total = len(attempts)
    return ScenarioResult(
        scenario=scenario,
        description=description,
        total_requests=total,
        successful_requests=len(successful),
        failed_requests=len(failed),
        rejected_requests=len(rejected),
        failure_rate=(len(failed) / total) if total else 0.0,
        rejection_rate=(len(rejected) / total) if total else 0.0,
        error_types=error_types,
        latency_ms=_stats([a.latency_ms for a in attempts]),
        attempts=attempts,
    )


def _app_for(
    backend: FaultInjectingBackend,
    settings: ApiSettings | None = None,
    memory_guard: MemoryGuard | None = None,
) -> FastAPI:
    return create_app(
        settings=settings or ApiSettings(), backend=backend, memory_guard=memory_guard
    )


def _client_for(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://reliability-test"
    )


async def _run_baseline(cfg: ReliabilityConfig) -> ScenarioResult:
    backend = FaultInjectingBackend(scenario="none")
    app = _app_for(backend)
    async with app.router.lifespan_context(app), _client_for(app) as client:
        attempts = list(
            await asyncio.gather(
                *(
                    _issue(client, i, {"prompt": cfg.prompt, "max_tokens": cfg.max_tokens},
                            cfg.request_timeout_seconds)
                    for i in range(cfg.requests_per_scenario)
                )
            )
        )
    return _summarize(
        "baseline", "Healthy backend, no fault injected -- reference latency/success rate.",
        attempts,
    )


async def _run_backend_not_responding(cfg: ReliabilityConfig) -> ScenarioResult:
    backend = FaultInjectingBackend(scenario="not_responding")
    app = _app_for(backend)
    async with app.router.lifespan_context(app), _client_for(app) as client:
        attempts = list(
            await asyncio.gather(
                *(
                    _issue(client, i, {"prompt": cfg.prompt, "max_tokens": cfg.max_tokens},
                            cfg.request_timeout_seconds)
                    for i in range(cfg.requests_per_scenario)
                )
            )
        )
    return _summarize(
        "backend_not_responding",
        "Backend unreachable: every request should fail fast with a typed 503, "
        "never hang.",
        attempts,
    )


async def _run_request_timeout(cfg: ReliabilityConfig) -> ScenarioResult:
    backend = FaultInjectingBackend(scenario="hang", hang_seconds=cfg.hang_seconds)
    settings = ApiSettings(
        default_request_timeout_seconds=cfg.request_timeout_seconds,
        # Admit every request at once so this scenario isolates the timeout
        # behavior itself, rather than conflating it with admission rejection
        # (the default concurrency_limit would otherwise 429 most of these).
        concurrency_limit=cfg.requests_per_scenario,
    )
    app = _app_for(backend, settings)
    async with app.router.lifespan_context(app), _client_for(app) as client:
        attempts = list(
            await asyncio.gather(
                *(
                    _issue(client, i, {"prompt": cfg.prompt, "max_tokens": cfg.max_tokens},
                            cfg.request_timeout_seconds)
                    for i in range(cfg.requests_per_scenario)
                )
            )
        )
    return _summarize(
        "request_timeout",
        f"Backend never responds: requests should be cut off at "
        f"{cfg.request_timeout_seconds}s with a 504, not hang indefinitely.",
        attempts,
    )


async def _run_worker_crash(cfg: ReliabilityConfig) -> ScenarioResult:
    backend = FaultInjectingBackend(scenario="none")
    app = _app_for(backend)
    attempts: list[ScenarioAttempt] = []
    half = max(1, cfg.requests_per_scenario // 2)
    async with app.router.lifespan_context(app), _client_for(app) as client:
        before = await asyncio.gather(
            *(
                _issue(client, i, {"prompt": cfg.prompt, "max_tokens": cfg.max_tokens},
                        cfg.request_timeout_seconds)
                for i in range(half)
            )
        )
        attempts.extend(before)
        await backend.stop()  # simulates the worker process dying mid-run
        after = await asyncio.gather(
            *(
                _issue(client, half + i, {"prompt": cfg.prompt, "max_tokens": cfg.max_tokens},
                        cfg.request_timeout_seconds)
                for i in range(cfg.requests_per_scenario - half)
            )
        )
        attempts.extend(after)
    return _summarize(
        "worker_crash",
        f"Backend process terminated after {half} successful requests: subsequent "
        "requests should fail cleanly (503), not hang or crash the API process.",
        attempts,
    )


async def _run_excessive_concurrency(cfg: ReliabilityConfig, mode: str) -> ScenarioResult:
    backend = FaultInjectingBackend(scenario="none", delay_seconds=cfg.slow_backend_delay_seconds)
    settings = ApiSettings(
        concurrency_limit=cfg.excessive_concurrency_limit,
        admission_mode=mode,  # type: ignore[arg-type]
        max_queue_size=cfg.queue_max_size,
        max_queue_wait_seconds=cfg.queue_max_wait_seconds,
    )
    app = _app_for(backend, settings)
    async with app.router.lifespan_context(app), _client_for(app) as client:
        attempts = list(
            await asyncio.gather(
                *(
                    _issue(client, i, {"prompt": cfg.prompt, "max_tokens": cfg.max_tokens},
                            cfg.request_timeout_seconds)
                    for i in range(cfg.excessive_concurrency_requests)
                )
            )
        )
    description = (
        f"{cfg.excessive_concurrency_requests} concurrent requests against a "
        f"concurrency_limit of {cfg.excessive_concurrency_limit} "
        f"(admission_mode={mode}): "
        + (
            "over-limit requests are rejected immediately (429)."
            if mode == "reject"
            else f"up to {cfg.queue_max_size} over-limit requests may wait "
            f"{cfg.queue_max_wait_seconds}s for a slot before being rejected."
        )
    )
    return _summarize(f"excessive_concurrency_{mode}", description, attempts)


async def _run_invalid_input(cfg: ReliabilityConfig) -> ScenarioResult:
    backend = FaultInjectingBackend(scenario="none")
    app = _app_for(backend)
    payloads: list[dict[str, object]] = [
        {},
        {"prompt": ""},
        {"prompt": "hi", "temperature": 5.0},
        {"prompt": "hi", "max_tokens": -1},
        {"prompt": "hi", "top_p": 2.0},
        {"prompt": "x" * 40_000},
    ]
    async with app.router.lifespan_context(app), _client_for(app) as client:
        attempts = list(
            await asyncio.gather(
                *(
                    _issue(client, i, payload, cfg.request_timeout_seconds)
                    for i, payload in enumerate(payloads)
                )
            )
        )
    return _summarize(
        "invalid_input",
        "Malformed requests (missing/empty prompt, out-of-range params, oversized "
        "prompt) should all be rejected with 422, never reach the backend.",
        attempts,
    )


async def _run_context_limit_exceeded(cfg: ReliabilityConfig) -> ScenarioResult:
    backend = FaultInjectingBackend(
        scenario="none", model_config=default_fault_model_config(context_limit=64)
    )
    app = _app_for(backend)
    async with app.router.lifespan_context(app), _client_for(app) as client:
        oversized = await _issue(
            client, 0, {"prompt": "word " * 500, "max_tokens": 16}, cfg.request_timeout_seconds
        )
        within_limit = await _issue(
            client, 1, {"prompt": "hi", "max_tokens": 8}, cfg.request_timeout_seconds
        )
    return _summarize(
        "context_limit_exceeded",
        "A prompt whose estimated token count exceeds the model's context_limit "
        "(64) is rejected with 422 before reaching the backend; a short prompt "
        "within the limit still succeeds (no false positive).",
        [oversized, within_limit],
    )


async def _run_partial_streaming(cfg: ReliabilityConfig) -> ScenarioResult:
    backend = FaultInjectingBackend(
        scenario="crash_mid_stream",
        chunks=["The", " answer", " is", " red"],
        crash_after_chunks=cfg.crash_after_chunks,
    )
    app = _app_for(backend)
    async with app.router.lifespan_context(app), _client_for(app) as client:
        attempts = list(
            await asyncio.gather(
                *(
                    _issue_stream(
                        client, i, {"prompt": cfg.prompt, "max_tokens": cfg.max_tokens},
                        cfg.request_timeout_seconds,
                    )
                    for i in range(cfg.requests_per_scenario)
                )
            )
        )
    return _summarize(
        "partial_streaming",
        f"Backend yields {cfg.crash_after_chunks} chunk(s) then crashes mid-stream: "
        "clients should see the partial text followed by an explicit error event, "
        "not a silently truncated or corrupted stream.",
        attempts,
    )


async def _run_client_cancellation(cfg: ReliabilityConfig) -> ScenarioResult:
    backend = FaultInjectingBackend(
        scenario="none",
        chunks=["a", "b", "c", "d", "e"],
        delay_seconds=cfg.slow_backend_delay_seconds,
    )
    settings = ApiSettings(concurrency_limit=1)
    app = _app_for(backend, settings)
    attempts: list[ScenarioAttempt] = []

    async def _consume_until_cancelled(client: httpx.AsyncClient) -> None:
        async with client.stream(
            "POST", "/generate/stream", json={"prompt": cfg.prompt}
        ) as response:
            async for _line in response.aiter_lines():
                pass

    async with app.router.lifespan_context(app), _client_for(app) as client:
        task = asyncio.create_task(_consume_until_cancelled(client))
        await asyncio.sleep(cfg.slow_backend_delay_seconds * 1.5)
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        attempts.append(
            ScenarioAttempt(
                index=0, success=True, status_code=None, error_type="cancelled_ok",
                latency_ms=0.0,
            )
        )
        # If the admission slot was correctly released on cancellation, a second
        # request (limit=1) should succeed immediately rather than be rejected.
        follow_up = await _issue(
            client, 1, {"prompt": cfg.prompt, "max_tokens": cfg.max_tokens},
            cfg.request_timeout_seconds,
        )
        attempts.append(follow_up)
    return _summarize(
        "client_cancellation",
        "Client cancels a streaming request mid-flight; the admission slot it held "
        "must be released so a subsequent request (concurrency_limit=1) is not "
        "incorrectly rejected.",
        attempts,
    )


async def _run_memory_pressure(cfg: ReliabilityConfig) -> ScenarioResult:
    backend = FaultInjectingBackend(scenario="none")
    guard = MemoryGuard(
        min_available_mb=cfg.min_available_memory_mb_for_guard_test,
        available_mb_fn=lambda: 1.0,  # fake reading; never touches real host memory
    )
    app = _app_for(backend, memory_guard=guard)
    async with app.router.lifespan_context(app), _client_for(app) as client:
        attempts = list(
            await asyncio.gather(
                *(
                    _issue(client, i, {"prompt": cfg.prompt, "max_tokens": cfg.max_tokens},
                            cfg.request_timeout_seconds)
                    for i in range(cfg.requests_per_scenario)
                )
            )
        )
    return _summarize(
        "memory_pressure",
        "Simulated low available memory (fake reading, real host RAM untouched): "
        "every request should be rejected with 503 before reaching the backend.",
        attempts,
    )


async def _run_restart_recovery(cfg: ReliabilityConfig) -> ScenarioResult:
    backend = FaultInjectingBackend(scenario="none")
    app = _app_for(backend)
    attempts: list[ScenarioAttempt] = []
    async with app.router.lifespan_context(app), _client_for(app) as client:
        before = await asyncio.gather(
            *(
                _issue(client, i, {"prompt": cfg.prompt, "max_tokens": cfg.max_tokens},
                        cfg.request_timeout_seconds)
                for i in range(cfg.restart_recovery_requests_before)
            )
        )
        attempts.extend(before)

        await backend.stop()
        fault_start = cfg.restart_recovery_requests_before
        during = await asyncio.gather(
            *(
                _issue(client, fault_start + i,
                        {"prompt": cfg.prompt, "max_tokens": cfg.max_tokens},
                        cfg.request_timeout_seconds)
                for i in range(cfg.restart_recovery_requests_before)
            )
        )
        attempts.extend(during)

        await backend.start()
        restart_perf = time.perf_counter()
        after_start = fault_start + len(during)
        first_success_at: float | None = None
        after: list[ScenarioAttempt] = []
        for i in range(cfg.restart_recovery_requests_after):
            attempt = await _issue(
                client, after_start + i, {"prompt": cfg.prompt, "max_tokens": cfg.max_tokens},
                cfg.request_timeout_seconds, after_recovery=True,
            )
            if attempt.success and first_success_at is None:
                first_success_at = time.perf_counter() - restart_perf
            after.append(attempt)
        attempts.extend(after)

    result = _summarize(
        "backend_restart_recovery",
        "Backend process crashes, then is restarted: requests during the fault "
        "window should fail cleanly, and requests after restart should succeed "
        "again without manual intervention.",
        attempts,
    )
    result.recovery = RecoveryObservation(
        fault_window_requests=len(during),
        fault_window_failures=sum(1 for a in during if not a.success),
        post_recovery_requests=len(after),
        post_recovery_failures=sum(1 for a in after if not a.success),
        time_to_first_success_after_recovery_seconds=first_success_at,
    )
    return result


async def run_reliability_suite(cfg: ReliabilityConfig) -> ReliabilitySuiteReport:
    run_started_at = datetime.now(UTC).isoformat()

    baseline = await _run_baseline(cfg)
    scenarios = [
        baseline,
        await _run_backend_not_responding(cfg),
        await _run_request_timeout(cfg),
        await _run_worker_crash(cfg),
        await _run_excessive_concurrency(cfg, "reject"),
        await _run_excessive_concurrency(cfg, "queue"),
        await _run_invalid_input(cfg),
        await _run_context_limit_exceeded(cfg),
        await _run_partial_streaming(cfg),
        await _run_client_cancellation(cfg),
        await _run_memory_pressure(cfg),
        await _run_restart_recovery(cfg),
    ]

    all_attempts = [attempt for scenario in scenarios for attempt in scenario.attempts]
    overall_rejected = sum(
        1 for a in all_attempts if not a.success and a.error_type in _REJECTION_ERROR_TYPES
    )
    overall_error_types: dict[str, int] = {}
    for attempt in all_attempts:
        if attempt.success:
            continue
        key = attempt.error_type or "unknown"
        overall_error_types[key] = overall_error_types.get(key, 0) + 1

    return ReliabilitySuiteReport(
        run_started_at=run_started_at,
        scenarios=scenarios,
        overall_rejection_rate=(overall_rejected / len(all_attempts)) if all_attempts else 0.0,
        overall_error_types=overall_error_types,
        baseline_latency_ms=baseline.latency_ms,
    )
