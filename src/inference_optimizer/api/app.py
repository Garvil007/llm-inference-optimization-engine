"""FastAPI service: a thin HTTP layer over InferenceBackend. This module has zero
knowledge of llama.cpp/vLLM internals -- only the InferenceBackend interface -- so the
backend stays testable and usable outside of FastAPI (e.g. from the CLI, as it already
is).
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from inference_optimizer.api.concurrency import AdmissionRejected, ConcurrencyLimiter
from inference_optimizer.api.config import ApiSettings, get_api_settings
from inference_optimizer.api.memory_guard import MemoryGuard, MemoryPressureRejected
from inference_optimizer.api.metrics import METRICS_CONTENT_TYPE, Metrics
from inference_optimizer.api.schemas import (
    ErrorResponse,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    ModelInfo,
)
from inference_optimizer.backends import InferenceBackend, create_backend, load_model_config
from inference_optimizer.backends.models import ModelConfig
from inference_optimizer.exceptions import (
    BackendConnectionError,
    BackendStartupError,
    InferenceOptimizerError,
    ModelLoadError,
    ResourceExhaustedError,
    UnsupportedHardwareError,
)
from inference_optimizer.logging import configure_logging, get_logger

_CHARS_PER_TOKEN_ESTIMATE = 4
"""Rough English heuristic (~4 chars/token) used only for the pre-admission
context-limit guard below. Deliberately not a real tokenizer count: the
guard's job is to reject obviously-oversized requests cheaply, before paying
for admission/generation, not to replace the backend's own exact accounting.
Always labeled "estimated" in the rejection detail -- never presented as exact.
"""


def _context_limit_violation(body: GenerateRequest, model_config: ModelConfig) -> str | None:
    requested_max_tokens = (
        body.max_tokens if body.max_tokens is not None else model_config.default_params.max_tokens
    )
    estimated_prompt_tokens = max(1, len(body.prompt) // _CHARS_PER_TOKEN_ESTIMATE)
    total_estimated = estimated_prompt_tokens + requested_max_tokens
    if total_estimated > model_config.context_limit:
        return (
            f"Estimated prompt+max_tokens tokens ({estimated_prompt_tokens}+"
            f"{requested_max_tokens}={total_estimated}) exceeds model context_limit "
            f"({model_config.context_limit}). Prompt token count is an approximate "
            f"heuristic (~{_CHARS_PER_TOKEN_ESTIMATE} chars/token), not an exact "
            f"tokenizer count."
        )
    return None

logger = get_logger(__name__)

_SERVICE_UNAVAILABLE_ERRORS = (
    BackendConnectionError,
    BackendStartupError,
    ModelLoadError,
    UnsupportedHardwareError,
    ResourceExhaustedError,
)


def create_app(
    settings: ApiSettings | None = None,
    backend: InferenceBackend | None = None,
    memory_guard: MemoryGuard | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    `backend` lets tests inject a fake InferenceBackend directly, so the test suite
    never spawns a real llama.cpp/vLLM subprocess. Production code (the `serve` CLI
    command) leaves it None and the lifespan constructs a real one from `settings`.

    `memory_guard` lets tests inject a deterministic fake available-memory reading
    (see api/memory_guard.py) instead of the real psutil-backed one, so the
    memory-pressure fault scenario never has to actually exhaust host RAM.
    """
    resolved_settings = settings or get_api_settings()
    configure_logging()

    state: dict[str, object] = {
        "metrics": Metrics(),
        "limiter": ConcurrencyLimiter(
            resolved_settings.concurrency_limit,
            mode=resolved_settings.admission_mode,
            max_queue_size=resolved_settings.max_queue_size,
            max_queue_wait_seconds=resolved_settings.max_queue_wait_seconds,
        ),
        "memory_guard": memory_guard or MemoryGuard(resolved_settings.min_available_memory_mb),
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        app_backend = backend
        if app_backend is None:
            model_config = load_model_config(resolved_settings.model_config_path)
            app_backend = create_backend(resolved_settings.backend_type, model_config)
        await app_backend.start()
        state["backend"] = app_backend
        logger.info("api_backend_ready", backend=resolved_settings.backend_type)
        try:
            yield
        finally:
            await app_backend.stop()

    app = FastAPI(
        title="Inference Optimizer API",
        description=(
            "Local inference serving API. No authentication: intended for local/dev "
            "use behind a trusted network boundary. See README for deployment "
            "security assumptions before exposing this beyond localhost."
        ),
        lifespan=lifespan,
    )

    def _backend() -> InferenceBackend:
        return state["backend"]  # type: ignore[return-value]

    def _limiter() -> ConcurrencyLimiter:
        return state["limiter"]  # type: ignore[return-value]

    def _metrics() -> Metrics:
        return state["metrics"]  # type: ignore[return-value]

    def _memory_guard() -> MemoryGuard:
        return state["memory_guard"]  # type: ignore[return-value]

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next: Callable) -> Response:
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        start = time.monotonic()
        metrics = _metrics()
        metrics.inc_in_flight()
        metrics.set_queue_depth(_limiter().queued)
        with structlog.contextvars.bound_contextvars(request_id=request_id):
            logger.info("request_started", method=request.method, path=request.url.path)
            try:
                response = await call_next(request)
            except Exception:
                duration = time.monotonic() - start
                metrics.observe_request(request.method, request.url.path, 500, duration)
                metrics.dec_in_flight()
                metrics.set_queue_depth(_limiter().queued)
                logger.exception(
                    "request_failed", method=request.method, path=request.url.path
                )
                raise
            duration = time.monotonic() - start
            metrics.observe_request(
                request.method, request.url.path, response.status_code, duration
            )
            metrics.dec_in_flight()
            metrics.set_queue_depth(_limiter().queued)
            response.headers["X-Request-ID"] = request_id
            logger.info(
                "request_finished",
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                duration_seconds=round(duration, 4),
            )
            return response

    _INFERENCE_ENDPOINTS = {"/generate": "generate", "/generate/stream": "generate_stream"}

    def _error_response(
        status_code: int, error: str, detail: str, request_id: str
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status_code,
            content=ErrorResponse(error=error, detail=detail, request_id=request_id).model_dump(),
        )

    def _record_inference_failure_if_applicable(request: Request, error_type: str) -> None:
        endpoint = _INFERENCE_ENDPOINTS.get(request.url.path)
        if endpoint is not None:
            _metrics().record_inference_failure(endpoint, error_type)

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> Response:
        _record_inference_failure_if_applicable(request, "validation_error")
        return await request_validation_exception_handler(request, exc)

    @app.exception_handler(AdmissionRejected)
    async def _handle_admission_rejected(
        request: Request, exc: AdmissionRejected
    ) -> JSONResponse:
        request_id = request.headers.get("X-Request-ID", "unknown")
        _record_inference_failure_if_applicable(request, "too_many_requests")
        return _error_response(429, "too_many_requests", str(exc), request_id)

    @app.exception_handler(MemoryPressureRejected)
    async def _handle_memory_pressure(
        request: Request, exc: MemoryPressureRejected
    ) -> JSONResponse:
        request_id = request.headers.get("X-Request-ID", "unknown")
        _record_inference_failure_if_applicable(request, "insufficient_memory")
        return _error_response(503, "insufficient_memory", str(exc), request_id)

    @app.exception_handler(TimeoutError)
    async def _handle_timeout(request: Request, exc: TimeoutError) -> JSONResponse:
        request_id = request.headers.get("X-Request-ID", "unknown")
        _record_inference_failure_if_applicable(request, "generation_timeout")
        return _error_response(
            504, "generation_timeout", "The backend did not respond in time.", request_id
        )

    @app.exception_handler(InferenceOptimizerError)
    async def _handle_backend_error(
        request: Request, exc: InferenceOptimizerError
    ) -> JSONResponse:
        request_id = request.headers.get("X-Request-ID", "unknown")
        status_code = 503 if isinstance(exc, _SERVICE_UNAVAILABLE_ERRORS) else 500
        _record_inference_failure_if_applicable(request, type(exc).__name__)
        return _error_response(status_code, type(exc).__name__, str(exc), request_id)

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        status = await _backend().health_check()
        _metrics().set_backend_health(status.backend_type, status.healthy)
        return HealthResponse(**status.model_dump())

    @app.get("/models", response_model=list[ModelInfo])
    async def models() -> list[ModelInfo]:
        model_config = _backend().model_info
        return [
            ModelInfo(
                name=model_config.name,
                backend=resolved_settings.backend_type,
                context_limit=model_config.context_limit,
                quantization=model_config.quantization,
                license=model_config.license,
            )
        ]

    def _build_params(body: GenerateRequest) -> dict[str, object]:
        params: dict[str, object] = {}
        if body.max_tokens is not None:
            params["max_tokens"] = body.max_tokens
        if body.temperature is not None:
            params["temperature"] = body.temperature
        if body.top_p is not None:
            params["top_p"] = body.top_p
        if body.seed is not None:
            params["seed"] = body.seed
        return params

    @app.post("/generate", response_model=GenerateResponse)
    async def generate(body: GenerateRequest, request: Request) -> GenerateResponse | Response:
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        violation = _context_limit_violation(body, _backend().model_info)
        if violation is not None:
            _metrics().record_inference_failure("generate", "context_limit_exceeded")
            return _error_response(422, "context_limit_exceeded", violation, request_id)
        _memory_guard().check()
        timeout = body.timeout_seconds or resolved_settings.default_request_timeout_seconds
        start = time.monotonic()
        async with _limiter().admit():
            result = await asyncio.wait_for(
                _backend().generate(body.prompt, **_build_params(body)), timeout=timeout
            )
        _metrics().record_inference_success("generate", result.text)
        return GenerateResponse(
            text=result.text,
            finish_reason=result.finish_reason,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            model=_backend().model_info.name,
            backend=resolved_settings.backend_type,
            request_id=request_id,
            latency_seconds=round(time.monotonic() - start, 4),
        )

    @app.post("/generate/stream")
    async def generate_stream(body: GenerateRequest, request: Request) -> Response:
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        violation = _context_limit_violation(body, _backend().model_info)
        if violation is not None:
            _metrics().record_inference_failure("generate_stream", "context_limit_exceeded")
            return _error_response(422, "context_limit_exceeded", violation, request_id)
        _memory_guard().check()
        timeout = body.timeout_seconds or resolved_settings.default_request_timeout_seconds

        # Admission must be checked *before* StreamingResponse is constructed: once the
        # ASGI response starts streaming, headers (status 200) are already committed and
        # an exception raised inside the generator can no longer become a 429 response.
        admission = _limiter().admit()
        await admission.__aenter__()

        async def event_source() -> AsyncIterator[str]:
            start = time.monotonic()
            first_chunk_at: float | None = None
            output_chunks: list[str] = []
            try:
                deadline = time.monotonic() + timeout
                stream = _backend().generate_stream(body.prompt, **_build_params(body))
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("stream exceeded timeout_seconds")
                    try:
                        chunk = await asyncio.wait_for(
                            stream.__anext__(), timeout=remaining
                        )
                    except StopAsyncIteration:
                        break
                    if first_chunk_at is None:
                        first_chunk_at = time.monotonic()
                        _metrics().observe_ttft("generate_stream", first_chunk_at - start)
                    output_chunks.append(chunk)
                    yield f"data: {json.dumps({'text': chunk, 'request_id': request_id})}\n\n"
                yield "data: [DONE]\n\n"
                _metrics().record_inference_success("generate_stream", "".join(output_chunks))
            except (InferenceOptimizerError, TimeoutError) as exc:
                logger.error("stream_failed", request_id=request_id, error=str(exc))
                _metrics().record_inference_failure("generate_stream", type(exc).__name__)
                yield f"data: {json.dumps({'error': str(exc), 'request_id': request_id})}\n\n"
            finally:
                await admission.__aexit__(None, None, None)

        return StreamingResponse(event_source(), media_type="text/event-stream")

    @app.get("/metrics")
    async def metrics_endpoint() -> Response:
        return Response(content=_metrics().render(), media_type=METRICS_CONTENT_TYPE)

    return app
