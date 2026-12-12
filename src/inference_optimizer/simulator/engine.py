"""Day 15 top-level orchestration: builds one TrafficTrace from the config
(trace_builder.py), then replays it verbatim against every config in
`configs_to_compare` -- a fresh backend start per config, same trace every
time -- so the comparison is genuinely "under identical traffic traces"
(the requirement), not just similarly-distributed runs. Composes
runner.py's replay functions and builds the final SimulatorComparisonReport,
including the hard-rule synthetic-data caveats.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

import httpx

from inference_optimizer.backends import (
    BackendConfig,
    ModelConfig,
    create_backend,
    load_model_config,
)
from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.benchmark import HFTokenizerCounter, TokenCounter
from inference_optimizer.exceptions import InferenceOptimizerError
from inference_optimizer.logging import get_logger
from inference_optimizer.profiler import BackgroundProfiler
from inference_optimizer.simulator.config import SimulatorConfig
from inference_optimizer.simulator.models import (
    ComparisonConfigSpec,
    ComparisonRow,
    SimulatorComparisonReport,
    SimulatorRunResult,
    TrafficTrace,
)
from inference_optimizer.simulator.runner import (
    replay_closed_loop,
    replay_open_loop,
    summarize_steady,
)
from inference_optimizer.simulator.trace_builder import build_trace
from inference_optimizer.workload import load_dataset

logger = get_logger(__name__)

_SYNTHETIC_DATA_CAVEAT = (
    "This is a synthetic, locally-generated workload trace. It is not real "
    "user traffic and must never be labeled as such -- it was not captured "
    "from any authorized production system."
)

_REAL_VS_SYNTHETIC_CAVEAT = (
    "Known gaps vs. real production traffic: (1) category mixture and "
    "arrival-rate/burst parameters are hand-configured, not fit to any "
    "observed traffic distribution; (2) prompts are drawn from a fixed, "
    "small Day 5 dataset, so there is far less prompt diversity than real "
    "users produce; (3) there are no real users behind this traffic -- no "
    "abandonment, no client-side retries/backoff, no multi-turn "
    "conversation state, no varying client network conditions; (4) this "
    "machine's single backend process and llama.cpp's concurrency-safety "
    "lock (Day 10) are not necessarily representative of a production "
    "serving fleet's scaling behavior."
)


def _build_backend_config(spec: ComparisonConfigSpec) -> BackendConfig:
    return BackendConfig(
        backend_type=spec.backend_type,
        llama_cpp_batching=spec.llama_cpp_batching,
        llama_cpp_cache=spec.llama_cpp_cache,
    )


async def _run_one_config(
    spec: ComparisonConfigSpec,
    config: SimulatorConfig,
    trace: TrafficTrace,
    token_counter: TokenCounter | None,
    backend_factory: Callable[[str, ModelConfig, BackendConfig], InferenceBackend],
) -> SimulatorRunResult:
    from inference_optimizer.api.app import create_app
    from inference_optimizer.api.config import ApiSettings

    model_config = load_model_config(spec.model_config_path)
    backend_config = _build_backend_config(spec)
    backend = backend_factory(spec.backend_type, model_config, backend_config)
    resolved_token_counter = token_counter or HFTokenizerCounter(
        config.tokenizer_repo or model_config.tokenizer
    )

    try:
        await backend.start()
        health = await backend.health_check()
        if not health.healthy:
            raise InferenceOptimizerError(f"Backend reported unhealthy: {health.detail}")
    except InferenceOptimizerError as exc:
        logger.warning("simulator_backend_unavailable", label=spec.label, error=str(exc))
        return SimulatorRunResult(
            label=spec.label, status="unavailable", unavailable_reason=str(exc)
        )

    profiler = BackgroundProfiler(
        run_id=spec.label, interval_seconds=config.profiling_interval_seconds
    )
    profiler.start()
    try:
        concurrency_hint = trace.concurrency or 32
        api_settings = ApiSettings(
            backend_type=backend.backend_config.backend_type,
            concurrency_limit=concurrency_hint + 16,
        )
        app = create_app(settings=api_settings, backend=backend)

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://simulator"
            ) as client:
                if trace.mode == "open_loop":
                    outcomes = await replay_open_loop(
                        client,
                        trace,
                        config.request_timeout_seconds,
                        resolved_token_counter,
                        max_inflight=config.max_inflight,
                    )
                else:
                    outcomes = await replay_closed_loop(
                        client, trace, config.request_timeout_seconds, resolved_token_counter
                    )
        await backend.stop()
    finally:
        profiler_report = profiler.stop()

    summary = summarize_steady(outcomes, trace.steady_seconds)
    offered_rps = (
        summary.measured_requests / trace.steady_seconds if trace.steady_seconds > 0 else 0.0
    )

    return SimulatorRunResult(
        label=spec.label,
        status="completed",
        outcomes=outcomes,
        summary=summary,
        offered_requests_per_second=offered_rps,
        peak_process_rss_mb=profiler_report.peak_process_rss_mb,
        peak_gpu_memory_used_mb=profiler_report.peak_gpu_memory_used_mb,
    )


def _comparison_row(result: SimulatorRunResult) -> ComparisonRow:
    summary = result.summary
    return ComparisonRow(
        label=result.label,
        status=result.status,
        offered_requests_per_second=result.offered_requests_per_second,
        successful_requests_per_second=(
            summary.achieved_throughput_requests_per_second if summary else None
        ),
        ttft_ms_p50=summary.ttft_ms.p50 if summary else None,
        latency_ms_p95=summary.latency_ms.p95 if summary else None,
        latency_ms_p99=summary.latency_ms.p99 if summary else None,
        throughput_tokens_per_second_p50=(
            summary.throughput_tokens_per_second.p50 if summary else None
        ),
        failure_rate=summary.failure_rate if summary else None,
        empty_output_responses=summary.empty_output_responses if summary else None,
        peak_process_rss_mb=result.peak_process_rss_mb,
        peak_gpu_memory_used_mb=result.peak_gpu_memory_used_mb,
    )


async def run_simulator(
    config: SimulatorConfig,
    token_counter: TokenCounter | None = None,
    backend_factory: Callable[[str, ModelConfig, BackendConfig], InferenceBackend] | None = None,
) -> SimulatorComparisonReport:
    run_started_at = datetime.now(UTC).isoformat()
    records = load_dataset(config.workload_path)
    trace = build_trace(config, records)
    resolved_backend_factory = backend_factory or create_backend

    results: list[SimulatorRunResult] = []
    for spec in config.configs_to_compare:
        logger.info("simulator_config_starting", label=spec.label, mode=trace.mode)
        results.append(
            await _run_one_config(spec, config, trace, token_counter, resolved_backend_factory)
        )

    return SimulatorComparisonReport(
        run_started_at=run_started_at,
        trace_seed=trace.seed,
        trace_mode=trace.mode,
        trace_request_count=len(trace.scheduled_requests),
        duration_mode=config.duration_mode,
        results=results,
        comparison_rows=[_comparison_row(result) for result in results],
        synthetic_data_caveat=_SYNTHETIC_DATA_CAVEAT,
        real_vs_synthetic_caveat=_REAL_VS_SYNTHETIC_CAVEAT,
    )
