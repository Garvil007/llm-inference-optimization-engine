"""Day 11 batching matrix runner.

For each BatchingExperimentSpec this starts ONE backend instance (with the
spec's batching config baked into its launch command) and, while it's up,
measures two genuinely different things against it, per the brief's
requirement 4 ("separate measurement of low-concurrency latency and
saturated throughput"):

1. Low-concurrency latency: backend.generate_stream() driven directly,
   sequentially, over a fixed sampled workload -- reuses
   baseline.runner.run_one_against_backend so this is the exact same
   per-request measurement Day 6/9 already validated, not a new one.
2. Saturated throughput: a real HTTP concurrency sweep against the same
   running server, reusing Day 10's loadtest.run_closed_loop unmodified --
   this is what actually exercises request concurrency, queueing, and
   (for llama.cpp) the Day 10 correctness lock.

A backend that fails to start (missing model file, OOM, unsupported
hardware) never reaches either phase -- the experiment is recorded
"unavailable" with the real exception message, same convention as
baseline/runner.py and quantization/runner.py. A backend that starts and
completes the low-concurrency phase but fails during the saturation sweep
(e.g. OOM only under concurrent load) keeps the low-concurrency result and
records saturation_unavailable_reason separately, rather than discarding
everything already measured.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx

from inference_optimizer.backends import (
    BackendConfig,
    ModelConfig,
    create_backend,
    load_model_config,
)
from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.baseline.runner import run_one_against_backend
from inference_optimizer.batching.comparison import build_comparison_rows
from inference_optimizer.batching.config import BatchingMatrixConfig
from inference_optimizer.batching.findings import select_best_config
from inference_optimizer.batching.models import (
    BatchingExperimentResult,
    BatchingExperimentSpec,
    BatchingMatrixReport,
    ResourceProfileArtifacts,
)
from inference_optimizer.batching.validation import (
    validate_llama_cpp_batching,
    validate_vllm_batching,
)
from inference_optimizer.benchmark import HFTokenizerCounter, TokenCounter, summarize
from inference_optimizer.exceptions import InferenceOptimizerError
from inference_optimizer.hardware import detect_hardware
from inference_optimizer.loadtest.closed_loop import run_closed_loop
from inference_optimizer.loadtest.hardware_limits import clamp_concurrency_levels
from inference_optimizer.loadtest.models import ClosedLoopRunResult
from inference_optimizer.logging import get_logger
from inference_optimizer.profiler import (
    BackgroundProfiler,
    ProfilerReport,
    write_csv,
    write_parquet,
)
from inference_optimizer.workload import load_dataset, sample_records

logger = get_logger(__name__)


def _build_backend_config(spec: BatchingExperimentSpec) -> BackendConfig:
    return BackendConfig(
        backend_type=spec.backend_type,
        llama_cpp_batching=spec.llama_cpp_batching,
        vllm_batching=spec.vllm_batching,
    )


def _persist_resource_profile(
    profiler_report: ProfilerReport, output_dir: Path, experiment_id: str
) -> ResourceProfileArtifacts:
    csv_path = write_csv(profiler_report, output_dir / f"{experiment_id}_resource_samples.csv")
    parquet_path = write_parquet(
        profiler_report, output_dir / f"{experiment_id}_resource_samples.parquet"
    )

    plot_path: Path | None = None
    try:
        from inference_optimizer.profiler.plot import build_resource_plot

        plot_path = build_resource_plot(
            profiler_report, output_dir / f"{experiment_id}_resource_profile.html"
        )
    except ImportError:
        logger.info("batching_resource_plot_skipped_plotly_not_installed")

    return ResourceProfileArtifacts(
        csv_path=str(csv_path),
        parquet_path=str(parquet_path) if parquet_path else None,
        plot_path=str(plot_path) if plot_path else None,
        overhead=profiler_report.overhead,
    )


async def _measure_low_concurrency(
    backend: InferenceBackend, token_counter: TokenCounter, config: BatchingMatrixConfig
):
    records = load_dataset(config.workload_path)
    sampled = sample_records(
        records,
        count=config.low_concurrency_sample_count,
        seed=config.sample_seed,
        categories=config.categories,
        input_length_targets=config.input_length_targets,
    )
    prompts = [record.prompt for record in sampled]
    params: dict[str, object] = (
        {"max_tokens": config.max_tokens_override} if config.max_tokens_override else {}
    )

    for warmup_index in range(config.low_concurrency_warmup_count):
        if not prompts:
            break
        await run_one_against_backend(
            backend,
            token_counter,
            warmup_index,
            True,
            prompts[warmup_index % len(prompts)],
            **params,
        )

    observations = []
    for _repeat_index in range(config.low_concurrency_repeats):
        for request_index, prompt in enumerate(prompts):
            observations.append(
                await run_one_against_backend(
                    backend, token_counter, request_index, False, prompt, **params
                )
            )
    return summarize(observations)


async def _measure_saturation(
    backend: InferenceBackend,
    token_counter: TokenCounter,
    config: BatchingMatrixConfig,
    concurrency_levels: list[int],
) -> list[ClosedLoopRunResult]:
    """Drives the real Day 4 API layer (`/generate/stream`), not the raw
    llama.cpp/vLLM server (which has no such route) -- an ASGI-in-process
    FastAPI app wrapping the already-started `backend`, same pattern
    tests/unit/test_api.py uses. concurrency_limit is raised above every
    swept level so the API's own admission control (unrelated to batching)
    never masks the backend's own scheduling/queueing behavior."""
    from inference_optimizer.api.app import create_app
    from inference_optimizer.api.config import ApiSettings

    api_settings = ApiSettings(
        backend_type=backend.backend_config.backend_type,
        concurrency_limit=max([*concurrency_levels, 1]) + 16,
    )
    app = create_app(settings=api_settings, backend=backend)
    params: dict[str, object] = (
        {"max_tokens": config.max_tokens_override} if config.max_tokens_override else {}
    )

    results: list[ClosedLoopRunResult] = []
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://batching-test"
        ) as client:
            for concurrency in concurrency_levels:
                results.append(
                    await run_closed_loop(
                        client=client,
                        concurrency=concurrency,
                        prompt=config.saturation_prompt,
                        generate_params=params,
                        warmup_seconds=config.saturation_warmup_seconds,
                        steady_seconds=config.saturation_steady_seconds,
                        cooldown_seconds=config.saturation_cooldown_seconds,
                        request_timeout_seconds=config.request_timeout_seconds,
                        token_counter=token_counter,
                    )
                )
    return results


async def _run_one_experiment(
    spec: BatchingExperimentSpec,
    config: BatchingMatrixConfig,
    allowed_concurrency_levels: list[int],
    token_counter: TokenCounter | None,
    backend_factory: Callable[[str, ModelConfig, BackendConfig], InferenceBackend],
) -> BatchingExperimentResult:
    model_config = load_model_config(spec.model_config_path)
    backend_config = _build_backend_config(spec)
    backend = backend_factory(spec.backend_type, model_config, backend_config)
    resolved_token_counter = token_counter or HFTokenizerCounter(
        config.tokenizer_repo or model_config.tokenizer
    )

    profiler = BackgroundProfiler(
        run_id=spec.id, interval_seconds=config.profiling_interval_seconds
    )
    profiler.start()

    try:
        try:
            await backend.start()
            health = await backend.health_check()
            if not health.healthy:
                raise InferenceOptimizerError(f"Backend reported unhealthy: {health.detail}")
        except InferenceOptimizerError as exc:
            logger.warning("batching_backend_unavailable", experiment_id=spec.id, error=str(exc))
            return BatchingExperimentResult(
                spec=spec, status="unavailable", unavailable_reason=str(exc)
            )

        validation = (
            validate_llama_cpp_batching(backend, spec.llama_cpp_batching)
            if spec.backend_type == "llama-cpp"
            else validate_vllm_batching(spec.vllm_batching)
        )

        low_concurrency_summary = await _measure_low_concurrency(
            backend, resolved_token_counter, config
        )

        saturation_results: list[ClosedLoopRunResult] = []
        saturation_unavailable_reason: str | None = None
        try:
            saturation_results = await _measure_saturation(
                backend, resolved_token_counter, config, allowed_concurrency_levels
            )
        except InferenceOptimizerError as exc:
            logger.warning(
                "batching_saturation_unavailable", experiment_id=spec.id, error=str(exc)
            )
            saturation_unavailable_reason = str(exc)

        await backend.stop()
    finally:
        profiler_report = profiler.stop()

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    resource_profile = _persist_resource_profile(profiler_report, output_dir, spec.id)

    return BatchingExperimentResult(
        spec=spec,
        status="completed",
        validation=validation,
        low_concurrency_summary=low_concurrency_summary,
        saturation_results=saturation_results,
        saturation_unavailable_reason=saturation_unavailable_reason,
        peak_process_rss_mb=profiler_report.peak_process_rss_mb,
        peak_gpu_memory_used_mb=profiler_report.peak_gpu_memory_used_mb,
        resource_profile=resource_profile,
    )


def _unsupported_note(result: BatchingExperimentResult) -> str | None:
    if result.status == "unavailable":
        return f"{result.spec.id} ({result.spec.backend_type}): {result.unavailable_reason}"
    if result.saturation_unavailable_reason is not None:
        return f"{result.spec.id} saturation phase: {result.saturation_unavailable_reason}"
    return None


async def run_batching_matrix(
    config: BatchingMatrixConfig,
    token_counter: TokenCounter | None = None,
    backend_factory: Callable[[str, ModelConfig, BackendConfig], InferenceBackend] | None = None,
) -> BatchingMatrixReport:
    """`token_counter`/`backend_factory` default to the real HF tokenizer and
    the real backend registry; tests inject fakes for both, same convention
    as baseline/runner.py::run_baseline."""
    run_started_at = datetime.now(UTC).isoformat()
    hardware = detect_hardware()
    allowed_levels, _skipped = clamp_concurrency_levels(config.concurrency_levels, hardware)
    resolved_backend_factory = backend_factory or create_backend

    results: list[BatchingExperimentResult] = []
    for spec in config.experiments:
        logger.info(
            "batching_experiment_starting", experiment_id=spec.id, backend_type=spec.backend_type
        )
        results.append(
            await _run_one_experiment(
                spec, config, allowed_levels, token_counter, resolved_backend_factory
            )
        )

    comparison_rows = build_comparison_rows(results, config.p95_latency_constraint_ms)
    best_config = select_best_config(comparison_rows, config.p95_latency_constraint_ms)
    unsupported_notes = [
        note for result in results if (note := _unsupported_note(result)) is not None
    ]

    return BatchingMatrixReport(
        run_started_at=run_started_at,
        p95_latency_constraint_ms=config.p95_latency_constraint_ms,
        results=results,
        comparison_rows=comparison_rows,
        best_config=best_config,
        unsupported_notes=unsupported_notes,
    )
