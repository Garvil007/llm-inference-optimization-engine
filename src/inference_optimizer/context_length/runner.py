"""Day 12 context-length matrix runner.

For each ContextLengthExperimentSpec this starts ONE backend instance (with
the spec's llama_cpp_cache config, if any, baked into its launch command)
and, while it is up:

1. Checks input_length_target + output_target_tokens + safety_margin against
   the model's real context_limit *before* building anything -- a target that
   does not fit is recorded "unavailable" with the real reason, never
   silently clamped (contrast with workload/generator.py's Day 5 tiers, which
   intentionally clamp; this day's brief asks to report the limit, not hide
   it).
2. Builds prompt(s) for the spec's prompt_mode (prompts.py).
3. Samples memory before/after (baseline.resources.sample_memory) and runs a
   BackgroundProfiler for the whole experiment (Day 8), for peak process RSS
   and device-wide GPU memory.
4. Measures sequential (concurrency = 1) TTFT/TPOT/latency by driving
   backend.generate_stream() directly via baseline.runner's
   run_one_against_backend -- kept at per-request granularity
   (SequentialRequestRecord), not just aggregated, so a cache's effect across
   repeats is visible.
5. Measures throughput/failure-rate at one fixed concurrency level via a real
   HTTP sweep (Day 10's loadtest.run_closed_loop) against an in-process ASGI
   copy of the Day 4 API -- same pattern, and same known SSE-timing caveat on
   that phase's own TTFT/latency, as Day 11's batching module (see
   docs/context_length.md and docs/batching.md).

A backend that fails to start is recorded "unavailable"; a backend that
completes the sequential phase but fails the throughput phase keeps the
sequential result (same non-discarding convention as batching/runner.py).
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
from inference_optimizer.baseline.resources import sample_memory
from inference_optimizer.baseline.runner import run_one_against_backend
from inference_optimizer.benchmark import HFTokenizerCounter, TokenCounter, summarize
from inference_optimizer.context_length.comparison import build_comparison_rows
from inference_optimizer.context_length.config import ContextLengthMatrixConfig
from inference_optimizer.context_length.findings import build_cache_effect_findings
from inference_optimizer.context_length.models import (
    ContextLengthExperimentResult,
    ContextLengthExperimentSpec,
    ContextLengthMatrixReport,
    PromptLengthDetail,
    ResourceProfileArtifacts,
    SequentialRequestRecord,
)
from inference_optimizer.context_length.prompts import (
    build_length_targeted_prompt,
    build_shared_prefix_prompts,
)
from inference_optimizer.exceptions import InferenceOptimizerError
from inference_optimizer.loadtest.closed_loop import run_closed_loop
from inference_optimizer.loadtest.models import ClosedLoopRunResult
from inference_optimizer.logging import get_logger
from inference_optimizer.profiler import (
    BackgroundProfiler,
    ProfilerReport,
    write_csv,
    write_parquet,
)

logger = get_logger(__name__)


def _build_backend_config(spec: ContextLengthExperimentSpec) -> BackendConfig:
    return BackendConfig(backend_type=spec.backend_type, llama_cpp_cache=spec.llama_cpp_cache)


def _fits_context(
    spec: ContextLengthExperimentSpec, context_limit: int, safety_margin: int
) -> str | None:
    """Returns None if the target fits, else a human-readable reason it does not."""
    required = spec.input_length_target + spec.output_target_tokens + safety_margin
    if required > context_limit:
        return (
            f"input_length_target ({spec.input_length_target}) + output_target_tokens "
            f"({spec.output_target_tokens}) + safety_margin ({safety_margin}) = {required} "
            f"exceeds model context_limit ({context_limit}) for {spec.model_config_path}."
        )
    return None


def _build_prompts(
    spec: ContextLengthExperimentSpec, tokenizer: TokenCounter, repeats: int
) -> tuple[list[str], PromptLengthDetail]:
    if spec.prompt_mode == "unique_per_request":
        prompts = []
        measured = 0
        for index in range(repeats):
            text, measured = build_length_targeted_prompt(
                tokenizer, spec.input_length_target, question_subject=f"unique fact #{index}"
            )
            prompts.append(text)
        detail = PromptLengthDetail(
            target_tokens=spec.input_length_target, measured_tokens=measured
        )
        return prompts, detail

    if spec.prompt_mode == "repeated_identical":
        text, measured = build_length_targeted_prompt(tokenizer, spec.input_length_target)
        detail = PromptLengthDetail(
            target_tokens=spec.input_length_target, measured_tokens=measured
        )
        return [text] * repeats, detail

    # shared_prefix_unique_suffix
    prompts, _prefix_text, prefix_measured, first_measured = build_shared_prefix_prompts(
        tokenizer, spec.input_length_target, count=repeats
    )
    detail = PromptLengthDetail(
        target_tokens=spec.input_length_target,
        measured_tokens=first_measured,
        shared_prefix_tokens=prefix_measured,
    )
    return prompts, detail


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
        logger.info("context_length_resource_plot_skipped_plotly_not_installed")

    return ResourceProfileArtifacts(
        csv_path=str(csv_path),
        parquet_path=str(parquet_path) if parquet_path else None,
        plot_path=str(plot_path) if plot_path else None,
        overhead=profiler_report.overhead,
    )


async def _measure_sequential(
    backend: InferenceBackend,
    token_counter: TokenCounter,
    prompts: list[str],
    output_target_tokens: int,
    warmup_count: int,
):
    params: dict[str, object] = {"max_tokens": output_target_tokens}

    for warmup_index in range(min(warmup_count, len(prompts))):
        await run_one_against_backend(
            backend, token_counter, warmup_index, True, prompts[warmup_index], **params
        )

    observations = []
    for request_index, prompt in enumerate(prompts):
        observations.append(
            await run_one_against_backend(
                backend, token_counter, request_index, False, prompt, **params
            )
        )

    records = [
        SequentialRequestRecord(
            request_index=obs.request_index,
            is_warmup=obs.is_warmup,
            success=obs.success,
            ttft_ms=obs.ttft_ms,
            tpot_ms=obs.tpot_ms,
            latency_ms=obs.latency_ms,
            output_token_count=obs.output_token_count,
        )
        for obs in observations
    ]
    return summarize(observations), records


async def _measure_throughput(
    backend: InferenceBackend,
    token_counter: TokenCounter,
    prompt: str,
    output_target_tokens: int,
    config: ContextLengthMatrixConfig,
) -> ClosedLoopRunResult:
    """Same ASGI-in-process pattern as batching/runner.py's
    _measure_saturation -- see that module's docstring and
    docs/batching.md's SSE-timing caveat, which applies identically here."""
    from inference_optimizer.api.app import create_app
    from inference_optimizer.api.config import ApiSettings

    api_settings = ApiSettings(
        backend_type=backend.backend_config.backend_type,
        concurrency_limit=config.concurrency_level + 16,
    )
    app = create_app(settings=api_settings, backend=backend)
    params: dict[str, object] = {"max_tokens": output_target_tokens}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://context-length-test"
        ) as client:
            return await run_closed_loop(
                client=client,
                concurrency=config.concurrency_level,
                prompt=prompt,
                generate_params=params,
                warmup_seconds=config.saturation_warmup_seconds,
                steady_seconds=config.saturation_steady_seconds,
                cooldown_seconds=config.saturation_cooldown_seconds,
                request_timeout_seconds=config.request_timeout_seconds,
                token_counter=token_counter,
            )


async def _run_one_experiment(
    spec: ContextLengthExperimentSpec,
    config: ContextLengthMatrixConfig,
    token_counter: TokenCounter | None,
    backend_factory: Callable[[str, ModelConfig, BackendConfig], InferenceBackend],
) -> ContextLengthExperimentResult:
    model_config = load_model_config(spec.model_config_path)

    fit_reason = _fits_context(spec, model_config.context_limit, config.safety_margin)
    if fit_reason is not None:
        logger.warning(
            "context_length_target_unavailable", experiment_id=spec.id, reason=fit_reason
        )
        return ContextLengthExperimentResult(
            spec=spec, status="unavailable", unavailable_reason=fit_reason
        )

    backend_config = _build_backend_config(spec)
    backend = backend_factory(spec.backend_type, model_config, backend_config)
    resolved_token_counter = token_counter or HFTokenizerCounter(
        config.tokenizer_repo or model_config.tokenizer
    )

    profiler = BackgroundProfiler(
        run_id=spec.id, interval_seconds=config.profiling_interval_seconds
    )
    profiler.start()
    memory_before = sample_memory("before")

    try:
        try:
            await backend.start()
            health = await backend.health_check()
            if not health.healthy:
                raise InferenceOptimizerError(f"Backend reported unhealthy: {health.detail}")
        except InferenceOptimizerError as exc:
            logger.warning(
                "context_length_backend_unavailable", experiment_id=spec.id, error=str(exc)
            )
            return ContextLengthExperimentResult(
                spec=spec, status="unavailable", unavailable_reason=str(exc)
            )

        repeat_count = max(config.repeats, 1)
        prompts, prompt_detail = _build_prompts(spec, resolved_token_counter, repeat_count)

        sequential_summary, sequential_records = await _measure_sequential(
            backend, resolved_token_counter, prompts, spec.output_target_tokens, config.warmup_count
        )

        throughput_result: ClosedLoopRunResult | None = None
        throughput_unavailable_reason: str | None = None
        try:
            throughput_result = await _measure_throughput(
                backend, resolved_token_counter, prompts[0], spec.output_target_tokens, config
            )
        except InferenceOptimizerError as exc:
            logger.warning(
                "context_length_throughput_unavailable", experiment_id=spec.id, error=str(exc)
            )
            throughput_unavailable_reason = str(exc)

        memory_after = sample_memory("after")
        await backend.stop()
    finally:
        profiler_report = profiler.stop()

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    resource_profile = _persist_resource_profile(profiler_report, output_dir, spec.id)

    return ContextLengthExperimentResult(
        spec=spec,
        status="completed",
        prompt_detail=prompt_detail,
        sequential_summary=sequential_summary,
        sequential_requests=sequential_records,
        throughput_result=throughput_result,
        throughput_unavailable_reason=throughput_unavailable_reason,
        memory_before=memory_before,
        memory_after=memory_after,
        peak_process_rss_mb=profiler_report.peak_process_rss_mb,
        peak_gpu_memory_used_mb=profiler_report.peak_gpu_memory_used_mb,
        resource_profile=resource_profile,
    )


def _unsupported_note(result: ContextLengthExperimentResult) -> str | None:
    if result.status == "unavailable":
        return f"{result.spec.id}: {result.unavailable_reason}"
    if result.throughput_unavailable_reason is not None:
        return f"{result.spec.id} throughput phase: {result.throughput_unavailable_reason}"
    return None


async def run_context_length_matrix(
    config: ContextLengthMatrixConfig,
    token_counter: TokenCounter | None = None,
    backend_factory: Callable[[str, ModelConfig, BackendConfig], InferenceBackend] | None = None,
) -> ContextLengthMatrixReport:
    """`token_counter`/`backend_factory` default to the real HF tokenizer and
    the real backend registry; tests inject fakes, same convention as
    baseline/runner.py and batching/runner.py."""
    run_started_at = datetime.now(UTC).isoformat()
    resolved_backend_factory = backend_factory or create_backend

    results: list[ContextLengthExperimentResult] = []
    for spec in config.experiments:
        logger.info(
            "context_length_experiment_starting",
            experiment_id=spec.id,
            input_length_target=spec.input_length_target,
        )
        results.append(
            await _run_one_experiment(spec, config, token_counter, resolved_backend_factory)
        )

    comparison_rows = build_comparison_rows(results, config.concurrency_level)
    cache_effect_findings = build_cache_effect_findings(results)
    unsupported_notes = [
        note for result in results if (note := _unsupported_note(result)) is not None
    ]

    return ContextLengthMatrixReport(
        run_started_at=run_started_at,
        results=results,
        comparison_rows=comparison_rows,
        cache_effect_findings=cache_effect_findings,
        unsupported_notes=unsupported_notes,
    )
