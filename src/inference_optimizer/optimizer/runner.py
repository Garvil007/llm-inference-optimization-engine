"""Day 14 optimizer execution: measures every OptimizerCandidateSpec with a
real Day 10 closed-loop concurrency run against the real Day 4 API, repeated
`config.repeats` times (requirement 6).

Candidates are grouped by (quantization, batching, cache) -- the three
dimensions that require a backend restart to change -- so each distinct
backend configuration is started exactly once and reused across every
context/concurrency candidate that shares it, same cost-saving structure as
batching/runner.py's one-backend-per-experiment loop, just one level higher
(one backend per *group* of candidates here, not one per candidate).
search_space.py's itertools.product ordering (quantization outermost, then
batching, cache, context, concurrency) guarantees candidates sharing a group
key are already contiguous, so groupby below needs no re-sort.

A backend that fails to start marks every candidate in its group
"unavailable" with the real exception message -- never fabricated. A
workload sample that doesn't exist for a candidate's input_length_target
marks only that candidate "unavailable", without affecting its group-mates.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import groupby
from pathlib import Path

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
from inference_optimizer.loadtest.closed_loop import run_closed_loop
from inference_optimizer.logging import get_logger
from inference_optimizer.optimizer.config import OptimizerSearchConfig
from inference_optimizer.optimizer.models import (
    CandidateResult,
    OptimizerCandidateSpec,
    RepeatMeasurement,
)
from inference_optimizer.optimizer.objective import (
    aggregate_repeats,
    successful_output_tokens_per_second,
)
from inference_optimizer.profiler import BackgroundProfiler
from inference_optimizer.workload import load_dataset, sample_records
from inference_optimizer.workload.models import PromptRecord

logger = get_logger(__name__)


def _backend_group_key(spec: OptimizerCandidateSpec) -> tuple[str, str, str]:
    return (spec.quantization.id, spec.batching.id, spec.cache.id)


def _build_backend_config(spec: OptimizerCandidateSpec) -> BackendConfig:
    return BackendConfig(
        backend_type=spec.quantization.backend_type,
        llama_cpp_batching=spec.batching.llama_cpp_batching,
        vllm_batching=spec.batching.vllm_batching,
        llama_cpp_cache=spec.cache.llama_cpp_cache,
    )


def _sample_prompt(
    records: list[PromptRecord], spec: OptimizerCandidateSpec, seed: int
) -> str | None:
    targets = (
        [spec.context.input_length_target]
        if spec.context.input_length_target is not None
        else None
    )
    sampled = sample_records(records, count=1, seed=seed, input_length_targets=targets)
    return sampled[0].prompt if sampled else None


async def _measure_candidate(
    client: httpx.AsyncClient,
    spec: OptimizerCandidateSpec,
    config: OptimizerSearchConfig,
    prompt: str,
    token_counter: TokenCounter,
    profiler_factory: Callable[[], BackgroundProfiler],
) -> CandidateResult:
    params: dict[str, object] = {"max_tokens": spec.context.output_target_tokens}
    repeats: list[RepeatMeasurement] = []

    for repeat_index in range(config.repeats):
        profiler = profiler_factory()
        profiler.start()
        try:
            closed_loop = await run_closed_loop(
                client=client,
                concurrency=spec.concurrency,
                prompt=prompt,
                generate_params=params,
                warmup_seconds=config.saturation_warmup_seconds,
                steady_seconds=config.saturation_steady_seconds,
                cooldown_seconds=config.saturation_cooldown_seconds,
                request_timeout_seconds=config.request_timeout_seconds,
                token_counter=token_counter,
            )
        finally:
            profiler_report = profiler.stop()

        repeats.append(
            RepeatMeasurement(
                repeat_index=repeat_index,
                run_id=f"{spec.id}__rep{repeat_index}",
                closed_loop=closed_loop,
                successful_output_tokens_per_second=successful_output_tokens_per_second(
                    closed_loop, config.saturation_steady_seconds
                ),
                peak_process_rss_mb=profiler_report.peak_process_rss_mb,
                peak_gpu_memory_used_mb=profiler_report.peak_gpu_memory_used_mb,
            )
        )

    return CandidateResult(spec=spec, status="completed", aggregate=aggregate_repeats(repeats))


async def _run_group(
    group_candidates: list[OptimizerCandidateSpec],
    config: OptimizerSearchConfig,
    records: list[PromptRecord],
    token_counter: TokenCounter | None,
    backend_factory: Callable[[str, ModelConfig, BackendConfig], InferenceBackend],
) -> list[CandidateResult]:
    from inference_optimizer.api.app import create_app
    from inference_optimizer.api.config import ApiSettings

    first = group_candidates[0]
    model_config = load_model_config(first.quantization.model_config_path)
    backend_config = _build_backend_config(first)
    backend = backend_factory(first.quantization.backend_type, model_config, backend_config)
    resolved_token_counter = token_counter or HFTokenizerCounter(
        config.tokenizer_repo or model_config.tokenizer
    )

    try:
        await backend.start()
        health = await backend.health_check()
        if not health.healthy:
            raise InferenceOptimizerError(f"Backend reported unhealthy: {health.detail}")
    except InferenceOptimizerError as exc:
        logger.warning(
            "optimizer_backend_group_unavailable",
            group=_backend_group_key(first),
            error=str(exc),
        )
        return [
            CandidateResult(spec=spec, status="unavailable", unavailable_reason=str(exc))
            for spec in group_candidates
        ]

    results: list[CandidateResult] = []
    try:
        api_settings = ApiSettings(
            backend_type=backend.backend_config.backend_type,
            concurrency_limit=max(c.concurrency for c in group_candidates) + 16,
        )
        app = create_app(settings=api_settings, backend=backend)

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://optimizer-search"
            ) as client:
                for spec in group_candidates:
                    prompt = _sample_prompt(records, spec, config.sample_seed)
                    if prompt is None:
                        results.append(
                            CandidateResult(
                                spec=spec,
                                status="unavailable",
                                unavailable_reason=(
                                    "no workload record matches "
                                    f"input_length_target={spec.context.input_length_target}"
                                ),
                            )
                        )
                        continue
                    def _profiler_factory(run_id: str = spec.id) -> BackgroundProfiler:
                        return BackgroundProfiler(
                            run_id=run_id, interval_seconds=config.profiling_interval_seconds
                        )

                    results.append(
                        await _measure_candidate(
                            client,
                            spec,
                            config,
                            prompt,
                            resolved_token_counter,
                            _profiler_factory,
                        )
                    )
    finally:
        await backend.stop()

    return results


async def run_optimization_search(
    config: OptimizerSearchConfig,
    candidates: list[OptimizerCandidateSpec],
    repo_root: Path | None = None,
    token_counter: TokenCounter | None = None,
    backend_factory: Callable[[str, ModelConfig, BackendConfig], InferenceBackend] | None = None,
) -> list[CandidateResult]:
    """`token_counter`/`backend_factory` default to the real HF tokenizer and
    the real backend registry; tests inject fakes for both, same convention
    as baseline/runner.py::run_baseline. `repo_root` is accepted for
    signature symmetry with the other Day N runners but unused here (no
    provenance file is written by this function; persistence.py handles
    that at the report level)."""
    del repo_root
    records = load_dataset(config.workload_path)
    resolved_backend_factory = backend_factory or create_backend

    results: list[CandidateResult] = []
    for _group_key, group_iter in groupby(candidates, key=_backend_group_key):
        group_candidates = list(group_iter)
        logger.info(
            "optimizer_group_starting",
            group=_backend_group_key(group_candidates[0]),
            candidate_count=len(group_candidates),
        )
        results.extend(
            await _run_group(
                group_candidates, config, records, token_counter, resolved_backend_factory
            )
        )

    return results
