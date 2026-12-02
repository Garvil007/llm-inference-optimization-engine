"""Day 9 quantization matrix runner: executes one Day 6 baseline run per
QuantizationExperimentSpec, all sharing the identical sampled workload,
sampling settings, warmup/repeat counts, and target output length (every
experiment is built from the same QuantizationMatrixConfig.shared fields) --
only model_config_path/backend_type vary.

Each experiment reuses baseline/runner.py::run_baseline() unmodified: it
already starts the backend, catches InferenceOptimizerError (including
UnsupportedHardwareError, e.g. vLLM on this Windows machine) and returns a
BaselineReport with status="unavailable" and the real exception message --
this runner never fabricates a result for an experiment that couldn't run.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from inference_optimizer.backends import BackendConfig, ModelConfig
from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.baseline.config import BaselineConfig
from inference_optimizer.baseline.runner import run_baseline
from inference_optimizer.benchmark import TokenCounter
from inference_optimizer.logging import get_logger
from inference_optimizer.quantization.comparison import build_comparison_rows
from inference_optimizer.quantization.config import QuantizationMatrixConfig
from inference_optimizer.quantization.models import (
    QuantizationExperimentResult,
    QuantizationMatrixReport,
)

logger = get_logger(__name__)


def _unsupported_note(result: QuantizationExperimentResult) -> str | None:
    if result.status == "completed":
        return None
    return (
        f"{result.spec.id} ({result.spec.precision_label} on {result.spec.backend_type}, "
        f"format={result.spec.format_family}): {result.unavailable_reason or 'unavailable'}"
    )


async def run_quantization_matrix(
    config: QuantizationMatrixConfig,
    repo_root: Path | None = None,
    token_counter: TokenCounter | None = None,
    backend_factory: Callable[[str, ModelConfig, BackendConfig], InferenceBackend] | None = None,
) -> QuantizationMatrixReport:
    """`token_counter`/`backend_factory` default to the real HF tokenizer and
    the real backend registry; tests inject fakes for both, same convention
    as baseline/runner.py::run_baseline.
    """
    run_started_at = datetime.now(UTC).isoformat()
    results: list[QuantizationExperimentResult] = []

    for spec in config.experiments:
        baseline_config = BaselineConfig(
            model_config_path=spec.model_config_path,
            backend_type=spec.backend_type,
            workload_path=config.workload_path,
            sample_count=config.sample_count,
            sample_seed=config.sample_seed,
            categories=config.categories,
            input_length_targets=config.input_length_targets,
            warmup_count=config.warmup_count,
            repeats=config.repeats,
            tokenizer_repo=config.tokenizer_repo,
            max_tokens_override=config.max_tokens_override,
            output_dir=config.output_dir / spec.id,
            enable_profiling=config.enable_profiling,
            profiling_interval_seconds=config.profiling_interval_seconds,
        )

        logger.info(
            "quantization_experiment_starting",
            experiment_id=spec.id,
            precision_label=spec.precision_label,
            backend_type=spec.backend_type,
        )
        report = await run_baseline(
            baseline_config,
            repo_root=repo_root,
            token_counter=token_counter,
            backend_factory=backend_factory,
        )

        if report.status == "completed":
            results.append(
                QuantizationExperimentResult(
                    spec=spec, status="completed", baseline_report=report
                )
            )
        else:
            logger.warning(
                "quantization_experiment_unavailable",
                experiment_id=spec.id,
                reason=report.unavailable_reason,
            )
            results.append(
                QuantizationExperimentResult(
                    spec=spec,
                    status="unavailable",
                    unavailable_reason=report.unavailable_reason,
                )
            )

    comparison_rows = build_comparison_rows(results)
    confounded_by_backend = len({row.backend_type for row in comparison_rows}) > 1
    unsupported_notes = [
        note for result in results if (note := _unsupported_note(result)) is not None
    ]

    return QuantizationMatrixReport(
        run_started_at=run_started_at,
        results=results,
        comparison_rows=comparison_rows,
        confounded_by_backend=confounded_by_backend,
        unsupported_notes=unsupported_notes,
    )
