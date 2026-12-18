"""Day 25: the end-to-end automated benchmark experiment suite orchestrator.
Drives, per quantization choice: Day 6's baseline runner (workload + warmup +
profiling, items 5/6/7/9), this package's own concurrency sweep (item 6's
concurrency half, reusing Day 14's pattern), and optionally Day 16's
evaluation runner (item 8) -- then ranks completed choices into a
recommendation (item 10).

Every per-choice stage starts and stops its own backend in its own
try/finally (run_baseline, run_concurrency_sweep, and run_evaluation all
already do this -- see their own modules). This orchestrator launches no
process of its own outside those calls, so item 11 ("cleanly stop
processes it launched") is satisfied by construction: there is nothing
left running once a choice's stages return, success or failure.

Item 12 (failure recovery / resumption): each choice is wrapped in its own
try/except. A failure marks only that choice "failed" (with the real
exception message) and the suite continues with the next choice -- one
bad quantization config never aborts the whole run. `--resume` reloads a
prior run's SuiteState and skips any choice already "completed"."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path

from inference_optimizer.backends import BackendConfig, ModelConfig
from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.baseline.config import BaselineConfig
from inference_optimizer.baseline.runner import run_baseline
from inference_optimizer.benchmark.token_counter import TokenCounter
from inference_optimizer.evaluation import (
    EvalConfig,
    EvalModelSpec,
    load_eval_dataset,
    run_evaluation,
)
from inference_optimizer.evaluation import compare_runs as compare_eval_runs
from inference_optimizer.exceptions import InferenceOptimizerError
from inference_optimizer.experiment_suite.config import ExperimentSuiteConfig, QuantizationChoice
from inference_optimizer.experiment_suite.readiness import check_readiness
from inference_optimizer.experiment_suite.report import build_suite_report, write_suite_report
from inference_optimizer.experiment_suite.state import (
    ChoiceResult,
    SuiteState,
    SuiteStateStore,
    now_iso,
)
from inference_optimizer.experiment_suite.sweep import run_concurrency_sweep, write_sweep_report
from inference_optimizer.logging import get_logger

logger = get_logger(__name__)


def _run_dir(config: ExperimentSuiteConfig, run_id: str) -> Path:
    return config.output_dir / run_id


async def _run_choice(
    choice: QuantizationChoice,
    config: ExperimentSuiteConfig,
    run_dir: Path,
    backend_factory: Callable[[str, ModelConfig, BackendConfig], InferenceBackend] | None = None,
    token_counter: TokenCounter | None = None,
) -> ChoiceResult:
    """`backend_factory`/`token_counter` default to the real backend
    registry and the real HF tokenizer respectively; tests inject fakes so
    no real subprocess/model/network call is needed to exercise the
    suite's own orchestration, resume, and failure-recovery logic."""
    result = ChoiceResult(choice_id=choice.id, status="running", started_at=now_iso())

    try:
        baseline_config = BaselineConfig(
            model_config_path=choice.model_config_path,
            backend_type=choice.backend_type,
            workload_path=config.workload_path,
            sample_count=config.sample_count,
            sample_seed=config.sample_seed,
            warmup_count=config.warmup_count,
            repeats=config.baseline_repeats,
            max_tokens_override=config.max_tokens_override,
            output_dir=run_dir / "baseline" / choice.id,
        )
        baseline_report = await run_baseline(
            baseline_config, token_counter=token_counter, backend_factory=backend_factory
        )
        baseline_path = run_dir / "baseline" / choice.id / "baseline_report.json"
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(baseline_report.model_dump_json(indent=2), encoding="utf-8")
        result.baseline_report_path = str(baseline_path)

        if baseline_report.status != "completed":
            result.status = "failed"
            result.error = f"baseline unavailable: {baseline_report.unavailable_reason}"
            result.finished_at = now_iso()
            return result

        if config.run_concurrency_sweep:
            sweep_report = await run_concurrency_sweep(
                choice, config, backend_factory=backend_factory
            )
            sweep_path = write_sweep_report(sweep_report, run_dir / "sweep")
            result.sweep_report_path = str(sweep_path)
            if sweep_report.status != "completed":
                result.status = "failed"
                result.error = f"concurrency sweep unavailable: {sweep_report.unavailable_reason}"
                result.finished_at = now_iso()
                return result

        if config.run_quality_eval:
            eval_config = EvalConfig(
                dataset_path=config.eval_dataset_path,
                output_dir=run_dir / "eval",
                models=[
                    EvalModelSpec(
                        label=choice.id,
                        model_config_path=choice.model_config_path,
                        backend_type=choice.backend_type,
                    )
                ],
                max_tokens=config.eval_max_tokens,
                coding_timeout_seconds=config.eval_coding_timeout_seconds,
            )
            examples, manifest = load_eval_dataset(eval_config.dataset_path)
            eval_report = await run_evaluation(
                eval_config.models[0],
                eval_config,
                examples,
                manifest,
                backend_factory=backend_factory,
            )
            eval_path = run_dir / "eval" / f"{choice.id}_eval_report.json"
            eval_path.parent.mkdir(parents=True, exist_ok=True)
            eval_path.write_text(eval_report.model_dump_json(indent=2), encoding="utf-8")
            result.eval_report_path = str(eval_path)
            if eval_report.status != "completed":
                result.status = "failed"
                result.error = f"evaluation unavailable: {eval_report.unavailable_reason}"
                result.finished_at = now_iso()
                return result

        result.status = "completed"
    except InferenceOptimizerError as exc:
        result.status = "failed"
        result.error = str(exc)
        logger.error("suite_choice_failed", choice_id=choice.id, error=str(exc))
    except Exception as exc:  # noqa: BLE001 - a choice's failure must never abort the suite
        result.status = "failed"
        result.error = f"unexpected error: {exc}"
        logger.error("suite_choice_unexpected_error", choice_id=choice.id, error=str(exc))

    result.finished_at = now_iso()
    return result


async def run_suite(
    config: ExperimentSuiteConfig,
    config_path: Path,
    repo_root: Path | None = None,
    resume: bool = False,
    backend_factory: Callable[[str, ModelConfig, BackendConfig], InferenceBackend] | None = None,
    token_counter: TokenCounter | None = None,
) -> SuiteState:
    """`backend_factory`/`token_counter` default to each called stage's own
    real fallback (None -> create_backend / the real HF tokenizer); tests
    inject fakes for both."""
    root = repo_root or Path.cwd()
    run_id = config.run_id or str(uuid.uuid4())
    store = SuiteStateStore(config.output_dir)

    state = None
    if resume:
        state = store.load(run_id)
    if state is None:
        state = store.new(run_id, config_path)

    run_dir = _run_dir(config, run_id)

    readiness = check_readiness(config, root)
    state.readiness_ok = readiness.ok
    state.readiness_issues = [f"[{i.severity}] {i.scope}: {i.detail}" for i in readiness.issues]
    store.save(state)

    if not readiness.ok:
        logger.error("suite_readiness_failed", run_id=run_id, issues=state.readiness_issues)
        return state

    reference_eval_report = None
    for choice in config.quantization_choices:
        existing = state.choice(choice.id)
        if resume and existing is not None and existing.status == "completed":
            logger.info("suite_choice_skipped_already_completed", choice_id=choice.id)
            continue

        logger.info("suite_choice_starting", choice_id=choice.id, run_id=run_id)
        result = await _run_choice(
            choice, config, run_dir, backend_factory=backend_factory, token_counter=token_counter
        )
        state.upsert_choice(result)
        store.save(state)

        if (
            config.eval_reference_choice_id == choice.id
            and result.status == "completed"
            and result.eval_report_path is not None
        ):
            from inference_optimizer.evaluation.models import EvalRunReport

            reference_eval_report = EvalRunReport.model_validate_json(
                Path(result.eval_report_path).read_text(encoding="utf-8")
            )

    if (
        config.run_quality_eval
        and config.eval_reference_choice_id is not None
        and reference_eval_report is not None
    ):
        for choice in config.quantization_choices:
            if choice.id == config.eval_reference_choice_id:
                continue
            candidate_result = state.choice(choice.id)
            if (
                candidate_result is None
                or candidate_result.status != "completed"
                or candidate_result.eval_report_path is None
            ):
                continue
            from inference_optimizer.evaluation.models import EvalRunReport

            candidate_report = EvalRunReport.model_validate_json(
                Path(candidate_result.eval_report_path).read_text(encoding="utf-8")
            )
            regression = compare_eval_runs(reference_eval_report, candidate_report, threshold=0.10)
            regression_path = (
                run_dir
                / "eval"
                / f"{choice.id}_vs_{config.eval_reference_choice_id}_regression.json"
            )
            regression_path.write_text(regression.model_dump_json(indent=2), encoding="utf-8")

    report = build_suite_report(config, state, run_dir)
    report_path = write_suite_report(report, run_dir)
    state.report_path = str(report_path)
    state.recommendation = (
        report.recommendation.model_dump() if report.recommendation is not None else None
    )
    store.save(state)

    return state
