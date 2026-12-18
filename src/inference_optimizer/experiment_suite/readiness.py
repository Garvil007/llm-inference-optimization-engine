"""Day 25 brief item 1: "Validate system readiness and experiment
configuration" before starting anything. Never raises on a readiness
problem -- returns a structured report so dry-run/CLI can show every issue
at once, and the runner can decide whether to stop (hard issues) or just
log (soft/informational ones)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from inference_optimizer.backends import load_model_config
from inference_optimizer.exceptions import InferenceOptimizerError
from inference_optimizer.experiment_suite.config import ExperimentSuiteConfig
from inference_optimizer.hardware import HardwareReport, detect_hardware


class ReadinessIssue(BaseModel):
    scope: str
    """What this issue is about: "workload", "eval_dataset", or a
    quantization choice id."""
    severity: str
    """"blocking" (the run cannot proceed at all) or "warning" (recorded,
    does not stop the suite)."""
    detail: str


class ReadinessReport(BaseModel):
    hardware: HardwareReport
    issues: list[ReadinessIssue]

    @property
    def ok(self) -> bool:
        return not any(issue.severity == "blocking" for issue in self.issues)


def check_readiness(
    config: ExperimentSuiteConfig, repo_root: Path | None = None
) -> ReadinessReport:
    """Measured, not assumed: actually calls detect_hardware() and actually
    tries to load every referenced config/dataset path -- never just checks
    that a path string looks plausible."""
    root = repo_root or Path.cwd()
    issues: list[ReadinessIssue] = []

    workload_rel = config.workload_path
    workload_path = root / workload_rel if not workload_rel.is_absolute() else workload_rel
    if not workload_path.exists():
        issues.append(
            ReadinessIssue(
                scope="workload",
                severity="blocking",
                detail=f"workload_path not found: {workload_path}",
            )
        )

    if config.run_quality_eval:
        eval_path = (
            root / config.eval_dataset_path
            if not config.eval_dataset_path.is_absolute()
            else config.eval_dataset_path
        )
        if not eval_path.exists():
            issues.append(
                ReadinessIssue(
                    scope="eval_dataset",
                    severity="blocking",
                    detail=f"eval_dataset_path not found: {eval_path}",
                )
            )

    for choice in config.quantization_choices:
        choice_config_path = (
            root / choice.model_config_path
            if not choice.model_config_path.is_absolute()
            else choice.model_config_path
        )
        if not choice_config_path.exists():
            issues.append(
                ReadinessIssue(
                    scope=choice.id,
                    severity="blocking",
                    detail=f"model_config_path not found: {choice_config_path}",
                )
            )
            continue

        try:
            model_config = load_model_config(choice_config_path)
        except InferenceOptimizerError as exc:
            issues.append(
                ReadinessIssue(
                    scope=choice.id,
                    severity="blocking",
                    detail=f"model config failed to load: {exc}",
                )
            )
            continue

        if choice.backend_type == "llama-cpp" and model_config.llama_cpp is not None:
            gguf_path = model_config.llama_cpp.model_path
            resolved_gguf = root / gguf_path if not gguf_path.is_absolute() else gguf_path
            if not resolved_gguf.exists():
                issues.append(
                    ReadinessIssue(
                        scope=choice.id,
                        severity="blocking",
                        detail=f"GGUF checkpoint not found: {resolved_gguf}",
                    )
                )
        elif choice.backend_type == "vllm":
            issues.append(
                ReadinessIssue(
                    scope=choice.id,
                    severity="warning",
                    detail=(
                        "backend_type=vllm has never run successfully on this "
                        "project's development machine (no confirmed Linux+CUDA "
                        "host, CLAUDE.md Day 3/9) -- expect 'unavailable', not a "
                        "crash, if attempted here."
                    ),
                )
            )

    return ReadinessReport(hardware=detect_hardware(), issues=issues)
