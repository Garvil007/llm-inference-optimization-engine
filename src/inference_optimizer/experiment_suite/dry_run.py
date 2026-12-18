"""Day 25 brief: "Add configuration validation, execution logs, and a
dry-run mode." Dry-run shows the readiness check result and the exact
stage plan for every quantization choice -- no backend started, no
benchmark executed -- same convention as optimizer/dry_run.py."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from inference_optimizer.experiment_suite.config import ExperimentSuiteConfig
from inference_optimizer.experiment_suite.readiness import ReadinessReport, check_readiness


class ChoicePlan(BaseModel):
    choice_id: str
    stages: list[str]


class DryRunPlan(BaseModel):
    readiness: ReadinessReport
    choice_plans: list[ChoicePlan]
    run_quality_eval: bool
    eval_reference_choice_id: str | None


def build_dry_run_plan(config: ExperimentSuiteConfig, repo_root: Path | None = None) -> DryRunPlan:
    readiness = check_readiness(config, repo_root)
    choice_plans: list[ChoicePlan] = []
    for choice in config.quantization_choices:
        stages = ["baseline (warmup + workload + profiling, persist raw+aggregate)"]
        if config.run_concurrency_sweep:
            stages.append(f"concurrency_sweep (levels={config.concurrency_levels})")
        if config.run_quality_eval:
            stages.append("quality_eval")
        choice_plans.append(ChoicePlan(choice_id=choice.id, stages=stages))

    return DryRunPlan(
        readiness=readiness,
        choice_plans=choice_plans,
        run_quality_eval=config.run_quality_eval,
        eval_reference_choice_id=config.eval_reference_choice_id,
    )
