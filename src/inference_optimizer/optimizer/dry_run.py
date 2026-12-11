"""Day 14 dry-run mode: shows the experiment matrix and an estimated
measured-time workload without starting any backend or claiming any
benchmark result. estimated_measured_seconds only covers the
warmup+steady+cooldown window search_space.py's candidates will actually
spend in run_closed_loop -- backend startup time is excluded, since it is
not knowable before a backend is actually started on this machine.
"""

from __future__ import annotations

from inference_optimizer.optimizer.config import OptimizerSearchConfig
from inference_optimizer.optimizer.models import (
    CandidateRejection,
    DryRunCandidate,
    DryRunPlan,
    OptimizerCandidateSpec,
)


def _describe(spec: OptimizerCandidateSpec) -> str:
    return (
        f"quantization={spec.quantization.precision_label} "
        f"({spec.quantization.backend_type}), batching={spec.batching.id}, "
        f"cache={spec.cache.id}, context={spec.context.id}, "
        f"concurrency={spec.concurrency}"
    )


def build_dry_run_plan(
    config: OptimizerSearchConfig,
    candidates: list[OptimizerCandidateSpec],
    rejections: list[CandidateRejection],
) -> DryRunPlan:
    per_candidate_seconds = config.repeats * (
        config.saturation_warmup_seconds
        + config.saturation_steady_seconds
        + config.saturation_cooldown_seconds
    )

    dry_run_candidates = [
        DryRunCandidate(
            candidate_id=spec.id,
            description=_describe(spec),
            estimated_measured_seconds=per_candidate_seconds,
        )
        for spec in candidates
    ]

    return DryRunPlan(
        candidate_count=len(candidates),
        rejected_count=len(rejections),
        repeats=config.repeats,
        estimated_total_measured_seconds=per_candidate_seconds * len(candidates),
        candidates=dry_run_candidates,
        rejections=rejections,
    )
