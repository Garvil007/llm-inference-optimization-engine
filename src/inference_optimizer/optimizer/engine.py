"""Day 14 top-level orchestration: builds the search space, runs every
candidate, evaluates constraints, ranks, computes the Pareto frontier, and
builds a recommendation (or explanation) -- composing search_space.py,
runner.py, objective.py, and analysis.py into one OptimizerReport. Holds no
diagnostic or execution logic of its own, same separation-of-concerns
convention as diagnostics/engine.py.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from inference_optimizer.backends import BackendConfig, ModelConfig
from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.benchmark import TokenCounter
from inference_optimizer.optimizer.analysis import (
    build_recommendation,
    compute_pareto_frontier,
    rank_candidates,
)
from inference_optimizer.optimizer.config import OptimizerSearchConfig
from inference_optimizer.optimizer.models import ConstraintCheck, OptimizerReport
from inference_optimizer.optimizer.objective import evaluate_constraints
from inference_optimizer.optimizer.quality import run_quality_gate
from inference_optimizer.optimizer.runner import run_optimization_search
from inference_optimizer.optimizer.search_space import build_candidates

_SCOPE_CAVEAT = (
    "Results are scoped to this hardware, this model family, and the tested "
    "search space only. A candidate recommended here is the best observed among "
    "the configurations actually measured -- never claimed optimal over the "
    "full configuration space, which was not exhaustively searched."
)


async def run_optimizer(
    config: OptimizerSearchConfig,
    repo_root: Path | None = None,
    token_counter: TokenCounter | None = None,
    backend_factory: Callable[[str, ModelConfig, BackendConfig], InferenceBackend] | None = None,
) -> OptimizerReport:
    run_started_at = datetime.now(UTC).isoformat()
    candidates, rejections = build_candidates(config)

    # Quality is a property of the quantization choice alone (Day 17): run it
    # once per distinct quantization choice, independent of the performance
    # measurement below, so its result can gate every candidate that shares
    # that choice without re-measuring quality per candidate.
    quality_gate = await run_quality_gate(
        config.quality, config.quantization_choices, backend_factory=backend_factory
    )

    results = await run_optimization_search(
        config,
        candidates,
        repo_root=repo_root,
        token_counter=token_counter,
        backend_factory=backend_factory,
    )

    constraint_checks: list[ConstraintCheck] = []
    for result in results:
        if result.status != "completed" or result.aggregate is None:
            continue
        performance_check = evaluate_constraints(
            result.spec.id, result.aggregate, config.constraints
        )
        quality_check = (
            quality_gate.checks.get(result.spec.quantization.id)
            if quality_gate is not None
            else None
        )
        if quality_check is None:
            constraint_checks.append(performance_check)
        else:
            constraint_checks.append(
                ConstraintCheck(
                    candidate_id=result.spec.id,
                    satisfied=performance_check.satisfied and quality_check.satisfied,
                    violations=performance_check.violations,
                    quality_violations=quality_check.violations,
                )
            )

    quality_violation_counts = {
        check.candidate_id: len(check.quality_violations) for check in constraint_checks
    }

    ranked_feasible = rank_candidates(results, constraint_checks)
    pareto_frontier = compute_pareto_frontier(results, quality_violation_counts)
    recommendation, no_feasible_explanation = build_recommendation(
        ranked_feasible, results, constraint_checks
    )

    return OptimizerReport(
        run_started_at=run_started_at,
        constraints=config.constraints,
        results=results,
        rejections=rejections,
        constraint_checks=constraint_checks,
        ranked_feasible=ranked_feasible,
        pareto_frontier=pareto_frontier,
        quality_gate=quality_gate,
        recommendation=recommendation,
        no_feasible_explanation=no_feasible_explanation,
        search_scope_caveat=_SCOPE_CAVEAT,
    )
