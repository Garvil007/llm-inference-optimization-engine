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
from inference_optimizer.optimizer.models import OptimizerReport
from inference_optimizer.optimizer.objective import evaluate_constraints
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

    results = await run_optimization_search(
        config,
        candidates,
        repo_root=repo_root,
        token_counter=token_counter,
        backend_factory=backend_factory,
    )

    constraint_checks = [
        evaluate_constraints(result.spec.id, result.aggregate, config.constraints)
        for result in results
        if result.status == "completed" and result.aggregate is not None
    ]

    ranked_feasible = rank_candidates(results, constraint_checks)
    pareto_frontier = compute_pareto_frontier(results)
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
        recommendation=recommendation,
        no_feasible_explanation=no_feasible_explanation,
        search_scope_caveat=_SCOPE_CAVEAT,
    )
