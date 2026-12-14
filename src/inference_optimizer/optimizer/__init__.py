"""Day 14 rule-based inference configuration optimizer. See
docs/optimizer.md and CLAUDE.md's Day 14 entry."""

from __future__ import annotations

from inference_optimizer.optimizer.config import OptimizerSearchConfig, load_optimizer_config
from inference_optimizer.optimizer.dry_run import build_dry_run_plan
from inference_optimizer.optimizer.engine import run_optimizer
from inference_optimizer.optimizer.models import (
    CandidateResult,
    DryRunPlan,
    OptimizationRecommendation,
    OptimizerCandidateSpec,
    OptimizerReport,
    ParetoPoint,
    QualityGateConfig,
    QualityGateReport,
    RankedCandidate,
)
from inference_optimizer.optimizer.persistence import write_report_json
from inference_optimizer.optimizer.plots import generate_quality_vs_throughput_plot
from inference_optimizer.optimizer.quality import run_quality_gate
from inference_optimizer.optimizer.search_space import build_candidates

__all__ = [
    "CandidateResult",
    "DryRunPlan",
    "OptimizationRecommendation",
    "OptimizerCandidateSpec",
    "OptimizerReport",
    "OptimizerSearchConfig",
    "ParetoPoint",
    "QualityGateConfig",
    "QualityGateReport",
    "RankedCandidate",
    "build_candidates",
    "build_dry_run_plan",
    "generate_quality_vs_throughput_plot",
    "load_optimizer_config",
    "run_optimizer",
    "run_quality_gate",
    "write_report_json",
]
