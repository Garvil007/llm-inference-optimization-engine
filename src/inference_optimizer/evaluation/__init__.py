"""Day 16: output-quality evaluation (dataset, metrics, run orchestration,
reference-vs-candidate regression comparison)."""

from inference_optimizer.evaluation.comparison import compare_runs
from inference_optimizer.evaluation.config import EvalConfig, EvalModelSpec, load_eval_config
from inference_optimizer.evaluation.dataset import load_eval_dataset, validate_eval_dataset
from inference_optimizer.evaluation.models import (
    ConfidenceInterval,
    EvalDatasetManifest,
    EvalExample,
    EvalRunReport,
    ExampleScore,
    PredictionRecord,
    RegressionFinding,
    RegressionReport,
    TaskMetricSummary,
    TaskType,
)
from inference_optimizer.evaluation.runner import run_evaluation

__all__ = [
    "ConfidenceInterval",
    "EvalConfig",
    "EvalDatasetManifest",
    "EvalExample",
    "EvalModelSpec",
    "EvalRunReport",
    "ExampleScore",
    "PredictionRecord",
    "RegressionFinding",
    "RegressionReport",
    "TaskMetricSummary",
    "TaskType",
    "compare_runs",
    "load_eval_config",
    "load_eval_dataset",
    "run_evaluation",
    "validate_eval_dataset",
]
