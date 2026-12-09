"""Day 11 inference batching framework: a backend-specific batching
configuration interface (see backends/models.py), a matrix runner that
measures low-concurrency latency and saturated throughput separately per
configuration, validation against the running server's own startup log, and
a best-config finding under a configurable p95 latency constraint. See
docs/batching.md.
"""

from inference_optimizer.batching.comparison import build_comparison_rows, write_comparison_csv
from inference_optimizer.batching.config import BatchingMatrixConfig, load_batching_matrix
from inference_optimizer.batching.findings import (
    render_findings_markdown,
    write_findings_markdown,
)
from inference_optimizer.batching.models import (
    BatchingComparisonRow,
    BatchingExperimentResult,
    BatchingExperimentSpec,
    BatchingMatrixReport,
    BatchingValidation,
    BestConfigFinding,
)
from inference_optimizer.batching.persistence import write_report_json
from inference_optimizer.batching.runner import run_batching_matrix

__all__ = [
    "BatchingExperimentSpec",
    "BatchingExperimentResult",
    "BatchingComparisonRow",
    "BatchingValidation",
    "BestConfigFinding",
    "BatchingMatrixReport",
    "BatchingMatrixConfig",
    "load_batching_matrix",
    "run_batching_matrix",
    "build_comparison_rows",
    "write_comparison_csv",
    "render_findings_markdown",
    "write_findings_markdown",
    "write_report_json",
]
