"""Day 22: Streamlit dashboard data layer.

This package is the *only* thing `dashboard/app.py` (the Streamlit script)
imports from this project's own code -- it never imports `benchmark/`,
`baseline/`, `optimizer/`, etc. directly, so dashboard code stays separate
from benchmarking logic per the Day 22 brief. It reads already-written
result/report files from disk; it never starts a backend, runs a benchmark,
or computes a new metric that wasn't already measured by an earlier day.

There is no experiment database in this project (checked: no SQLite file,
no DB client dependency anywhere in `pyproject.toml` or `src/`) -- "the
existing experiment database and result files" from the brief is, in this
codebase, just the result/report files each earlier day's CLI command
already writes under `results/` and `reports/`. That is stated here
explicitly rather than assumed, and `discovery.py`'s docstring repeats it.
"""

from inference_optimizer.dashboard.discovery import (
    ExperimentRef,
    discover_experiments,
)
from inference_optimizer.dashboard.loaders import (
    load_eval,
    load_load_test,
    load_optimizer,
    load_quantization,
    load_reliability,
    load_run,
    load_simulator,
)
from inference_optimizer.dashboard.models import (
    KPISet,
    LatencyDistribution,
    LatencyThroughputPoint,
    ParetoPoint,
    QualityPerformancePoint,
    QuantizationRow,
    ResourceSample,
)

__all__ = [
    "ExperimentRef",
    "discover_experiments",
    "load_eval",
    "load_load_test",
    "load_optimizer",
    "load_quantization",
    "load_reliability",
    "load_run",
    "load_simulator",
    "KPISet",
    "LatencyDistribution",
    "LatencyThroughputPoint",
    "ParetoPoint",
    "QualityPerformancePoint",
    "QuantizationRow",
    "ResourceSample",
]
