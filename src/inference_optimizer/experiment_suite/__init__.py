"""Day 25: end-to-end automated benchmark experiment suite.

Orchestrates existing, already-tested day modules (readiness checks, Day 6
baseline, a Day 14-style closed-loop concurrency sweep, Day 16 evaluation,
Day 7-style reporting) behind one command:
`python -m inference_optimizer experiment run --config <path>`. This
package adds no new benchmarking logic of its own -- every measurement is
taken by calling the real, already-verified function from the day that
built it.
"""

from inference_optimizer.experiment_suite.config import (
    ExperimentSuiteConfig,
    QuantizationChoice,
    load_suite_config,
)
from inference_optimizer.experiment_suite.runner import run_suite
from inference_optimizer.experiment_suite.state import SuiteState

__all__ = [
    "ExperimentSuiteConfig",
    "QuantizationChoice",
    "SuiteState",
    "load_suite_config",
    "run_suite",
]
