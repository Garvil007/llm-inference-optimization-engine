"""Day 18 reliability/fault-injection framework: a controllable fault-injecting
backend double, a config-driven scenario runner that drives it through the
real FastAPI app (in-process, no subprocess), and report rendering. See
docs/reliability.md.
"""

from inference_optimizer.reliability.config import (
    ReliabilityConfig,
    load_reliability_config,
)
from inference_optimizer.reliability.fault_backend import FaultInjectingBackend, FaultScenario
from inference_optimizer.reliability.findings import (
    render_findings_markdown,
    write_findings_markdown,
)
from inference_optimizer.reliability.models import (
    RecoveryObservation,
    ReliabilitySuiteReport,
    ScenarioResult,
)
from inference_optimizer.reliability.persistence import write_outcomes_jsonl, write_report_json
from inference_optimizer.reliability.runner import run_reliability_suite

__all__ = [
    "ReliabilityConfig",
    "load_reliability_config",
    "FaultInjectingBackend",
    "FaultScenario",
    "ScenarioResult",
    "RecoveryObservation",
    "ReliabilitySuiteReport",
    "run_reliability_suite",
    "render_findings_markdown",
    "write_findings_markdown",
    "write_outcomes_jsonl",
    "write_report_json",
]
