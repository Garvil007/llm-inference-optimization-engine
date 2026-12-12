"""Day 15 realistic LLM serving workload simulator. See docs/simulator.md
and CLAUDE.md's Day 15 entry."""

from __future__ import annotations

from inference_optimizer.simulator.config import SimulatorConfig, load_simulator_config
from inference_optimizer.simulator.engine import run_simulator
from inference_optimizer.simulator.models import SimulatorComparisonReport
from inference_optimizer.simulator.persistence import write_report_json
from inference_optimizer.simulator.trace_builder import build_trace
from inference_optimizer.simulator.validation import validate_simulator_config

__all__ = [
    "SimulatorComparisonReport",
    "SimulatorConfig",
    "build_trace",
    "load_simulator_config",
    "run_simulator",
    "validate_simulator_config",
    "write_report_json",
]
