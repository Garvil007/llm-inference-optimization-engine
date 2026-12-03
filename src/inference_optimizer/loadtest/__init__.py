"""Day 10 concurrent load-testing engine: configurable closed-loop
concurrency levels and open-loop arrival rates against the HTTP API, with
hardware-aware clamping, warmup/steady/cooldown phases, per-request TTFT/
TPOT/latency/status capture, and a throughput-vs-p95-latency saturation
finding. See docs/load_testing.md.
"""

from inference_optimizer.loadtest.closed_loop import run_closed_loop
from inference_optimizer.loadtest.comparison import detect_saturation, throughput_vs_latency_table
from inference_optimizer.loadtest.config import LoadTestConfig, load_load_test_config
from inference_optimizer.loadtest.findings import render_findings_markdown, write_findings_markdown
from inference_optimizer.loadtest.hardware_limits import (
    clamp_concurrency_levels,
    safe_concurrency_ceiling,
)
from inference_optimizer.loadtest.models import (
    ClosedLoopRunResult,
    HardwareCapNote,
    LoadTestReport,
    OpenLoopRunResult,
    RequestOutcome,
    RunSummary,
    SaturationFinding,
)
from inference_optimizer.loadtest.open_loop import run_open_loop
from inference_optimizer.loadtest.persistence import write_outcomes_jsonl, write_report_json
from inference_optimizer.loadtest.runner import run_load_test

__all__ = [
    "LoadTestConfig",
    "load_load_test_config",
    "run_load_test",
    "run_closed_loop",
    "run_open_loop",
    "RequestOutcome",
    "RunSummary",
    "ClosedLoopRunResult",
    "OpenLoopRunResult",
    "LoadTestReport",
    "HardwareCapNote",
    "SaturationFinding",
    "detect_saturation",
    "throughput_vs_latency_table",
    "clamp_concurrency_levels",
    "safe_concurrency_ceiling",
    "render_findings_markdown",
    "write_findings_markdown",
    "write_outcomes_jsonl",
    "write_report_json",
]
