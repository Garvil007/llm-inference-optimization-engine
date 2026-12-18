"""Safeguards against arbitrary shell command execution (Day 23 brief
requirement). Two defenses:

1. `resolve_config_path` restricts every config path a client can submit to
   a real `.yaml` file inside this repo's `configs/` directory (resolved and
   checked with `Path.resolve()` + `is_relative_to`, which blocks `../`
   traversal and absolute-path escapes alike).
2. `build_command` never builds a shell string. It returns a fixed argv
   list (`[sys.executable, "-m", "inference_optimizer", <subcommand>,
   "--config", str(config_path)]`) passed straight to
   `asyncio.create_subprocess_exec` (runner.py) -- no `shell=True`, no
   string interpolation a client could inject into. `experiment_type` is a
   closed Literal (schemas.py) validated by Pydantic before this module ever
   sees it, so only the nine known subcommands below are reachable.
"""

from __future__ import annotations

import sys
from pathlib import Path

from inference_optimizer.experiment_api.schemas import ExperimentType

# experiment_type -> (CLI subcommand, whether it starts a backend and should
# therefore be GPU-exclusive by default). All nine are real commands already
# built and tested on earlier days (see cli/main.py) -- this module never
# invents new benchmarking behavior, only decides how to launch it safely.
_SUBCOMMANDS: dict[ExperimentType, tuple[str, bool]] = {
    "baseline": ("baseline", True),
    "quantization": ("quantization-benchmark", True),
    "load_test": ("load-test", True),
    "batching": ("batching-benchmark", True),
    "context_length": ("context-benchmark", True),
    "simulator": ("simulate", True),
    "evaluation": ("evaluate", True),
    "reliability": ("reliability-test", False),
    "optimizer": ("optimize", True),
}

# Known default report/comparison artifact locations per experiment_type,
# mirroring each day's own CLI output_dir default (configs/*.yaml) and
# dashboard/discovery.py's registry. Used to locate a completed run's
# report after its subprocess exits -- never guessed, always matched
# against what that day's command actually writes.
REPORT_GLOBS: dict[ExperimentType, str] = {
    "baseline": "results/baseline/*_report.json",
    "quantization": "reports/quantization/comparison.csv",
    "load_test": "results/load_test/load_test_report.json",
    "batching": "results/batching/batching_matrix_report.json",
    "context_length": "results/context_length/context_length_report.json",
    "simulator": "reports/simulator/simulator_report.json",
    "evaluation": "results/eval/eval_*_report.json",
    "reliability": "results/reliability/reliability_report.json",
    "optimizer": "reports/optimizer/optimizer_report.json",
}


class ConfigPathError(ValueError):
    pass


def resolve_config_path(raw_path: Path, repo_root: Path = Path(".")) -> Path:
    """Resolve `raw_path` and reject anything outside `configs/` or not a
    real `.yaml` file. Raises ConfigPathError (never passes the raw string
    anywhere else) on any violation."""
    configs_root = (repo_root / "configs").resolve()
    candidate = (repo_root / raw_path).resolve()
    if not candidate.is_relative_to(configs_root):
        raise ConfigPathError(f"config_path must be inside {configs_root}, got {candidate}")
    if candidate.suffix != ".yaml":
        raise ConfigPathError(f"config_path must be a .yaml file, got {candidate}")
    if not candidate.is_file():
        raise ConfigPathError(f"config_path does not exist: {candidate}")
    return candidate


def gpu_exclusive_default(experiment_type: ExperimentType) -> bool:
    return _SUBCOMMANDS[experiment_type][1]


def build_command(experiment_type: ExperimentType, config_path: Path) -> list[str]:
    """Fixed argv, never a shell string. `config_path` must already be the
    output of `resolve_config_path` -- this function does not re-validate
    it, since it has no information a caller skipped that check."""
    subcommand, _ = _SUBCOMMANDS[experiment_type]
    return [
        sys.executable,
        "-m",
        "inference_optimizer",
        subcommand,
        "--config",
        str(config_path),
    ]
