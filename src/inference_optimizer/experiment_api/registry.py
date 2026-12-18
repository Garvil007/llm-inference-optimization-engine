"""Lists models, backends, and known experiment configs. Reuses
`backends.load_model_config` (Day 2/3) rather than re-parsing YAML -- a
model config file that fails to validate is skipped with its path still
named, never silently dropped or crashed on.
"""

from __future__ import annotations

from pathlib import Path

from inference_optimizer.backends import load_model_config
from inference_optimizer.exceptions import InferenceOptimizerError
from inference_optimizer.experiment_api.schemas import (
    BackendInfo,
    ExperimentConfigInfo,
    ExperimentType,
    ModelInfo,
)
from inference_optimizer.experiment_api.security import REPORT_GLOBS, gpu_exclusive_default

_EXPERIMENT_TYPES: tuple[ExperimentType, ...] = (
    "baseline",
    "quantization",
    "load_test",
    "batching",
    "context_length",
    "simulator",
    "evaluation",
    "reliability",
    "optimizer",
)

# experiment_type -> this repo's known default config file (configs/*.yaml,
# the same files every earlier day's CLI command defaults to). A config
# listed here that no longer exists on disk is simply omitted by
# list_configs, never fabricated.
_DEFAULT_CONFIGS: dict[ExperimentType, str] = {
    "baseline": "configs/baseline.yaml",
    "quantization": "configs/quantization_matrix.yaml",
    "load_test": "configs/load_test.yaml",
    "batching": "configs/batching_matrix.yaml",
    "context_length": "configs/context_length_matrix.yaml",
    "simulator": "configs/simulator.yaml",
    "evaluation": "configs/evaluation.yaml",
    "reliability": "configs/reliability.yaml",
    "optimizer": "configs/optimizer_search.yaml",
}


def list_models(repo_root: Path = Path(".")) -> list[ModelInfo]:
    models: list[ModelInfo] = []
    for path in sorted((repo_root / "configs" / "models").glob("*.yaml")):
        try:
            config = load_model_config(path)
        except InferenceOptimizerError:
            continue
        backend_hint: str = "llama-cpp" if config.llama_cpp is not None else "vllm"
        models.append(
            ModelInfo(
                name=config.name,
                config_path=path,
                backend_type_hint=backend_hint,  # type: ignore[arg-type]
                quantization=config.quantization,
                context_limit=config.context_limit,
            )
        )
    return models


def list_backends() -> list[BackendInfo]:
    return [
        BackendInfo(name="llama-cpp", available=True),
        BackendInfo(
            name="vllm",
            available=False,
            unavailable_reason=(
                "No confirmed Linux+CUDA host available in this environment "
                "(see CLAUDE.md Day 3/9) -- scaffold only, untestable here."
            ),
        ),
    ]


def list_experiment_configs(repo_root: Path = Path(".")) -> list[ExperimentConfigInfo]:
    configs: list[ExperimentConfigInfo] = []
    for experiment_type in _EXPERIMENT_TYPES:
        candidate = repo_root / _DEFAULT_CONFIGS[experiment_type]
        if candidate.is_file():
            configs.append(
                ExperimentConfigInfo(
                    experiment_type=experiment_type,
                    config_path=candidate,
                    gpu_exclusive_default=gpu_exclusive_default(experiment_type),
                )
            )
    return configs


__all__ = ["list_models", "list_backends", "list_experiment_configs", "REPORT_GLOBS"]
