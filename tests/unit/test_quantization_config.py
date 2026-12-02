"""Loader tests for QuantizationMatrixConfig -- mirrors
test_baseline_config.py's pattern (if present) for baseline/config.py.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from inference_optimizer.exceptions import ConfigurationError
from inference_optimizer.quantization.config import load_quantization_matrix

_VALID_YAML = """
workload_path: data/workloads/prompts_v1.jsonl
sample_count: 4
sample_seed: 0
warmup_count: 1
repeats: 2
output_dir: results/quantization
experiments:
  - id: exp_a
    model_config_path: configs/models/qwen2.5-0.5b-instruct.yaml
    backend_type: llama-cpp
    precision_label: Q4_K_M
    format_family: gguf
    description: baseline quant
"""


def test_loads_valid_matrix_config(tmp_path: Path) -> None:
    config_path = tmp_path / "matrix.yaml"
    config_path.write_text(_VALID_YAML, encoding="utf-8")

    config = load_quantization_matrix(config_path)

    assert config.sample_count == 4
    assert len(config.experiments) == 1
    assert config.experiments[0].id == "exp_a"
    assert config.experiments[0].format_family == "gguf"


def test_missing_file_raises_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="not found"):
        load_quantization_matrix(tmp_path / "missing.yaml")


def test_missing_experiments_field_raises_configuration_error(tmp_path: Path) -> None:
    config_path = tmp_path / "matrix.yaml"
    config_path.write_text("workload_path: data/workloads/prompts_v1.jsonl\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="Invalid quantization matrix config"):
        load_quantization_matrix(config_path)


def test_invalid_format_family_raises_configuration_error(tmp_path: Path) -> None:
    config_path = tmp_path / "matrix.yaml"
    config_path.write_text(
        _VALID_YAML.replace("format_family: gguf", "format_family: not_a_real_format"),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="Invalid quantization matrix config"):
        load_quantization_matrix(config_path)
