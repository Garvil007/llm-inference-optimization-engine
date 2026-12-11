"""Deterministic unit tests for Day 14's grid builder (optimizer/
search_space.py) -- requirements 1, 4, 5: cartesian product size,
incompatible-combo rejection, and the max_combinations cap raising
ConfigurationError rather than silently truncating.
"""

from __future__ import annotations

import pytest

from inference_optimizer.backends.models import VLLMBatchingConfig
from inference_optimizer.exceptions import ConfigurationError
from inference_optimizer.optimizer.config import OptimizerSearchConfig
from inference_optimizer.optimizer.models import (
    BatchingChoice,
    CacheChoice,
    ContextChoice,
    QuantizationChoice,
)
from inference_optimizer.optimizer.search_space import build_candidates


def _base_config(**overrides: object) -> OptimizerSearchConfig:
    defaults: dict[str, object] = {
        "quantization_choices": [
            QuantizationChoice(
                id="q4",
                model_config_path="configs/models/fake.yaml",
                backend_type="llama-cpp",
                precision_label="Q4_K_M",
            )
        ],
        "batching_choices": [BatchingChoice(id="default")],
        "cache_choices": [CacheChoice(id="off")],
        "context_choices": [ContextChoice(id="ctx", input_length_target=128)],
        "concurrency_levels": [1, 2],
        "max_combinations": 24,
    }
    defaults.update(overrides)
    return OptimizerSearchConfig(**defaults)  # type: ignore[arg-type]


def test_grid_size_is_cartesian_product_of_all_dimensions() -> None:
    config = _base_config(
        batching_choices=[BatchingChoice(id="a"), BatchingChoice(id="b")],
        concurrency_levels=[1, 2, 4],
    )
    candidates, rejections = build_candidates(config)
    assert len(candidates) == 1 * 2 * 1 * 1 * 3
    assert rejections == []


def test_concurrency_below_one_is_rejected_not_silently_dropped() -> None:
    config = _base_config(concurrency_levels=[1, 0])
    candidates, rejections = build_candidates(config)
    assert len(candidates) == 1
    assert len(rejections) == 1
    assert "concurrency" in rejections[0].reason


def test_incompatible_combo_is_rejected() -> None:
    config = _base_config(
        batching_choices=[BatchingChoice(id="vllm_knob", vllm_batching=VLLMBatchingConfig())],
        concurrency_levels=[1],
    )
    candidates, rejections = build_candidates(config)
    assert candidates == []
    assert len(rejections) == 1
    assert "vllm_batching" in rejections[0].reason


def test_exceeding_max_combinations_raises_configuration_error() -> None:
    config = _base_config(concurrency_levels=[1, 2, 3], max_combinations=1)
    with pytest.raises(ConfigurationError, match="max_combinations"):
        build_candidates(config)
