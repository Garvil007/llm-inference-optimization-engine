"""Deterministic unit tests for Day 14's compatibility rejection rules
(optimizer/compatibility.py) -- requirement 5. Each test covers one
structural incompatibility or its compatible counterpart.
"""

from __future__ import annotations

from inference_optimizer.backends.models import (
    LlamaCppBatchingConfig,
    LlamaCppCacheConfig,
    VLLMBatchingConfig,
)
from inference_optimizer.optimizer.compatibility import check_compatibility
from inference_optimizer.optimizer.models import BatchingChoice, CacheChoice, QuantizationChoice


def _quant(backend_type: str) -> QuantizationChoice:
    return QuantizationChoice(
        id="q",
        model_config_path="configs/models/fake.yaml",  # type: ignore[arg-type]
        backend_type=backend_type,  # type: ignore[arg-type]
        precision_label="Q4_K_M",
    )


def test_llama_cpp_batching_on_vllm_backend_is_incompatible() -> None:
    reason = check_compatibility(
        _quant("vllm"),
        BatchingChoice(id="b", llama_cpp_batching=LlamaCppBatchingConfig(n_batch=512)),
        CacheChoice(id="c"),
    )
    assert reason is not None
    assert "llama_cpp_batching" in reason


def test_vllm_batching_on_llama_cpp_backend_is_incompatible() -> None:
    reason = check_compatibility(
        _quant("llama-cpp"),
        BatchingChoice(id="b", vllm_batching=VLLMBatchingConfig(max_num_seqs=8)),
        CacheChoice(id="c"),
    )
    assert reason is not None
    assert "vllm_batching" in reason


def test_llama_cpp_cache_on_vllm_backend_is_incompatible() -> None:
    reason = check_compatibility(
        _quant("vllm"),
        BatchingChoice(id="b"),
        CacheChoice(id="c", llama_cpp_cache=LlamaCppCacheConfig(enabled=True)),
    )
    assert reason is not None
    assert "llama_cpp_cache" in reason


def test_matching_llama_cpp_knobs_are_compatible() -> None:
    reason = check_compatibility(
        _quant("llama-cpp"),
        BatchingChoice(id="b", llama_cpp_batching=LlamaCppBatchingConfig(n_batch=512)),
        CacheChoice(id="c", llama_cpp_cache=LlamaCppCacheConfig(enabled=True)),
    )
    assert reason is None


def test_no_knobs_set_is_always_compatible() -> None:
    reason = check_compatibility(_quant("vllm"), BatchingChoice(id="b"), CacheChoice(id="c"))
    assert reason is None
