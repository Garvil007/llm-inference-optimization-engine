"""Day 14 requirement 5: automatic rejection of incompatible configurations.

A configuration is incompatible when a chosen knob belongs to a different
backend than the chosen quantization/backend pairing -- e.g. a llama.cpp
batching override paired with backend_type="vllm". This is a purely
structural check (no backend is started), so it can reject candidates before
any real measurement is attempted. llama_cpp_cache is llama.cpp-only per
backends/models.py's LlamaCppCacheConfig docstring.
"""

from __future__ import annotations

from inference_optimizer.optimizer.models import BatchingChoice, CacheChoice, QuantizationChoice


def check_compatibility(
    quantization: QuantizationChoice, batching: BatchingChoice, cache: CacheChoice
) -> str | None:
    """Returns a human-readable rejection reason, or None if compatible."""
    if quantization.backend_type == "vllm" and batching.llama_cpp_batching is not None:
        return (
            f"batching choice {batching.id!r} sets llama_cpp_batching but "
            f"quantization choice {quantization.id!r} uses backend_type=vllm"
        )
    if quantization.backend_type == "llama-cpp" and batching.vllm_batching is not None:
        return (
            f"batching choice {batching.id!r} sets vllm_batching but "
            f"quantization choice {quantization.id!r} uses backend_type=llama-cpp"
        )
    if quantization.backend_type == "vllm" and cache.llama_cpp_cache is not None:
        return (
            f"cache choice {cache.id!r} sets llama_cpp_cache, which is llama.cpp-only, but "
            f"quantization choice {quantization.id!r} uses backend_type=vllm"
        )
    return None
