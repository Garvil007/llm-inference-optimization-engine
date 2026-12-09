"""validate_llama_cpp_batching/validate_vllm_batching tests against a fake
backend's output_tail -- the regex patterns themselves were verified against
a real llama_cpp.server 0.3.2 startup log this session (see
batching/validation.py's module docstring); these tests exercise the
matching/mismatch/unloggable-field logic deterministically.
"""

from __future__ import annotations

from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.backends.models import (
    BackendConfig,
    LlamaCppBatchingConfig,
    ModelConfig,
    VLLMBatchingConfig,
)
from inference_optimizer.batching.validation import (
    validate_llama_cpp_batching,
    validate_vllm_batching,
)


def _model_config() -> ModelConfig:
    return ModelConfig(
        name="fake-model",
        tokenizer="fake/tokenizer",
        revision="deadbeef",
        context_limit=2048,
        quantization="Q4_K_M",
        license="apache-2.0",
    )


class _FakeBackend(InferenceBackend):
    def __init__(self, log_lines: list[str]) -> None:
        super().__init__(_model_config(), BackendConfig(backend_type="llama-cpp"))
        self._log_lines = log_lines

    @property
    def output_tail(self) -> list[str]:
        return self._log_lines

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def health_check(self):  # type: ignore[override]
        raise NotImplementedError

    def generate_stream(self, prompt: str, **params: object):  # type: ignore[override]
        raise NotImplementedError


def test_matching_log_lines_report_matched() -> None:
    backend = _FakeBackend(
        [
            "llama_new_context_with_model: n_batch       = 128",
            "llama_new_context_with_model: n_ubatch      = 64",
        ]
    )
    expected = LlamaCppBatchingConfig(n_batch=128, n_ubatch=64)

    result = validate_llama_cpp_batching(backend, expected)

    assert result.checked is True
    assert {f.field: f.matched for f in result.fields} == {"n_batch": True, "n_ubatch": True}


def test_mismatched_log_value_reports_not_matched() -> None:
    backend = _FakeBackend(["llama_new_context_with_model: n_batch       = 999"])
    expected = LlamaCppBatchingConfig(n_batch=128)

    result = validate_llama_cpp_batching(backend, expected)

    assert result.checked is False
    field = result.fields[0]
    assert field.matched is False
    assert field.observed == "999"
    assert field.expected == "128"


def test_unloggable_field_never_marked_matched() -> None:
    backend = _FakeBackend([])
    expected = LlamaCppBatchingConfig(n_threads_batch=5)

    result = validate_llama_cpp_batching(backend, expected)

    field = result.fields[0]
    assert field.field == "n_threads_batch"
    assert field.matched is False
    assert field.observed is None
    assert "not confirmable" in result.detail


def test_no_batching_config_is_checked_trivially() -> None:
    backend = _FakeBackend([])

    result = validate_llama_cpp_batching(backend, None)

    assert result.checked is True
    assert result.fields == []


def test_vllm_is_never_checked_on_this_machine() -> None:
    result = validate_vllm_batching(VLLMBatchingConfig(max_num_seqs=8))

    assert result.checked is False
    assert result.backend_type == "vllm"
