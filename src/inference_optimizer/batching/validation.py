"""Day 11 requirement 5: confirm configured batching parameters actually
reached the running server, instead of trusting the launch command alone.

Verified this session by starting a real `llama_cpp.server` 0.3.2 process
with `--n_batch 128 --n_ubatch 64`: it logs
`llama_new_context_with_model: n_batch       = 128` and
`llama_new_context_with_model: n_ubatch      = 64` to stdout at startup. The
same server build was also started with `--n_threads 3 --n_threads_batch 5`
and printed no thread-count confirmation line at all -- so those two fields
are passed through the command line but cannot be confirmed from server
output on this build, and this module says so rather than fabricating a
match. vLLM cannot be validated at all on this machine (no Linux+CUDA host,
see backends/vllm_backend.py) -- validate_vllm_batching() always reports
checked=False.
"""

from __future__ import annotations

import re

from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.backends.models import LlamaCppBatchingConfig, VLLMBatchingConfig
from inference_optimizer.batching.models import BatchingValidation, BatchingValidationField

_LLAMA_CPP_LOG_PATTERNS: dict[str, re.Pattern[str]] = {
    "n_batch": re.compile(r"n_batch\s*=\s*(\d+)"),
    "n_ubatch": re.compile(r"n_ubatch\s*=\s*(\d+)"),
}
_LLAMA_CPP_UNLOGGED_FIELDS = {"n_threads_batch"}
"""Fields llama_cpp.server 0.3.2 accepts on the command line but never
echoes back in its startup log (verified by direct inspection this session;
see module docstring) -- never claimed "matched", only "not checkable"."""


def validate_llama_cpp_batching(
    backend: InferenceBackend, expected: LlamaCppBatchingConfig | None
) -> BatchingValidation:
    if expected is None:
        return BatchingValidation(
            backend_type="llama-cpp",
            checked=True,
            fields=[],
            detail="No batching overrides configured; llama.cpp defaults apply.",
        )

    log_text = "\n".join(backend.output_tail)
    fields: list[BatchingValidationField] = []
    any_checkable = False

    for name, expected_value in (("n_batch", expected.n_batch), ("n_ubatch", expected.n_ubatch)):
        if expected_value is None:
            continue
        any_checkable = True
        match = _LLAMA_CPP_LOG_PATTERNS[name].search(log_text)
        observed = match.group(1) if match else None
        fields.append(
            BatchingValidationField(
                field=name,
                expected=str(expected_value),
                observed=observed,
                matched=observed is not None and int(observed) == expected_value,
            )
        )

    for name, expected_value in (("n_threads_batch", expected.n_threads_batch),):
        if expected_value is None:
            continue
        fields.append(
            BatchingValidationField(
                field=name,
                expected=str(expected_value),
                observed=None,
                matched=False,
            )
        )

    unlogged = [f.field for f in fields if f.field in _LLAMA_CPP_UNLOGGED_FIELDS]
    checked_fields = [f for f in fields if f.field not in _LLAMA_CPP_UNLOGGED_FIELDS]
    all_checked_matched = all(f.matched for f in checked_fields) if checked_fields else True

    detail_parts = []
    if checked_fields:
        detail_parts.append(
            "Confirmed from server startup log: "
            + ", ".join(
                f"{f.field}={f.observed} (expected {f.expected}, "
                f"{'match' if f.matched else 'MISMATCH'})"
                for f in checked_fields
            )
        )
    if unlogged:
        detail_parts.append(
            f"{', '.join(unlogged)} set on the command line but not confirmable: "
            "this llama_cpp.server build does not echo thread-count settings "
            "in its startup log."
        )
    if not any_checkable and not unlogged:
        detail_parts.append("No batching fields configured for this experiment.")

    return BatchingValidation(
        backend_type="llama-cpp",
        checked=bool(checked_fields) and all_checked_matched,
        fields=fields,
        detail=" ".join(detail_parts),
    )


def validate_vllm_batching(expected: VLLMBatchingConfig | None) -> BatchingValidation:
    return BatchingValidation(
        backend_type="vllm",
        checked=False,
        fields=[],
        detail=(
            "vLLM batching parameters cannot be validated on this machine "
            "(no Linux+CUDA host, see backends/vllm_backend.py's hardware "
            "gate) -- this experiment never reaches a point where a server "
            "log could be inspected."
        ),
    )
