"""Typed schemas shared by every inference backend.

Fields: ModelConfig.name (str), .tokenizer (HF repo id, str), .revision (git sha, str),
.context_limit (int tokens), .quantization (str, e.g. "Q4_K_M"), .license (str),
.default_params.{temperature,top_p,max_tokens}, .llama_cpp.{repo_id,filename,model_path},
.vllm.{repo_id,quantization}. HealthStatus.{healthy (bool), backend_type (str),
detail (str), model_loaded (bool)}. GenerationResult.{text (str), finish_reason (str|None),
prompt_tokens (int|None), completion_tokens (int|None)}.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class GenerationParams(BaseModel):
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 256


class LlamaCppModelSource(BaseModel):
    """Where to get the GGUF file for the llama.cpp backend."""

    repo_id: str
    filename: str
    model_path: Path


class VLLMModelSource(BaseModel):
    """Where to get the full-precision/HF weights for the vLLM backend."""

    repo_id: str
    quantization: str = "none"


class ModelConfig(BaseModel):
    name: str
    tokenizer: str
    revision: str
    context_limit: int
    quantization: str
    license: str
    default_params: GenerationParams = GenerationParams()
    llama_cpp: LlamaCppModelSource | None = None
    vllm: VLLMModelSource | None = None


class LlamaCppBatchingConfig(BaseModel):
    """Day 11 batching knobs for `llama_cpp.server`, verified this session (via
    `llama_cpp.server.settings.ModelSettings`'s field signature, pinned version
    0.3.2) to be the only batching-relevant flags this server build actually
    accepts. It has no `n_parallel`/slots setting and no continuous-batching
    toggle at all -- true multi-sequence continuous batching is not exposed by
    this server version, and is moot anyway since LlamaCppBackend already
    serializes all requests through an asyncio.Lock (see llama_cpp_backend.py's
    Day 10 correctness fix). See docs/batching.md."""

    n_batch: int | None = None
    """Logical batch size for prompt processing (`--n_batch`). None leaves
    llama.cpp's own default (512)."""
    n_ubatch: int | None = None
    """Physical micro-batch size (`--n_ubatch`), must be <= n_batch. None
    leaves llama.cpp's own default (512)."""
    n_threads_batch: int | None = None
    """CPU threads dedicated to batch/prompt processing (`--n_threads_batch`).
    None leaves llama.cpp's own default (logical core count)."""


class VLLMBatchingConfig(BaseModel):
    """Day 11 batching knobs for vLLM's OpenAI-compatible server. Untestable on
    this machine (no Linux+CUDA host -- see vllm_backend.py's hardware gate);
    wired into the launch command for a future Linux+CUDA host, never assumed
    equivalent to the llama.cpp knobs above. See docs/batching.md."""

    max_num_seqs: int | None = None
    """Maximum concurrently scheduled sequences (`--max-num-seqs`) -- vLLM's
    direct analogue of "maximum concurrently processed sequences"."""
    max_num_batched_tokens: int | None = None
    """Maximum tokens batched together per scheduler step
    (`--max-num-batched-tokens`)."""
    enable_chunked_prefill: bool | None = None
    """Toggles chunked prefill (`--enable-chunked-prefill` /
    `--no-enable-chunked-prefill`), which changes how a long prompt is mixed
    into the continuous-batching schedule alongside other sequences' decode
    steps. None leaves vLLM's own default."""


class LlamaCppCacheConfig(BaseModel):
    """Day 12 prompt/KV-cache knobs for `llama_cpp.server`, verified this
    session against `llama_cpp.server.settings.ModelSettings` (pinned version
    0.3.2): `enabled` turns on a server-side `LlamaRAMCache`/`LlamaDiskCache`
    that, on each request, looks up the longest token prefix shared with a
    previously cached prompt+completion and reloads that KV state
    (`Llama._create_completion`'s "cache hit"/"cache miss" path in
    `llama.py`) instead of re-evaluating it -- genuine KV-cache prefix reuse,
    not a literal-string cache. There is no per-request toggle on this
    server's `/v1/chat/completions` endpoint (confirmed: `CreateChatCompletionRequest`
    has no `cache_prompt`-style field here), so enabling/disabling it is a
    whole-backend launch setting. See docs/context_length.md."""

    enabled: bool | None = None
    """None leaves llama.cpp's own default (cache disabled, `--cache` omitted)."""
    cache_type: Literal["ram", "disk"] | None = None
    """None leaves llama.cpp's own default ("ram"). Only used if enabled=True."""
    cache_size_bytes: int | None = None
    """None leaves llama.cpp's own default (2 GiB). Only used if enabled=True."""


class BackendConfig(BaseModel):
    backend_type: Literal["llama-cpp", "vllm"]
    host: str = "127.0.0.1"
    port: int = 8731
    startup_timeout_seconds: float = 60.0
    request_timeout_seconds: float = 120.0
    llama_cpp_batching: LlamaCppBatchingConfig | None = None
    vllm_batching: VLLMBatchingConfig | None = None
    llama_cpp_cache: LlamaCppCacheConfig | None = None


class HealthStatus(BaseModel):
    healthy: bool
    backend_type: str
    detail: str
    model_loaded: bool = False


class GenerationResult(BaseModel):
    text: str
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
