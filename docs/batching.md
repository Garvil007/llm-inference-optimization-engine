# Day 11: Inference Batching

`python -m inference_optimizer batching-benchmark [--config configs/batching_matrix.yaml] [--reports-dir reports/batching]`

For each configured batching configuration, this starts one backend
instance, measures **low-concurrency latency** directly against it
(`backend.generate_stream()`, no HTTP layer), then measures **saturated
throughput** with a real HTTP concurrency sweep (reusing Day 10's
`loadtest.run_closed_loop` against the actual Day 4 API, driven in-process
over an ASGI transport so no extra port is bound), validates that the
configured parameters actually reached the server, and writes a comparison
table, a Markdown findings document, and a throughput-vs-p95-latency
tradeoff plot.

Module: `src/inference_optimizer/batching/` (`config.py`, `models.py`,
`validation.py`, `runner.py`, `comparison.py`, `findings.py`, `plots.py`,
`persistence.py`). Batching knobs live on `BackendConfig` in
`backends/models.py` (`LlamaCppBatchingConfig`, `VLLMBatchingConfig`) and are
wired into each backend's launch command in `llama_cpp_backend.py`/
`vllm_backend.py`.

## What's actually configurable, per backend (verified this session)

**llama.cpp** (`llama_cpp_python` 0.3.2, pinned — see CLAUDE.md): inspecting
`llama_cpp.server.settings.ModelSettings`'s field signature directly in this
environment shows it accepts `n_batch` (logical prompt-processing batch
size), `n_ubatch` (physical micro-batch size), and `n_threads_batch` (CPU
threads for batch processing) — and **nothing else batching-related**. It
has **no `n_parallel`/slots setting and no continuous-batching toggle at
all**. True multi-sequence continuous batching is not exposed by this server
build, and would be moot here regardless: `LlamaCppBackend.generate_stream`
already serializes every request through an `asyncio.Lock` (the Day 10 fix
for the shared-context corruption bug — see `docs/load_testing.md`), so
"maximum concurrently processed sequences" is effectively fixed at 1
independent of any config this day could add. Confirmed by starting a real
`llama_cpp.server` with `--n_batch 128 --n_ubatch 64`: it logs
`llama_new_context_with_model: n_batch       = 128` and
`... n_ubatch      = 64` at startup. The same server, started with
`--n_threads 3 --n_threads_batch 5`, printed **no** thread-count
confirmation line at all — `n_threads_batch` is passed through but cannot be
confirmed from server output on this build (see `validation.py`).

**vLLM**: `max_num_seqs` (max concurrently scheduled sequences),
`max_num_batched_tokens` (max tokens batched per scheduler step), and
`enable_chunked_prefill` (toggle) genuinely control continuous batching and
scheduling. Wired into `vllm_backend.py`'s launch command but **untestable
on this machine** — no Linux+CUDA host (same gate as every prior day, see
CLAUDE.md). Every vLLM experiment in the matrix reports `status:
"unavailable"` with the real exception message, never a fabricated number.

**These two sets of parameters are never treated as equivalent.** GGUF
block-processing batch sizes and vLLM's continuous-batching scheduler
parameters are different mechanisms on different runtimes; a comparison
spanning both backends is not attempted.

## The two measurement phases

1. **Low-concurrency latency**: `backend.generate_stream()` driven
   sequentially against a small sample of the Day 5 workload dataset
   (`workload_path`), with warmup requests excluded. No HTTP/SSE layer.
2. **Saturated throughput**: a closed-loop concurrency sweep
   (`concurrency_levels`) over a fixed short prompt, against the real
   FastAPI app (`api.app.create_app`) wrapping the *same already-running*
   backend instance, driven through `httpx.ASGITransport` (no extra port,
   same request path a real `serve` deployment would use). The API's own
   admission-control `concurrency_limit` is raised above every swept level
   so it never masks the backend's own scheduling/queueing behavior.

A backend that fails to start (missing model, OOM, unsupported hardware)
never reaches either phase — the experiment is `"unavailable"` with the real
exception message. A backend that completes phase 1 but fails phase 2 (e.g.
an OOM that only manifests under concurrent load) keeps the low-concurrency
result and records `saturation_unavailable_reason` separately rather than
discarding what was already measured.

## Known measurement limitation (discovered this session)

**The saturation phase's `ttft_ms`/`latency_ms` are systematically
underestimated and should not be read as real latency numbers.** Traced by
hand against one real request: `/generate/stream` is a Starlette
`StreamingResponse`, which withholds HTTP headers until its body generator
produces its first chunk. `httpx`'s `async with client.stream(...)` blocks
for the *entire* time-to-first-token before that context manager even
returns — but `_consume_sse_stream` (`benchmark/client.py`, reused by every
saturation request via `loadtest/request.py`) starts its own `start_perf`
clock sample only *after* that point, so the dominant real cost (actual
generation time) happens entirely before either clock starts ticking. This
is a pre-existing gap in Day 4/10's shared SSE-timing code, not introduced
by this day's work, and fixing it is out of this day's scope.
`achieved_throughput_requests_per_second` is **not** affected (it's a
request count over wall-clock `steady_seconds`, not these clock samples) and
is reliable. The low-concurrency phase's TTFT/latency are **not** affected
either (no HTTP/SSE layer at all) and are the trustworthy latency numbers
for this day — see the real run's low-concurrency table in
`reports/batching/findings.md`. Every generated findings document repeats
this caveat next to the affected numbers.

## Best-config selection

`batching/findings.py::select_best_config` picks the max-throughput
`(experiment, concurrency)` pair among rows with zero request failures and
p95 latency at or below the configured `p95_latency_constraint_ms` — nothing
relaxed to manufacture an answer; `None` if no row qualifies. The result is
explicitly scoped ("observed on this machine only, with this model, this
workload sample, and this concurrency sweep") and never presented as a
general recommendation for other hardware or workloads, per the brief. Given
the measurement limitation above, read the selection as directional only
until the SSE-timing gap is fixed.

## A real run on this machine

`configs/batching_matrix.yaml` sweeps `n_batch`/`n_ubatch` at 128/64
("small"), 512/512 (llama.cpp default), and 1024/1024 ("large"), plus one
vLLM entry kept for interface completeness. Real measured low-concurrency
latency (no HTTP layer, this machine, Qwen2.5-0.5B-Instruct Q4_K_M,
`max_tokens=16`): TTFT p50 ranged ~910-1110 ms and TPOT p50 ~27-71 ms across
the three llama.cpp configs, with no clear monotonic trend distinguishing
them at this sample size — see `reports/batching/findings.md` for the exact
numbers from the latest run and `results/batching/batching_matrix_report.json`
for the full raw report. The vLLM entry reported `unavailable` as expected.
