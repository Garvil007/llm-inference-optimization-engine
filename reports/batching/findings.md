# Day 11: Inference Batching Findings

Run started at: 2026-12-09T04:01:12.577661+00:00
p95 latency constraint used for best-config selection: 5000 ms

## Low-concurrency latency (direct, no HTTP layer -- concurrency = 1)

Measured by driving `backend.generate_stream()` directly, with no HTTP/SSE layer in between -- unaffected by the saturation-phase measurement limitation documented below.

| Experiment | Params | TTFT p50 (ms) | TPOT p50 (ms) | Latency p95 (ms) | Failure rate | Peak RSS (MB) | Peak GPU mem (MB) |
|---|---|---|---|---|---|---|---|
| llama_cpp_default | n_batch=512,n_ubatch=512,n_threads_batch=None | 913.75 | 37.20 | 13302.04 | 0.000 | 129.99 | 484.20 |
| llama_cpp_small_batch | n_batch=128,n_ubatch=64,n_threads_batch=None | 1054.59 | 27.30 | 15740.02 | 0.000 | 196.15 | 477.78 |
| llama_cpp_large_batch | n_batch=1024,n_ubatch=1024,n_threads_batch=None | 1108.74 | 71.27 | 16890.14 | 0.000 | 196.45 | 595.81 |


## Comparison table (saturation phase: HTTP concurrency sweep)

Every row is a real measured result from a completed saturation sweep on this machine (see `results/batching/<experiment_id>_*` resource profile artifacts for the raw samples).

| Experiment | Backend | Params | Concurrency | Throughput (req/s) | p95 Latency (ms) | TTFT p50 (ms) | TPOT p50 (ms) | Failure rate | Empty outputs | Meets constraint | Peak RSS (MB) | Peak GPU mem (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama_cpp_default | llama-cpp | n_batch=512,n_ubatch=512,n_threads_batch=None | 1 | 3.333 | 0.21 | 0.14 | 0.01 | 0.000 | 0 | True | 129.99 | 484.20 |
| llama_cpp_default | llama-cpp | n_batch=512,n_ubatch=512,n_threads_batch=None | 2 | 2.333 | 0.34 | 0.18 | 0.01 | 0.000 | 0 | True | 129.99 | 484.20 |
| llama_cpp_default | llama-cpp | n_batch=512,n_ubatch=512,n_threads_batch=None | 4 | 3.000 | 0.24 | 0.13 | 0.01 | 0.000 | 0 | True | 129.99 | 484.20 |
| llama_cpp_default | llama-cpp | n_batch=512,n_ubatch=512,n_threads_batch=None | 8 | 3.000 | 0.21 | 0.15 | 0.01 | 0.000 | 0 | True | 129.99 | 484.20 |
| llama_cpp_small_batch | llama-cpp | n_batch=128,n_ubatch=64,n_threads_batch=None | 1 | 2.667 | 0.29 | 0.19 | 0.01 | 0.000 | 0 | True | 196.15 | 477.78 |
| llama_cpp_small_batch | llama-cpp | n_batch=128,n_ubatch=64,n_threads_batch=None | 2 | 2.667 | 0.59 | 0.21 | 0.01 | 0.000 | 0 | True | 196.15 | 477.78 |
| llama_cpp_small_batch | llama-cpp | n_batch=128,n_ubatch=64,n_threads_batch=None | 4 | 3.667 | 0.42 | 0.16 | 0.01 | 0.000 | 0 | True | 196.15 | 477.78 |
| llama_cpp_small_batch | llama-cpp | n_batch=128,n_ubatch=64,n_threads_batch=None | 8 | 4.000 | 0.37 | 0.17 | 0.01 | 0.000 | 0 | True | 196.15 | 477.78 |
| llama_cpp_large_batch | llama-cpp | n_batch=1024,n_ubatch=1024,n_threads_batch=None | 1 | 2.000 | 0.22 | 0.16 | 0.01 | 0.000 | 0 | True | 196.45 | 595.81 |
| llama_cpp_large_batch | llama-cpp | n_batch=1024,n_ubatch=1024,n_threads_batch=None | 2 | 2.000 | 0.24 | 0.15 | 0.01 | 0.000 | 0 | True | 196.45 | 595.81 |
| llama_cpp_large_batch | llama-cpp | n_batch=1024,n_ubatch=1024,n_threads_batch=None | 4 | 1.667 | 0.24 | 0.15 | 0.01 | 0.000 | 0 | True | 196.45 | 595.81 |
| llama_cpp_large_batch | llama-cpp | n_batch=1024,n_ubatch=1024,n_threads_batch=None | 8 | 1.667 | 0.22 | 0.15 | 0.01 | 0.000 | 0 | True | 196.45 | 595.81 |

## Validation (configured params vs. what the server actually logged)

- **llama_cpp_default**: Confirmed from server startup log: n_batch=512 (expected 512, match), n_ubatch=512 (expected 512, match)
- **llama_cpp_small_batch**: Confirmed from server startup log: n_batch=128 (expected 128, match), n_ubatch=64 (expected 64, match)
- **llama_cpp_large_batch**: Confirmed from server startup log: n_batch=1024 (expected 1024, match), n_ubatch=1024 (expected 1024, match)

## Best observed configuration

**llama_cpp_small_batch** at concurrency **8** (n_batch=128,n_ubatch=64,n_threads_batch=None).

Highest achieved_throughput_requests_per_second (4.000 req/s) among rows with zero request failures and p95 latency <= 5000 ms (observed p95: 0.4 ms).

**Scope:** Observed on this machine only (see hardware-info / CLAUDE.md's ground-truth section) with this model, this workload sample, and this concurrency sweep. Not a general claim about this batching configuration on other hardware, other model sizes, or other workloads -- re-run this matrix to check any of those before relying on this result elsewhere.

## Unsupported / failed experiments

- vllm_default_scheduling (vllm): vLLM has no official Windows build; it requires Linux (native or WSL2) with a CUDA GPU. Alternative: use the llama-cpp backend (CPU-capable), or run this under WSL2 with the `gpu` extra installed (`pip install -e '.[gpu]'`).

## Known measurement limitation: saturation-phase TTFT/p95 latency are underestimated

Discovered this session by tracing one real request's SSE timing directly: `/generate/stream` is a Starlette `StreamingResponse`, which does not send HTTP headers until its body generator produces its first chunk. `httpx`'s `async with client.stream(...)` therefore blocks for the *entire* time-to-first-token before the context manager even returns -- but `_consume_sse_stream` (`benchmark/client.py`, reused by `loadtest/request.py` for every saturation request) starts its own `start_perf` clock sample only *after* that point. The real wait -- the dominant cost -- happens entirely before either clock in the SSE-consumption path starts ticking, so `ttft_ms` and `latency_ms` on every saturation-phase `RequestOutcome` measure only the (near-instantaneous, already-generated) time to relay an already-complete response, not real generation time. This is a pre-existing gap in Day 10's `loadtest`/Day 4's `benchmark.client` SSE timing code, not introduced by this day's batching work, and out of this day's scope to fix. **achieved_throughput_requests_per_second is unaffected** (computed from a count of completed requests over wall-clock `steady_seconds`, not from these clock samples) and is reliable. The low-concurrency phase's TTFT/latency are also unaffected -- it drives `backend.generate_stream()` directly with no HTTP/SSE layer at all. **Treat `latency_ms_p95`/`ttft_ms_p50` in the comparison table above as a known underestimate, and `meets_latency_constraint` accordingly as unreliable** until this is fixed; the best-config finding below is reported as the matrix computed it, not suppressed, but should be read with this caveat in mind.

## Why llama.cpp and vLLM batching parameters are not compared directly

llama_cpp.server (pinned 0.3.2, verified this session via `llama_cpp.server.settings.ModelSettings`'s field signature) exposes `n_batch`/`n_ubatch`/`n_threads_batch` -- prompt-processing batch sizes and thread count -- but has no `n_parallel`/slots setting and no continuous-batching toggle at all. True multi-sequence continuous batching is not available on this backend build, and is moot regardless because LlamaCppBackend already serializes every request through an asyncio.Lock (the Day 10 correctness fix for the shared-context corruption bug). vLLM's `max_num_seqs`/`max_num_batched_tokens`/`enable_chunked_prefill` genuinely control continuous batching and scheduling, but vLLM cannot run on this Windows machine at all (no Linux+CUDA host) -- its experiments are recorded unavailable, not fabricated. A result from one backend is never presented as equivalent to the other.
