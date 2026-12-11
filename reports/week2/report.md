# Week 2 performance report (Days 8-14)

Hardware: Windows 11, AMD64, 16 logical cores, ~16.5 GB RAM, NVIDIA RTX 3050
Laptop (4096 MiB VRAM, CUDA 12.7, compute 8.6) -- see CLAUDE.md's "Hardware
ground truth". Model: Qwen2.5-0.5B-Instruct GGUF, llama.cpp backend
(`llama_cpp.server` 0.3.2). vLLM remains an untestable hardware-gated
scaffold on this machine throughout the week (no Linux+CUDA host). All
numbers below are measured, pulled directly from this repository's own
`results/`/`reports/` artifacts (CSV/JSON) -- none are estimated or
fabricated. Where a metric could not be measured, that is stated rather than
guessed.

## Day 8: background resource profiler

Added `profiler/`: a daemon-thread CPU/RAM/process/GPU sampler wired into
every `baseline` run, persisted as CSV/Parquet + a Plotly time-series plot.
GPU metrics are device-wide (pynvml), not process-attributed; process
metrics are the orchestrator's own process, not the llama.cpp subprocess it
spawns. This profiler is the data source every later day's "peak memory"
numbers (including Day 14's optimizer constraints) draw from.

## Day 9: quantization comparison (Q4_K_M vs Q8_0)

| precision | peak_process_rss_mb | peak_gpu_memory_used_mb | ttft_p50_ms | latency_p95_ms | throughput_p50_tps |
|---|---|---|---|---|---|
| Q4_K_M | 122.37 | 364.92 | 616.0 | 6311.5 | 17.63 |
| Q8_0 | 187.72 | 364.92 | 676.8 | 8094.0 | 15.00 |

Only llama.cpp GGUF Q4_K_M/Q8_0 actually completed; vLLM's three configured
precisions all came back `unavailable` (same hardware gate as every prior
day, not three separate failures). Q4_K_M used less process RSS and had
both lower TTFT and higher p50 throughput than Q8_0 on this CPU-only
deployment -- consistent with Q4_K_M being the lighter-weight quantization.

## Day 10: concurrent load testing + a real concurrency-safety bug

The first full concurrency sweep found empty completions (175/175 at
concurrency 4) and HTTP 500s under concurrent load against the single
`llama_cpp.server` instance -- a genuine backend concurrency-safety bug, not
a performance effect. Fixed same-day: `LlamaCppBackend.generate_stream` now
serializes every request through an `asyncio.Lock`. A re-run of the full
`[1,2,4,8,16,32]` concurrency matrix against the fixed backend showed zero
empty-output responses at every level. This lock is the reason every later
day's saturation/queueing numbers (batching, context-length, the
optimizer's closed-loop measurement) show flat throughput under load --
documented, not silently hidden, in `RunSummary.empty_output_responses`.

## Day 11: batching configuration comparison

| batching config | concurrency | achieved_throughput_req_s | peak_process_rss_mb | peak_gpu_memory_used_mb |
|---|---|---|---|---|
| default (512/512) | 1 | 3.33 | 129.99 | 484.2 |
| default (512/512) | 8 | 3.00 | 129.99 | 484.2 |
| small_batch (128/64) | 1 | 2.67 | 196.15 | 477.78 |
| small_batch (128/64) | 8 | 4.00 | 196.15 | 477.78 |
| large_batch (1024/1024) | 1 | 2.00 | 196.45 | 595.81 |
| large_batch (1024/1024) | 8 | 1.67 | 196.45 | 595.81 |

`llama_cpp.server` 0.3.2 has no parallel-slot/continuous-batching setting at
all, and Day 10's lock already serializes every request -- so these
differences come entirely from `n_batch`/`n_ubatch`'s effect on single-
request prompt processing, not real concurrent batching. A pre-existing
Day 4/10 measurement gap was found and documented, not fixed, this day:
Starlette's `StreamingResponse` withholds HTTP headers until the first body
chunk, so `latency_ms`/`ttft_ms` under saturation measure mostly post-TTFT
relay, explaining why the `latency_ms_p95` figures above (and every later
day's, including Day 14's) are sub-millisecond rather than full generation
time.

## Day 12: context-length / KV-cache scaling

| experiment | input tokens | decode_fraction | sequential_latency_p50_ms |
|---|---|---|---|
| ctx_128 | 127 | 0.922 | 636.3 |
| ctx_512 | 507 | 0.939 | 688.2 |
| ctx_1024 | 1023 | 0.924 | 1999.8 |
| ctx_2048 (1968 target) | 1967 | 0.927 | 1062.2 |
| ctx_4096 | 4095 | 0.913 | 1152.2 |

Decode dominated sequential latency (91-94%) at every tested input length,
even at 4096 input tokens, on this CPU-only 0.5B deployment. KV-cache reuse
helped (TTFT 103.1ms -> 75.1ms, a 1.37x speedup) only for byte-identical
repeated prompts, but *hurt* (TTFT 173.0ms -> 266.1ms) for shared-prefix/
distinct-suffix prompts -- traced to this server's cache saving the entire
post-generation KV state on every request, not just the shared prefix.

## Day 13: automated bottleneck diagnosis

The rule-based diagnostic engine (`diagnose`), run against every artifact
above, independently re-derived these same findings without being told
them: decode-heavy (strong, all 10 Day 12 runs), CPU-bound (moderate, 23
runs), excessive queueing / low batching efficiency / throughput saturation
(all strong, from the Day 10/11 concurrency sweeps), no memory/GPU-compute
pressure detected, and `network_client_overhead` always `inconclusive` by
design (no real network hop exists in this project's in-process ASGI test
harness to measure).

## Day 14: automated configuration optimizer

The grid-search optimizer (`optimize`) measured 8 real candidates (2
quantization x 2 batching x 1 cache x 1 context x 2 concurrency, grouped
into 4 backend starts, 2 repeats each) against
`configs/optimizer_search.yaml`:

- All 8 completed; all 8 satisfied the configured constraints
  (`max_p95_latency_ms=8000`, `max_failure_rate=0.1`).
- **Recommended**: `q4_k_m__batch_default__cache_off__ctx_128__c2` (Q4_K_M,
  default batching, concurrency 2) at **32.0 successful output tokens/sec**
  -- the highest among the 8 measured, and the only basis for calling it
  "best observed" (never "optimal" beyond this tested space, per the Day 14
  brief).
- Pareto frontier: 3 of the 8 candidates; the rest were dominated on every
  axis (throughput, p95 latency, peak memory) by one of those 3.
- Full detail, every candidate's metrics, and the measurement-layer caveat
  these numbers inherit from Day 10/11/12: see `docs/optimizer.md`.

## Week 2 takeaways

1. The single biggest throughput lever found all week was fixing the Day 10
   concurrency bug -- every later day's numbers (batching, context-length,
   the optimizer) depend on that fix being in place.
2. This 0.5B CPU-only deployment is consistently decode-bound and
   CPU-bound, never memory- or GPU-compute-bound -- confirmed independently
   by both the diagnostic engine (Day 13) and the optimizer's own
   constraint checks (Day 14) finding no peak-memory constraint ever binds.
3. `llama_cpp.server` 0.3.2's batching knobs (`n_batch`/`n_ubatch`) and
   prompt cache are real levers, but their effect is on single-request
   prompt processing and prefix reuse, not true concurrent batching (which
   this server build does not support at all).
4. Every number in this report, and the ones automatically re-derived by
   Day 13/14's own engines, carries the same inherited measurement-layer
   caveat: `latency_ms`/`ttft_ms` under load mostly captures post-TTFT
   relay time due to `StreamingResponse`'s header-withholding behavior
   (found Day 11, never silently hidden since).
