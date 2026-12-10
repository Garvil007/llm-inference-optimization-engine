# Day 12: Context Length and KV-Cache Findings

Run started at: 2026-12-10T04:46:45.708844+00:00

## Scaling table (TTFT/TPOT/latency/throughput/memory vs. input length)

| Experiment | Input target | Measured input tokens | TTFT p50 (ms) | TPOT p50 (ms) | Est. prefill (ms) | Est. decode total (ms) | Decode fraction | Latency p50 (ms) | Failure rate | Throughput @ concurrency (req/s) | Peak RSS (MB) | Peak GPU mem (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_128 | 128 | 127 | 129.08 | 32.27 | 129.08 | 1516.50 | 0.922 | 636.33 | 0.000 | 1.000 | 129.01 | 489.33 |
| ctx_512 | 512 | 507 | 147.23 | 48.28 | 147.23 | 2269.17 | 0.939 | 688.17 | 0.000 | 1.000 | 194.39 | 557.09 |
| ctx_1024 | 1024 | 1023 | 186.55 | 48.00 | 186.55 | 2256.10 | 0.924 | 1999.78 | 0.000 | 0.500 | 197.15 | 476.61 |
| cache_disabled_repeated | 1024 | 1023 | 103.10 | 65.80 | 103.10 | 3092.68 | 0.968 | 501.83 | 0.000 | 2.500 | 186.27 | 774.72 |
| cache_enabled_repeated | 1024 | 1023 | 75.08 | 98.84 | 75.08 | 4645.36 | 0.984 | 689.50 | 0.000 | 1.500 | 194.53 | 774.33 |
| cache_disabled_unique | 1024 | 1023 | 173.00 | 41.15 | 173.00 | 1934.01 | 0.918 | 1796.26 | 0.000 | 0.500 | 168.98 | 772.69 |
| cache_enabled_shared_prefix | 1024 | 1015 | 266.12 | 63.77 | 266.12 | 2997.08 | 0.918 | 1309.43 | 0.000 | 0.500 | 169.04 | 730.81 |
| cache_small_capacity_shared_prefix | 1024 | 1015 | 312.35 | 68.26 | 312.35 | 3208.06 | 0.911 | 1415.14 | 0.000 | 1.000 | 158.43 | 756.90 |
| ctx_2048 | 1968 | 1967 | 192.57 | 51.80 | 192.57 | 2434.61 | 0.927 | 1062.17 | 0.000 | 0.500 | 199.50 | 474.45 |
| ctx_4096 | 4096 | 4095 | 282.05 | 63.01 | 282.05 | 2961.62 | 0.913 | 1152.16 | 0.000 | 0.500 | 202.23 | 715.19 |


## Prefill vs. decode: which dominates at larger contexts

`estimated_prefill_ms` is TTFT p50 (time to first token: dominated by prompt processing plus one decode step). `estimated_decode_total_ms` is TPOT p50 * (output_target_tokens - 1) (the remaining decode steps). This is an estimate built from already-measured TTFT/TPOT, not a profiler-measured phase-level split inside llama.cpp -- see comparison.py's docstring.

At input_length_target=128 (127 measured tokens), the estimated decode fraction was 0.922 (prefill~=129.08 ms, decode~=1516.50 ms).
At input_length_target=4096 (4095 measured tokens), it was 0.913 (prefill~=282.05 ms, decode~=2961.62 ms).
So on this run, decode time's share of total sequential latency fell as input length grew from 128 to 4096 tokens -- consistent with prefill cost scaling with input length while decode cost stays tied to the fixed output_target_tokens, so prefill's share of total latency should grow as the prompt gets longer (and vice versa if decode fraction instead grew).

## KV-cache / prefix-reuse findings

Each row below compares one experiment against the `compare_against` baseline named in its config, at the *same* input_length_target, so the only thing that differs is the cache setting or prompt_mode -- never a length effect. `experiment_prompt_mode`/`baseline_prompt_mode` show whether the comparison is `repeated_identical` (same literal text, isolates "does caching help" from "is the text the same") or `shared_prefix_unique_suffix` vs. `unique_per_request` (never byte-identical prompts, isolates genuine prefix-level KV-cache reuse from any literal-text effect).

| Experiment (mode) | Baseline (mode) | Experiment TTFT mean (ms) | Baseline TTFT mean (ms) | Speedup | Within-experiment first-vs-rest |
|---|---|---|---|---|---|
| cache_enabled_repeated (repeated_identical) | cache_disabled_repeated (repeated_identical) | 81.22 | 98.62 | 1.214x | First measured request TTFT=75.1 ms vs. mean of remaining 2 request(s)=84.3 ms. |
| cache_enabled_shared_prefix (shared_prefix_unique_suffix) | cache_disabled_unique (unique_per_request) | 209.49 | 140.03 | 0.668x | First measured request TTFT=73.2 ms vs. mean of remaining 2 request(s)=277.6 ms. |
| cache_small_capacity_shared_prefix (shared_prefix_unique_suffix) | cache_enabled_shared_prefix (shared_prefix_unique_suffix) | 241.19 | 209.49 | 0.869x | First measured request TTFT=88.2 ms vs. mean of remaining 2 request(s)=317.7 ms. |


## Unsupported / failed experiments

- None: every configured experiment completed.

## Known measurement limitations

- **Throughput-phase TTFT/latency are a known underestimate**, same root cause as Day 11's batching module: `/generate/stream` is a Starlette `StreamingResponse` that withholds HTTP headers until its first body chunk, so `benchmark/client.py`'s `_consume_sse_stream` (reused by `loadtest/request.py`) starts its clock after the real wait already happened. `achieved_throughput_requests_per_second` is unaffected (a request count over wall-clock `steady_seconds`); the sequential phase's TTFT/TPOT/latency are also unaffected (no HTTP/SSE layer -- `backend.generate_stream()` is driven directly).
- **Peak GPU memory is device-wide**, not this process's own allocation (Day 8's limitation, unchanged here) -- see docs/profiling.md.
- **The prefill/decode split is an estimate**, not a measured phase boundary -- see the section above.
- **The llama.cpp prompt/KV cache (`LlamaRAMCache`/`LlamaDiskCache`) caches an entire evaluated prompt+completion keyed by its longest shared token prefix** (verified this session via `llama_cpp/llama.py`'s `_create_completion`), and is a whole-backend launch setting on this server build -- there is no per-request `cache_prompt` toggle on `/v1/chat/completions` here, so on/off comparisons in this matrix are between two separate backend launches, not two requests to the same one.
