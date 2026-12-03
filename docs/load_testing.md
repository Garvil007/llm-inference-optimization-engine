# Day 10: Concurrent load-testing engine

A load-testing engine (`inference_optimizer.loadtest`) that drives the Day 4
HTTP API with `asyncio` + `httpx`: closed-loop concurrency sweeps and
open-loop arrival-rate sweeps, with hardware-aware clamping, warmup/steady/
cooldown phases, per-request TTFT/TPOT/latency/status capture, and a
throughput-vs-p95-latency saturation finding. See
reports/load_test/findings.md for this machine's real results -- read the
warning in that document before trusting any throughput number from it.

## What each piece does

- **Closed-loop** (`loadtest/closed_loop.py::run_closed_loop`): a fixed
  number of persistent clients, each immediately re-issuing its next request
  as soon as the previous one completes, so measured concurrency stays
  pinned at the configured level throughout the run. All clients start
  together via an `asyncio.Barrier` (requirement 5's controlled start).
- **Open-loop** (`loadtest/open_loop.py::run_open_loop`): requests scheduled
  at a fixed arrival rate (Poisson process -- exponential inter-arrival
  times), independent of whether earlier requests have completed. An
  optional `max_inflight` cap records `queue_wait_ms` when an arrival has to
  wait for a slot.
- **Hardware-aware limits** (`loadtest/hardware_limits.py`): clamps the
  configured `concurrency_levels` to at most `2x logical_cores`, since this
  CPU-only backend has no more real parallelism available to it than that;
  anything skipped is recorded with its real reason, never silently dropped.
- **Shared request issuer** (`loadtest/request.py::issue_request`): reuses
  `benchmark/client.py`'s SSE-parsing core (same three-clock-sample
  measurement as Day 4) and adds status-code capture, phase tagging, and
  queue-wait recording. No retries -- a failed request is recorded and
  returned immediately (requirement 8).
- **Comparison/saturation** (`loadtest/comparison.py`): builds the
  throughput-vs-p95-latency table and flags the first concurrency
  transition where p95 latency grows >= 1.5x while throughput gains < 10%
  as the saturation point; if no such transition exists, says so rather than
  guessing.
- **Findings** (`loadtest/findings.py`): the technical findings document --
  tables, saturation verdict, hardware-skip notes, and the server-batching
  vs. client-concurrency vs. arrival-rate explanation (also below).

## Running it

```bash
# Start the real API server (separate terminal):
python -m inference_optimizer serve --port 8742

# Run the load test against it:
pip install -e ".[report]"   # matplotlib, for the comparison plots
python -m inference_optimizer load-test \
  --config configs/load_test.yaml --base-url http://127.0.0.1:8742 \
  --reports-dir reports/load_test
```

Writes raw per-request outcomes (`results/load_test/load_test_outcomes.jsonl`)
and the full report (`results/load_test/load_test_report.json`), plus
`reports/load_test/{findings.md, throughput_vs_latency_p95.png,
arrival_rate_vs_latency_p95.png}`.

`configs/load_test.yaml` deliberately uses a small matrix
(`concurrency_levels: [1, 2, 4]`, short phase durations) for feasibility on
this machine -- the engine itself supports the full brief-specified set
`[1, 2, 4, 8, 16, 32]` and is exercised at that range in
`tests/unit/test_loadtest_*.py` against a fake HTTP server (the real
`api/app.py` FastAPI app over an `httpx.ASGITransport`, with a controllable
fake `InferenceBackend` swapped in -- no real subprocess or socket, same
pattern as `tests/unit/test_api.py`).

## Real run on this machine -- and the bug it found

A real run against the live llama.cpp-backed API (model: Qwen2.5-0.5B-
Instruct Q4_K_M, `max_tokens: 16`, 2s warmup / 6s steady / 1s cooldown)
surfaced something more important than a performance number:

| Concurrency | Achieved throughput (req/s) | p95 latency (ms) | Empty-output responses |
|---|---|---|---|
| 1 | 4.33 | 390.0 | 0/26 |
| 2 | 16.50 | 127.9 | 13/99 |
| 4 | 29.17 | 122.0 | **175/175** |

At concurrency 4, **every single "successful" (HTTP 200) request returned
zero generated tokens.** This was confirmed by direct reproduction outside
the load-testing engine entirely: sending 4 genuinely concurrent requests to
this project's llama.cpp backend with a bare `httpx`/`asyncio.gather` script
produced one HTTP 500 Internal Server Error and the remaining three hung
past a 30s timeout.

**This is a backend concurrency-safety bug, not a performance effect.** The
single `llama_cpp.server` instance behind this project's `llama-cpp`
backend is not safe to drive with genuinely parallel requests -- it either
corrupts its shared context into an empty completion or fails outright. The
"throughput" figures in the table above are measuring how fast the backend
returns *responses*, which under concurrency are increasingly empty, not
how fast it generates *tokens*. `empty_output_responses` (added to
`RunSummary` specifically because of this finding, derived from the
existing `output_tokens_per_second == 0.0` signal -- no new raw field was
invented for it) is the only trustworthy guard against this; reading
`achieved_throughput_requests_per_second` without it would silently claim
a 6.7x throughput improvement that is almost entirely fabricated empty
responses.

Consequences for every other number in this run:

- The concurrency=1 row (0 empty outputs) is the only one whose numbers can
  be trusted as real generation performance.
- The saturation algorithm (`detect_saturation`) found **no saturation** in
  this data -- correctly, by its own stated latency/throughput-growth
  methodology -- but that conclusion is itself undermined by the empty-output
  bug: a system returning empty completions "faster" is not actually scaling,
  it is failing faster. No saturation conclusion from this run should be
  trusted above concurrency 1.
- The open-loop runs (rates 1.0, 2.0 req/s) show 0 empty outputs, because
  their *achieved* concurrency stayed low enough (queue_wait near zero,
  achieved rate ~= target rate) to avoid tripping the same bug -- consistent
  with it being a true-parallelism issue, not a rate issue.

## Server batching, client concurrency, and arrival rate

- **Client concurrency** is how many requests the *client* keeps
  simultaneously in flight. It says nothing about what the server does with
  them.
- **Server batching** is a server-side technique (e.g. vLLM/TGI continuous
  batching) that shares backend compute across multiple in-flight requests.
  This project's API (`api/concurrency.py`) does **not** batch -- it is a
  hard admission limiter (`ConcurrencyLimiter`) that either lets a request
  through or rejects it with 429; the backend behind it serves whatever gets
  through on its own terms, which on this machine means genuinely parallel
  llama.cpp requests, with the correctness consequences documented above.
- **Arrival rate** is how fast new requests show up, independent of how many
  are still being served. A closed-loop test at concurrency N self-limits its
  own request rate to whatever N clients can sustain; an open-loop test at a
  fixed rate keeps sending regardless, which is what real, independent
  client traffic actually does to a production server.

## Measurement limitations

1. **The empty-output/backend-crash bug above is the headline limitation of
   this entire run** -- any number from concurrency >= 2 on this backend
   should be read with that in mind.
2. **`VLLMBackend` is not exercised here at all** (same Windows/no-CUDA-host
   gap as every prior day) -- this engine's HTTP-layer design is backend-
   agnostic (it only talks to `/generate/stream`), but no vLLM comparison
   data exists on this machine.
3. **A single machine, single model, single run.** These numbers describe
   this dev laptop's llama.cpp backend at one point in time.
4. **The server's `concurrency_limit` was raised to 8** for this run via
   `INFERENCE_OPTIMIZER_API_CONCURRENCY_LIMIT=8` (default is 4) specifically
   so concurrency levels up to 4 could reach the backend at all without
   being 429-rejected by the admission limiter itself -- a real, recorded
   run condition, not a hidden default.
5. **No optimizations were implemented or attempted this day** -- Day 10 is
   measurement/diagnosis only. Fixing the concurrency bug (e.g. serializing
   access to the single llama.cpp context, or running multiple model
   instances) is future work, not attempted here.
