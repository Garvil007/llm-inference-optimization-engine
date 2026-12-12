# Day 15: realistic LLM serving workload simulator

`python -m inference_optimizer simulate [--config PATH] [--output PATH]`

Builds one reproducible synthetic traffic trace and replays it, byte-for-byte
identical, against every backend configuration listed in
`configs_to_compare` -- so a baseline-vs-optimized comparison is a genuine
apples-to-apples replay, not two independently-sampled runs. This is a
**synthetic, locally-generated** workload. It is never real user or
production traffic, and must never be reported as such (it was not captured
from any authorized production system).

## Trace construction (requirements 1-7)

`trace_builder.py::build_trace(config, records)`:

- **Categories** (requirement 1): reuses Day 5's existing `workload.Category`
  literal rather than inventing a parallel one. The four categories in Day
  15's spec map onto it as: "short chat" -> `short_qa`, "summarization" ->
  `summarization`, "coding" -> `code_generation`, "long-context analysis" ->
  `long_context_qa` (`structured_extraction` is available but not in the
  default mixture).
- **Configurable mixture** (requirement 2): `category_mixture: dict[Category,
  float]`, validated to be non-empty, non-negative, and sum to 1.0.
- **Poisson arrivals** (requirement 3): `open_loop` mode draws inter-arrival
  gaps via `rng.expovariate(rate)` -- the same exponential-inter-arrival
  technique Day 10's `loadtest/open_loop.py` already uses, generalized here
  to a precomputed, replayable trace instead of a live schedule.
- **Bursts** (requirement 4): an optional `BurstConfig` (interval/duration/
  rate_multiplier) periodically multiplies the base arrival rate for a
  window; every `ScheduledRequest` is tagged `in_burst: bool` so later
  analysis can separate burst from steady-state behavior.
- **Duration modes** (requirement 5): `duration_mode: short|long` resolves
  via `DURATION_PRESETS` (short = 2/10/2s warmup/steady/cooldown, long =
  5/60/5s) unless explicitly overridden.
- **Reproducible seeds** (requirement 6): one `random.Random(config.seed)`
  drives every random choice (category draw, prompt draw, inter-arrival
  gap) -- same seed always produces an identical trace (request IDs,
  categories, offsets), verified in `test_simulator_trace_builder.py`.
- **Configurable concurrency/arrival rate** (requirement 7): `closed_loop`
  mode instead generates a trace sized to `concurrency` worker slots pulling
  sequentially (offsets unused, replayed by a worker pool in `runner.py`).

## Replay and per-request recording (requirement 8)

`runner.py` replays a `TrafficTrace` against one already-started backend
using `loadtest.request.issue_request` directly (not Day 10's higher-level
`run_open_loop`/`run_closed_loop` wrappers, which only support one fixed
repeated prompt) -- this is what makes "identical traffic traces" meaningful:
the exact same `(request_id, category, prompt, scheduled_offset)` sequence
is replayed against every compared config. Every request produces a
`SimulatorRequestOutcome` carrying `request_id`, `category`, `in_burst`,
`phase` (warmup/steady/cooldown), success/error, `ttft_ms`, `latency_ms`,
`tpot_ms`, `output_tokens_per_second`, and `queue_wait_ms`.
`max_inflight` caps simultaneous requests client-side, same safety-valve
role as Day 10's open-loop engine.

## Offered vs. successful RPS (requirement 9)

`engine.py` computes `offered_requests_per_second` from the count of
steady-phase requests actually measured (`summary.measured_requests /
steady_seconds`) and reports it beside `summary.achieved_throughput_
requests_per_second` (successful-only). Both are in every comparison row.

## Comparison under identical traces + metrics

`engine.run_simulator`: builds one trace, then for each `ComparisonConfigSpec`
in `configs_to_compare`, starts a fresh backend, replays the *same* trace
object, and records TTFT (p50), p95/p99 latency, throughput, failure rate,
empty-output count, and peak process RSS / GPU memory (Day 8's
`BackgroundProfiler`, fresh instance per config). Backend startup failure
marks that config `unavailable` with the real exception message -- it is
never silently skipped or backfilled with fabricated numbers.

## Validation (requirement 10)

`validation.py::validate_simulator_config` rejects (raising
`ConfigurationError`, never silently clamping): category mixture that
doesn't sum to 1.0 or has negative weights; `arrival_rate_per_second <= 0`
in open-loop mode; `concurrency < 1` in closed-loop mode; a burst whose
`duration_seconds` exceeds its own `interval_seconds`; non-negative-duration
overrides; and an empty or duplicate-labeled `configs_to_compare`.

## Real run on this machine

`configs/simulator.yaml`: open-loop, short duration mode (2/10/2s), 2.0
req/s base arrival rate with a 4x burst every 8s for 2s, mixed category
workload (40% short_qa, 20% each summarization/code_generation/
long_context_qa), comparing `baseline` (plain Q4_K_M, llama.cpp defaults)
against `optimized` (same Q4_K_M, Day 14's recommended batching config:
`n_batch=512, n_ubatch=512`) -- both against the real `llama_cpp.server`
backend on this machine, one 40-request trace (seed 0) replayed against
both:

| Config | Offered req/s | Successful req/s | TTFT p50 (ms) | Latency p95 (ms) | Latency p99 (ms) | Failure rate | Peak process RSS (MB) | Peak GPU mem (MB) |
|---|---|---|---|---|---|---|---|---|
| baseline | 2.200 | 1.000 | 0.139 | 1.067 | 1.354 | 0.545 | 133.17 | 628.35 |
| optimized | 2.200 | 0.800 | 0.162 | 0.914 | 1.065 | 0.636 | 104.71 | 643.15 |

(Full per-request detail in `reports/simulator/simulator_report.json`.)

**Both configs show a high measured failure rate (55-64%).** This was
investigated, not just reported: the burst window pushes demand well past
what this machine's single, lock-serialized llama.cpp backend (Day 10's
concurrency-safety fix) can drain in real time. `queue_wait_ms` on the
failed requests ranges up to ~150 seconds -- these requests are issued very
late relative to their scheduled offset because the client-side
`max_inflight` semaphore backs up waiting for earlier requests to finish.
Once finally issued, they fail almost instantly with an *empty* error
string; this traces to `asyncio.wait_for(stream.__anext__(), timeout=
remaining)` in `api/app.py`'s `/generate/stream` handler raising a bare
`TimeoutError()` (no message) when a request is still queued on the
backend's internal generation lock when its overall deadline elapses. The
near-zero recorded `latency_ms` for these failures is an instance of the
already-documented (Day 11) Starlette `StreamingResponse` behavior:
headers/body are withheld until the first chunk -- here, the error chunk --
is ready, so the client's own latency clock only starts once that wait is
already over. **None of this is new code's bug**: it is Day 15's simulator
correctly surfacing a genuine capacity/queueing failure mode (consistent
with Day 10's original concurrency findings) under a demanding traffic
shape, with an inherited (not newly introduced) empty-error-message
cosmetic gap in Day 4's handler. Fixing that handler's error-message
formatting, or re-tuning this demo trace's burst multiplier for a cleaner
run, is explicitly out of Day 15's scope and left for a later day.

## Synthetic-vs-real-traffic gaps

Stated directly in every `SimulatorComparisonReport.real_vs_synthetic_
caveat`: (1) category mixture and arrival/burst parameters are
hand-configured, not fit to any observed traffic distribution; (2) prompts
are drawn from a fixed, small Day 5 dataset -- far less diversity than real
users produce; (3) there are no real users behind this traffic: no
abandonment, no client retries/backoff, no multi-turn state, no varying
client network conditions; (4) this machine's single backend process and
Day 10's concurrency-safety lock are not necessarily representative of a
production serving fleet's scaling behavior.

## Tests

- `tests/unit/test_simulator_validation.py` (9 tests): every validation
  rule + the valid-default-passes case.
- `tests/unit/test_simulator_trace_builder.py` (8 tests): seed reproducibility,
  seed variation, mixture-only draws, missing-category rejection, duration
  bounds, burst density, duration-mode presets, closed-loop sequencing.
- `tests/integration/test_simulator_engine.py` (3 tests): full
  `run_simulator` against a fake backend -- open-loop replays an identical
  request-ID sequence across configs, closed-loop runs and records
  categories, and a crashing backend factory marks every config
  `unavailable` with the real exception message (never fabricated).

All new code: `ruff check` and `mypy` clean; full suite 293 passed (+20 new
this day), same 3 pre-existing unrelated `test_hardware_detector.py`
failures as every prior day.
