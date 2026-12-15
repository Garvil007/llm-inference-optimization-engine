# Day 18: Reliability and Fault-Injection Testing

Scope: test the inference service (Day 4's FastAPI app) under the ten
failure conditions in the Day 18 brief, add configurable admission control
and bounded request queues, and measure rejection rate / error types /
recovery behavior / latency degradation -- without fabricating numbers and
without intentionally exhausting this host.

## What changed in the service itself

1. **Bounded-queue admission control** (`api/concurrency.py`,
   `ApiSettings.admission_mode`/`max_queue_size`/`max_queue_wait_seconds`).
   Day 10 already had a hard reject-immediately admission limiter
   (`ConcurrencyLimiter`). Day 18 adds a second mode, `"queue"`: up to
   `max_queue_size` over-limit requests may wait for a free slot, each
   bounded by `max_queue_wait_seconds`; a request that arrives when both the
   concurrency limit *and* the queue are full is still rejected immediately.
   Queueing is always bounded -- there is no unbounded-queue option, since
   that would let latency grow without limit under sustained overload.
2. **Context-limit guard** (`api/app.py::_context_limit_violation`). Before
   either `/generate` or `/generate/stream` reaches the backend, the prompt's
   token count is estimated with a documented heuristic (~4 chars/token,
   English) and compared against the model's `context_limit` minus the
   requested `max_tokens`. Over the limit: `422 context_limit_exceeded`,
   with the estimate and the heuristic spelled out in the error detail. This
   is deliberately labeled an estimate, never presented as an exact
   tokenizer count (project rule: measured vs. estimated vs. unavailable,
   always distinguished).
3. **Memory-pressure guard** (`api/memory_guard.py`,
   `ApiSettings.min_available_memory_mb`). Opt-in (disabled at `0`, the
   default): when enabled, every request checks real system-wide available
   memory (`psutil.virtual_memory().available`) before admission and is
   rejected with `503 insufficient_memory` if it is below the configured
   floor. This is a coarse, system-wide guard -- it does not know the
   backend's actual per-request allocation, so it can reduce exposure to an
   OOM but cannot guarantee any specific request would or would not have
   exhausted memory.
4. **`ResourceExhaustedError`** (`exceptions.py`), mapped to `503` alongside
   the existing backend-unavailable errors -- an OOM-like backend failure now
   surfaces as a typed, caught error instead of a raw `MemoryError`
   propagating as an unhandled `500`.

Everything else (timeout handling, admission rejection -> `429`, validation
-> `422`, backend errors -> `503`/`500`) already existed from Day 4/10 and is
exercised here, not re-built.

## FaultInjectingBackend: the mocked backend

`reliability/fault_backend.py`'s `FaultInjectingBackend` is a controllable
`InferenceBackend` double -- no subprocess, no real model, same spirit as
`tests/unit/test_api.py`'s existing `FakeBackend`, generalized to every
fault scenario below. Scenarios: `none` (healthy baseline), `not_responding`
(unreachable), `hang` (never completes within any sane deadline),
`process_terminated` (closed connection), `crash_mid_stream` (yields N
chunks then fails), `oom` (raises `ResourceExhaustedError` immediately).
`start()`/`stop()` toggle a "process down" flag, so a controlled
restart-and-recovery cycle is just `await backend.stop()` then
`await backend.start()` on the same instance -- no new backend object, no
new app.

## The ten scenarios

All ten run automatically, in-process (no server, no network socket) against
the real FastAPI app via `httpx.ASGITransport`, driven by
`reliability/runner.py`. Run them yourself:

```
python -m inference_optimizer reliability-test
```

| # | Requirement | Scenario name | Mechanism |
|---|---|---|---|
| 1 | Backend not responding | `backend_not_responding` | `FaultInjectingBackend(scenario="not_responding")` -> every request fails fast with `503`, never hangs. |
| 2 | Request timeout | `request_timeout` | `scenario="hang"` (sleeps far past any timeout) + a short `default_request_timeout_seconds` -> `504` on every request. |
| 3 | Worker crash / process termination | `worker_crash` | Healthy backend for half the requests, then `await backend.stop()` mid-run -> remaining requests fail cleanly with `503`, no hang, no process crash. |
| 4 | Excessive concurrency | `excessive_concurrency_reject` / `excessive_concurrency_queue` | Same slow backend, same request burst, run once under each `admission_mode`. Reject mode fails every over-limit request immediately (`429`); queue mode lets a bounded number wait and succeed instead. |
| 5 | Invalid input | `invalid_input` | Missing/empty prompt, out-of-range `temperature`/`top_p`, negative `max_tokens`, oversized prompt -- all `422`, backend never called (`call_count == 0`). |
| 6 | Requests exceeding context limits | `context_limit_exceeded` | A tiny `context_limit=64` model config + an oversized prompt -> `422 context_limit_exceeded`; a short control prompt on the same model still succeeds (no false positive). |
| 7 | Partial streaming responses | `partial_streaming` | `scenario="crash_mid_stream"` yields real chunks, then an explicit `"error"` SSE event -- the client sees genuine partial output, not silent truncation or corruption. |
| 8 | Client cancellation | `client_cancellation` | A client task streaming `/generate/stream` is cancelled mid-flight; a follow-up request (`concurrency_limit=1`) must not be incorrectly rejected, proving the admission slot was released rather than leaked. |
| 9 | Memory pressure / OOM | `memory_pressure` | A `MemoryGuard` with an **injected fake** low-memory reading (never a real low-memory condition on this host) -> every request rejected with `503 insufficient_memory` before reaching the backend. |
| 10 | Controlled restart and recovery | `backend_restart_recovery` | Healthy -> `stop()` (fault window) -> `start()` (recovery) -> healthy again, on the same backend instance; reports a `RecoveryObservation` (fault-window failures, post-recovery failures, time to first success after restart). |

Plus a `baseline` scenario (healthy backend, no fault) that every other
scenario's latency is compared against, not read in isolation.

## Automated tests (mocked backend)

- `tests/unit/test_reliability_fault_backend.py`: the double's own behavior
  in isolation (9 tests).
- `tests/unit/test_api_reliability.py`: all ten scenarios exercised through
  the real FastAPI app and its real exception handlers (19 tests) --
  includes both admission-control modes, both context-limit outcomes
  (rejected and accepted), and the cancellation/recovery flows.
- `tests/unit/test_concurrency_queue.py`: the bounded-queue admission
  control in isolation, independent of the API layer (7 tests).
- `tests/unit/test_reliability_runner.py`: the full suite runner's
  aggregation and report shape over a fast, small configuration (5 tests).

All of the above run in a normal `pytest` invocation with no flags and no
real model -- they are the "automated fault-injection tests with a mocked
backend" this day's brief asks for.

## Safe real-backend check

`tests/integration/test_reliability_real.py` (marker `real_backend`, same
opt-in convention as `test_llama_cpp_smoke.py`): a small, bounded load (3
requests, `concurrency_limit=2`, a generous 60s timeout, a single short
prompt) against the real llama.cpp backend, then a controlled `stop()`/
`start()` restart cycle, verifying the real backend recovers cleanly. Run
explicitly with:

```
RUN_REAL_BACKEND_TESTS=1 pytest tests/integration/test_reliability_real.py -v -s
```

This is a safety check, not a capacity benchmark -- Day 10's `load-test`
engine already does real concurrency/arrival-rate sweeps against this
backend.

## Real measured run (this session, in-process suite)

`python -m inference_optimizer reliability-test` against
`configs/reliability.yaml` (10 requests/scenario, `excessive_concurrency_
limit=2`, `queue_max_size=2`, `queue_max_wait_seconds=0.5`):

| Scenario | Success | Failure rate | Rejection rate | p95 latency (ms) |
|---|---|---|---|---|
| baseline | 10/10 | 0% | 0% | 40.6 |
| backend_not_responding | 0/10 | 100% | 0% | 22.2 |
| request_timeout | 0/10 | 100% | 0% | 1028.2 |
| worker_crash | 5/10 | 50% | 0% | 11.9 |
| excessive_concurrency_reject | 2/10 | 80% | 80% | 328.6 |
| excessive_concurrency_queue | 4/10 | 60% | 60% | 644.8 |
| invalid_input | 0/6 | 100% | 0% | 16.1 |
| context_limit_exceeded | 1/2 | 50% | 50% | 4.0 |
| partial_streaming | 0/10 | 100% | 0% | 31.7 |
| client_cancellation | 2/2 | 0% | 0% | 760.3 |
| memory_pressure | 0/10 | 100% | 100% | 29.2 |
| backend_restart_recovery | 10/15 | 33% | 0% | 16.2 |

Overall rejection rate across every scenario: 23.8%.

Two numbers that need reading in context, not at face value:

- **`excessive_concurrency_queue` succeeded on 4/10 vs. `reject`'s 2/10** --
  the measured benefit of bounded queueing under this exact burst/timing
  (2 immediately admitted, 2 more admitted after waiting for a slot, 6
  rejected because the queue itself was already full). This ratio is a
  property of this run's specific delay/queue-size/wait-timeout
  combination, not a general "queueing recovers N% more requests" claim.
- **`client_cancellation`'s p95 (760ms) is the follow-up request's own full
  generation time**, not evidence of a slow admission release. A direct,
  separately measured check during development of this suite confirmed the
  follow-up request was *admitted* immediately after cancellation -- the
  760ms is `FaultInjectingBackend`'s own configured per-chunk delay for that
  follow-up call, not queueing delay. `failure_rate=0%` is the requirement
  this scenario actually tests (the slot was not leaked); the latency number
  is a side effect of the fixture's chunk delay, not the measurement of
  interest here.

Full report: `results/reliability/reliability_report.json` (+ per-attempt
`reliability_outcomes.jsonl`); findings doc:
`reports/reliability/findings.md` (regenerated by `render_findings_markdown`
on every run, including its own "Known limitations" section).

## Known limitations

- The whole automated suite runs against `FaultInjectingBackend`, not a real
  llama.cpp/vLLM process -- it validates the **API layer's** fault handling
  (admission control, timeouts, validation, memory guard, restart recovery
  logic), not a real backend's actual low-level failure behavior under the
  same conditions. The `real_backend`-marked integration test is the
  (intentionally small) bridge to real backend behavior; it is not a
  substitute for a full real-backend fault-injection matrix, which would
  need ways to actually kill/hang a real `llama_cpp.server` subprocess on
  demand -- out of scope for this day.
- The context-limit guard's chars-per-token heuristic is approximate by
  construction; it can both under- and over-reject near the real boundary.
  A precise guard would need the model's actual tokenizer at request time
  (see `benchmark/token_counter.py`'s `HFTokenizerCounter` for the existing,
  optional, real-tokenizer path -- not wired into this guard this day, to
  keep the hot path dependency-free).
- The memory-pressure guard is system-wide and coarse; it is a blunt
  circuit breaker, not a per-request memory accounting system.
- `excessive_concurrency_queue`'s advantage over `reject` depends on the
  relationship between `max_queue_wait_seconds` and how long an admitted
  request actually takes -- a queue configured too tightly (wait timeout
  shorter than typical service time) degrades to behaving like reject mode,
  as observed during development of this suite before `queue_max_wait_
  seconds` was tuned from 0.3s to 0.5s in `configs/reliability.yaml`.

## Possible improvements (not built this day, out of scope)

- Wire the real tokenizer (`HFTokenizerCounter`) into the context-limit
  guard behind a feature flag, trading a small per-request cost for an
  exact rather than estimated check.
- A real-backend fault-injection harness that can actually SIGKILL/freeze
  the `llama_cpp.server` subprocess on demand, rather than relying on this
  project's own `stop()`/`start()` lifecycle methods (which are a controlled
  shutdown, not a crash).
- Per-request (not just system-wide) memory accounting, if a backend ever
  exposes it.
