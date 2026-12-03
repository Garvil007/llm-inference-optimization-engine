# Day 10: Concurrent Load Testing Findings

Run started at: 2026-12-03T18:00:22.099651+00:00

## WARNING: backend concurrency-safety bug observed

188 otherwise-"successful" request(s) in this run returned zero generated tokens (empty completions) -- see the "Empty-output responses" column above. This was confirmed by direct reproduction outside this engine: sending 4 genuinely concurrent requests to this project's llama.cpp backend produced one HTTP 500 and the rest hung past their timeout. **This is a backend correctness bug under concurrency, not a performance effect** -- the `achieved_throughput_requests_per_second` figures above count these as successful, so they overstate real generation throughput wherever this count is nonzero. See docs/load_testing.md's measurement limitations.

## Closed-loop: throughput vs. p95 latency

| Concurrency | Achieved throughput (req/s) | p95 latency (ms) | TTFT p50 (ms) | Failure rate | Empty-output responses |
|---|---|---|---|---|---|
| 1 | 4.33 | 390.0 | 32.2 | 0.00% | 0/26 |
| 2 | 16.50 | 127.9 | 61.7 | 0.00% | 13/99 |
| 4 | 29.17 | 122.0 | n/a | 0.00% | 175/175 |

## Open-loop: arrival rate vs. p95 latency and queue wait

| Target rate (req/s) | Achieved rate (req/s) | p95 latency (ms) | Mean queue wait (ms) | Failure rate | Empty-output responses |
|---|---|---|---|---|---|
| 1.00 | 1.22 | 398.0 | 0.81 | 0.00% | 0/8 |
| 2.00 | 2.00 | 354.4 | 0.29 | 0.00% | 0/13 |

## Saturation finding

**Not observed in this run's data.** No transition among tested concurrency levels [1, 2, 4] showed p95 latency growing >= 1.5x with throughput gain < 10% -- not observed in this run's data.

## Hardware-aware limits applied

None of the configured concurrency levels exceeded this run's hardware safety ceiling (see loadtest/hardware_limits.py) -- all were tested.

## Server batching, client concurrency, and arrival rate

These three are independent and easy to conflate:

- **Client concurrency** (this run's closed-loop axis) is how many requests
  the *client* keeps simultaneously in flight. It says nothing about what the
  server does with them -- it could serve them one at a time, in parallel
  worker threads, or batched together.
- **Server batching** is a *server-side* technique: grouping multiple
  in-flight requests' forward passes together (e.g. continuous batching in
  vLLM/TGI) so the backend's compute is shared across requests instead of
  repeated per request. This project's API (`api/concurrency.py`) does **not**
  batch -- it is a hard admission limiter (`ConcurrencyLimiter`) that either
  lets a request straight through to the backend or rejects it with 429; the
  llama.cpp backend behind it serves whatever gets through on its own terms
  (see docs/load_testing.md's measurement limitations for what that means on
  this CPU-only machine). Raising client concurrency therefore does not
  create batching here -- it only changes how many requests are competing for
  the same unbatched backend at once.
- **Arrival rate** (this run's open-loop axis) is how fast new requests show
  up, independent of how many are still being served. A closed-loop test with
  concurrency=8 and a slow backend self-limits its own request rate (each of
  the 8 clients waits for its turn); an open-loop test at 8 req/s keeps
  sending at that rate even if the backend falls behind, which is what
  actually happens to a production server under real, independent client
  traffic -- see Schroeder et al.'s "closed, open, and partly-open loop
  request systems" distinction, which this engine implements directly.
