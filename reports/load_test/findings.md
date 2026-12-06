# Day 10: Concurrent Load Testing Findings

Run started at: 2026-12-06T23:11:30.941680+00:00

## Closed-loop: throughput vs. p95 latency

| Concurrency | Achieved throughput (req/s) | p95 latency (ms) | TTFT p50 (ms) | Failure rate | Empty-output responses |
|---|---|---|---|---|---|
| 1 | 4.50 | 195.2 | 25.3 | 0.00% | 0/18 |
| 2 | 4.50 | 666.2 | 167.2 | 0.00% | 0/18 |
| 4 | 5.25 | 940.1 | 628.5 | 0.00% | 0/21 |
| 8 | 6.00 | 1895.1 | 1249.3 | 0.00% | 0/24 |
| 16 | 5.00 | 3479.0 | 3117.1 | 0.00% | 0/20 |
| 32 | 5.50 | 5955.6 | 5671.1 | 0.00% | 0/22 |

## Open-loop: arrival rate vs. p95 latency and queue wait

| Target rate (req/s) | Achieved rate (req/s) | p95 latency (ms) | Mean queue wait (ms) | Failure rate | Empty-output responses |
|---|---|---|---|---|---|
| 1.00 | 1.17 | 305.5 | -4.85 | 0.00% | 0/5 |
| 2.00 | 2.17 | 205.1 | -3.47 | 0.00% | 0/9 |
| 4.00 | 3.33 | 356.8 | 1.36 | 0.00% | 0/14 |

## Saturation finding

**Observed at concurrency 2.** p95 latency grew 3.41x (from 195.2ms to 666.2ms) between concurrency 1 and 2, while achieved throughput changed by only 0.0% (4.50 -> 4.50 req/s) -- saturation point.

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
