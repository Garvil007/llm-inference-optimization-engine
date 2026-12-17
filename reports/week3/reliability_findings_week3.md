# Day 18: Reliability and Fault-Injection Findings

Run started at: 2026-12-17T18:28:11.791365+00:00

Baseline (healthy backend) p95 latency: 54.0ms over 10 request(s). Every other scenario's latency below should be read relative to this baseline, not in isolation.

## Per-scenario results

| Scenario | Requests | Failed | Rejected | Failure rate | p95 latency (ms) | Error types |
|---|---|---|---|---|---|---|
| baseline | 10 | 0 | 0 | 0% | 54.0 | - |
| backend_not_responding | 10 | 10 | 0 | 100% | 30.1 | BackendConnectionError=10 |
| request_timeout | 10 | 10 | 0 | 100% | 1041.1 | generation_timeout=10 |
| worker_crash | 10 | 5 | 0 | 50% | 20.6 | BackendConnectionError=5 |
| excessive_concurrency_reject | 10 | 8 | 8 | 80% | 337.5 | too_many_requests=8 |
| excessive_concurrency_queue | 10 | 6 | 6 | 60% | 639.9 | too_many_requests=6 |
| invalid_input | 6 | 6 | 0 | 100% | 24.3 | validation_error=6 |
| context_limit_exceeded | 2 | 1 | 1 | 50% | 5.0 | context_limit_exceeded=1 |
| partial_streaming | 10 | 10 | 0 | 100% | 46.0 | http_429=6, stream_crash_mid_stream=4 |
| client_cancellation | 2 | 0 | 0 | 0% | 744.7 | - |
| memory_pressure | 10 | 10 | 10 | 100% | 50.0 | insufficient_memory=10 |
| backend_restart_recovery | 15 | 5 | 0 | 33% | 23.1 | BackendConnectionError=5 |

## Restart and recovery

- During the fault window: 5/5 requests failed.
- After the simulated restart: 0/5 requests failed.
- Time to first successful request after restart: 0.006s.


## Overall

- Admission-control rejection rate across all scenarios: 23.8%.
- Error types observed: BackendConnectionError=20, context_limit_exceeded=1, generation_timeout=10, http_429=6, insufficient_memory=10, stream_crash_mid_stream=4, too_many_requests=14, validation_error=6.

## Known limitations

- This suite runs entirely in-process against a FaultInjectingBackend (no subprocess, no real model) -- it validates the API layer's fault handling (admission control, timeouts, validation, memory guard, restart recovery), not a real backend's actual failure behavior under the same conditions. See docs/reliability.md and the `real_backend` marked integration test for a safe, bounded real-backend check.
- The context-limit guard uses an approximate chars-per-token heuristic, not the model's real tokenizer -- it can both under- and over-estimate the true token count near the boundary.
- The memory-pressure guard checks system-wide available memory, not the backend's actual per-request allocation; it reduces exposure to OOM, it does not guarantee any specific request would or would not have exhausted memory.
