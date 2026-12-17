# Week 3 Validation Campaign Report

**Date:** 2026-12-17
**Scope:** Day 21 brief -- validate the reference configuration against the
best eligible optimized configuration found by Day 14/17's optimizer search,
under concurrency, mixed/burst load, quality, and resource measurements, and
give a release-readiness review. Every number in this report is a measured
value from a real run executed on this machine this session; nothing here is
estimated or extrapolated unless explicitly labeled as such.

## 1. Configuration selection

**Reference:** `configs/baseline.yaml` -- `qwen2.5-0.5b-instruct.yaml`
(Q4_K_M GGUF), llama.cpp backend, no `llama_cpp_batching` override (i.e.
llama.cpp.server's own compiled default).

**Best eligible optimized:** Day 14/17's real optimizer search
(`reports/optimizer/optimizer_report.json`, unchanged this session) recommended
`q4_k_m__batch_default__cache_off__ctx_128__c2`: same model, same
quantization, `llama_cpp_batching: {n_batch: 512, n_ubatch: 512}` explicit,
cache off, 32.0 successful output tokens/sec in that search. The quality gate
(Day 17) had already passed this choice against the `q8_0` reference.

**Finding stated up front, not after the fact:** per `docs/batching.md`
(Day 11), 512/512 **is** llama.cpp's own compiled default. So "reference" and
"optimized" differ, structurally, only in whether that default is pinned
explicitly or left implicit -- there is no other configuration difference
between them. This is the central fact this campaign had to either confirm
or contradict with real measurements, not assume.

### 1.1 Compatibility verification (brief step 2)

Model: identical (`qwen2.5-0.5b-instruct.yaml`, same revision). Hardware:
identical (same host, same run). Workload: identical (`data/workloads/prompts_v1.jsonl`,
same sample seed). Backend version: identical (`llama-cpp-python` 0.3.2,
pinned). Sampling config: identical (`temperature=0.0`, same `max_tokens`).
Day 6's/Day 20's `BaselineConfig` has no batching field at all, so the two
cannot be run through Day 20's `regression-check` directly (different report
shape -- see Limitation L1 below); compatibility was instead verified the
same way Day 20 checks it -- field by field, manually, against the two
configs above. All five dimensions match. The comparison is valid.

### 1.2 Direct output-identity check (new this session)

Before trusting "batching doesn't affect quality" as an assumption, it was
checked directly: both backend configs were started, and 3 fixed prompts
were generated at `temperature=0.0` against each. All 3 outputs were
byte-identical between reference and optimized (script:
`week3_batching_identity_check.py`, run in the session scratchpad, output
captured below):

```
IDENTICAL: True
Name one primary color.                         -> "One primary color is red."            (match)
What is the capital of France?                   -> "The capital of France is Paris."       (match)
Write a one-sentence summary of a stack...       -> (29-token completion, byte-identical)   (match)
```

This licenses reusing Day 16/17's existing quality measurements for q4_k_m
unchanged (section 5) instead of re-running the eval harness per batching
arm -- the eval CLI, like `baseline`, has no way to vary batching at all, so
a second run would measure the same model weights and could not show a
different result.

## 2. Concurrency sweep: 1, 4, 8, 16, 32 (brief step 3)

Reused Day 14's optimizer grid runner unchanged (the only module in this
codebase that can vary `BackendConfig` batching directly -- `baseline`/
`evaluate`/`serve` all take only a `ModelConfig` path). New config:
`configs/week3/validation.yaml`. 1 quantization x 2 batching arms x 1 cache
x 1 context x 5 concurrency levels = 10 candidates, 3 repeats each, 2
backend starts. Full report: `reports/week3/validation_report.json`
(**not** `reports/optimizer/optimizer_report.json` -- the first attempt this
session accidentally overwrote Day 14's committed report by omitting
`--output`; it was restored from git immediately, verified byte-identical to
the pre-session committed version, and the real Week 3 run was preserved
separately under `reports/week3/`. This is disclosed, not hidden).

| Concurrency | Reference tok/s | Optimized tok/s | Reference p95 (ms) | Optimized p95 (ms) | Failures |
|---|---|---|---|---|---|
| 1  | 30.22 | 35.56 | 240.0 | 261.6 | 0% both |
| 4  | 35.56 | 42.67 | 267.0 | 269.2 | 0% both |
| 8  | 40.89 | 42.67 | 264.9 | 251.4 | 0% both |
| 16 | 40.89 | 40.89 | 250.3 | 248.6 | 0% both |
| 32 | 37.33 | 40.89 | 253.1 | 283.7 | 0% both |

Zero failures at every concurrency level including 32, on both configs --
confirms Day 10's concurrency-safety lock fix still holds under this
session's real run.

### 2.1 Is the apparent "optimized" edge real?

The per-concurrency throughput numbers above look like optimized is
consistently a bit ahead. Applying Day 20's own noise-aware logic rather
than reading the table by eye: per-repeat coefficient of variation (CV) on
`achieved_throughput_requests_per_second`, computed directly from the 3
repeats stored in `reports/week3/validation_report.json`:

| Concurrency | Reference CV | Optimized CV |
|---|---|---|
| 1  | 33.3% | 18.7% |
| 4  | 7.1%  | 0.0%  |
| 8  | 6.1%  | 0.0%  |
| 16 | 6.1%  | 6.1%  |
| 32 | 0.0%  | 6.1%  |

At c=1 the apparent +17.6% gap sits well inside a 2x-CV noise band (66.6%)
-- not distinguishable from noise. At c=4 the gap (+20.0%) exceeds 2x the
reference's own CV (14.2%) by Day 20's rule, but the *optimized* side's CV
is 0.0% on only 3 repeats, which is itself a sign of too few samples to
trust, not genuine stability. At c=8/16/32 the gaps (4.3%, 0%, 9.5%) are all
inside or at the edge of the measured noise band.

**Conclusion, stated plainly per the hard rule against fabricating
improvements:** this campaign did not find a reproducible, noise-exceeding
throughput improvement from pinning the already-default batching values.
The one borderline case (c=4) is not corroborated at any other concurrency
level and rests on only 3 repeats per arm -- not enough to confirm per Day
20's own `min_baseline_repeats_for_confirmation` convention, which this
campaign undershoots. **No improvement is reported as demonstrated.** This
is the expected outcome given 512/512 already being llama.cpp's compiled
default (section 1), and the direct byte-identity check (section 1.2)
already showed the two configs produce identical model output -- consistent
with them also not differing in throughput beyond measurement noise.

Peak process RSS: reference 167-171 MB, optimized 171-173 MB across all 5
levels -- a ~2-4 MB difference, i.e. noise, not a memory regression either
way.

## 3. Mixed-workload and burst-load scenario (brief step 4)

Reused Day 15's simulator unchanged: `configs/simulator.yaml` already
compares this exact reference/optimized pair under one identical open-loop
mixed-category trace (40% short_qa / 20% summarization / 20%
code_generation / 20% long_context_qa) with a 4x burst every 8s. Command:
`python -m inference_optimizer simulate --config configs/simulator.yaml`.
Report preserved at `reports/week3/simulator_report.json` (same
overwrite-then-restore handling as section 2 -- `reports/simulator/simulator_report.json`
is Day 15's committed artifact and was restored unchanged after copying out
this run's result).

| | Baseline (reference) | Optimized |
|---|---|---|
| Offered rate | 2.20 req/s | 2.20 req/s |
| Successful rate | 1.20 req/s | 1.20 req/s |
| TTFT p50 | 127.4 ms | 138.5 ms |
| Latency p95 | 557.9 ms | 591.2 ms |
| Latency p99 | 562.4 ms | 603.3 ms |
| Failure rate | 45.45% (15/40) | 45.45% (15/40) |
| Peak process RSS | 167.2 MB | 170.2 MB |
| Peak GPU memory (device-wide) | 328.2 MB | 294.9 MB |

**Root-caused, not just reported:** all 30 failures (15 per config) are
HTTP 422s, and all 30 belong to the `long_context_qa` category -- every one
of this trace's `long_context_qa` prompts is rejected by Day 18's
pre-admission context-limit guard before it ever reaches generation, because
this category's prompts exceed `qwen2.5-0.5b-instruct.yaml`'s
`context_limit: 2048`. This is a **workload/model-configuration mismatch**,
identical and deterministic across both configs -- not a capacity failure,
not a reference-vs-optimized difference, and not the queue-backup failure
mode Day 15 originally documented (that was a different run, different
`max_inflight` dynamic; this session's short-duration run hits the context
guard first, a distinct and newly-identified failure path worth fixing
before any further burst testing, see Section 8 risk R2).

Peak GPU memory is a device-wide reading (Day 8's documented limitation --
this process doesn't use CUDA at all); the 294.9 vs 328.2 MB difference is
attributable to whatever else was using the GPU during each run, not to
batching.

## 4. CPU/GPU/memory recorded (brief step 6)

- Section 2's optimizer sweep: peak process RSS per candidate, 167-173 MB
  range, both configs, all 5 concurrency levels (profiler wired automatically,
  `profiling_interval_seconds: 0.5`).
- Section 3's simulator run: peak process RSS (167/170 MB) and peak
  device-wide GPU memory (328/295 MB), both configs.
- GPU **compute** utilization was not separately recorded in either run (the
  profiler's GPU metrics are device-wide memory and utilization percentages
  from `profiler/sampler.py`'s `sample_resources()`; this report cites
  memory because that is what the two runners expose in their aggregate
  summaries -- full per-sample utilization time series exist in each run's
  raw CSV/Parquet under `results/week3/validation/` and `results/simulator/`
  if deeper analysis is wanted later).
- This deployment is CPU-bound by design (Day 13's diagnostic engine already
  found zero GPU-compute or VRAM pressure on this 0.5B CPU-only setup) --
  consistent with every GPU-memory number above sitting far under the 4096 MB
  VRAM ceiling regardless of config.

## 5. Quality evaluation (brief step 5)

Reused Day 16/17's existing `eval_v1` results unchanged (no new eval run --
see section 1.2 for why one would not have shown anything different):

| Task | Metric | q4_k_m score | 95% CI (Wilson/normal) |
|---|---|---|---|
| coding | test_pass_rate | 1.00 | [0.51, 1.00] |
| math_reasoning | exact_match | 1.00 | [0.51, 1.00] |
| qa | exact_match | 0.75 | [0.30, 0.95] |
| structured_extraction | exact_match | 1.00 | [0.51, 1.00] |
| summarization | ROUGE-L F1 | 0.488 | [0.338, 0.637] |

Day 16's own reference-vs-candidate regression comparison (q8_0 reference vs
q4_k_m candidate, `results/eval/regression_q8_0_vs_q4_k_m.json`) found every
task-level delta exactly 0.0 but every verdict `inconclusive` -- `n=4`
examples per task is below the stated reliability floor of 5. **Quality
delta for this campaign: none measured as a regression, but the evidence
base (n=4/task) is too small to positively confirm equivalence either** --
carried forward honestly rather than rounded up to "no regression."

## 6. p95/p99 latency and error behavior under saturation (brief step 8)

- Concurrency sweep (section 2): p95 latency stays flat (~240-285 ms) from
  concurrency 1 through 32 on both configs, with zero failures at every
  level. Flat p95 under rising concurrency on a backend that Day 10 proved
  serializes every request through a single lock is a known measurement
  artifact, not evidence of real scaling headroom: Day 11 documented that
  Starlette's `StreamingResponse` withholds HTTP headers until the first
  body chunk, so `latency_ms`/`ttft_ms` measured over this ASGI path capture
  only the near-instant post-first-chunk relay at high concurrency, not the
  real queueing delay building up behind the lock. This gap is unfixed
  (same as Day 11/15), re-confirmed present here, not newly discovered.
- Burst scenario (section 3): p95/p99 do show real separation from the mean
  under the 4x burst (p95 557-591 ms vs. the sweep's flat ~250-280 ms at
  comparable concurrency), and the 45.45% failure rate is 100% explained by
  one root cause (section 3) rather than a mix of timeouts/capacity
  failures -- i.e. this campaign saw no new chaotic failure mode under
  saturation beyond the known lock-serialization and the context-limit
  admission gate.
- Day 18's reliability/fault-injection suite (section 7) independently
  confirms: `excessive_concurrency_reject` (80% failure/rejection) and
  `excessive_concurrency_queue` (60%) both show saturation producing clean,
  typed rejections (503/429-style), not hangs or crashes, under a
  deliberately harsher synthetic burst than Section 3's.

## 7. Unit, integration, and stress tests (brief step 9)

```
pytest tests/unit tests/integration -q
-> 419 passed, 3 failed, 2 skipped
```

The 3 failures are the same pre-existing, unrelated `test_hardware_detector.py::TestDetectGPU`
failures tracked since Day 16/18/19/20 -- no source code changed this
session (Day 21 touched only `configs/`, a scratchpad script, and docs/reports),
so this is expected, not a regression. The 2 skips are the `real_backend`-marked
integration tests, correctly skipped (`RUN_REAL_BACKEND_TESTS` unset).

Stress test: Day 18's `reliability-test` re-run in full
(`configs/reliability.yaml`), findings preserved at
`reports/week3/reliability_findings_week3.md` (Day 18's committed
`reports/reliability/findings.md` restored unchanged after copying out this
run's result, same pattern as sections 2/3):

| Scenario | Outcome this run |
|---|---|
| baseline (healthy) | 10/10 succeeded, 0% failure |
| backend_not_responding | 0/10, 100% failure (by design) |
| request_timeout | 0/10, 100% failure (by design) |
| worker_crash | 5/10, 50% failure |
| excessive_concurrency_reject | 2/10, 80% failure/rejection |
| excessive_concurrency_queue | 4/10, 60% failure/rejection |
| invalid_input | 0/6, 100% failure (by design -- invalid input should fail) |
| context_limit_exceeded | 1/2, 50% failure |
| partial_streaming | 0/10, 100% failure (by design) |
| client_cancellation | 2/2 succeeded, 0% failure |
| memory_pressure | 0/10, 100% failure/rejection (guard enabled) |
| backend_restart_recovery | 10/15 succeeded (recovers after restart) |

Overall rejection rate 23.8% -- consistent with Day 18's original
documented behavior; every fault scenario still fails in its intended way,
zero hangs, zero unhandled crashes.

## 8. Readiness review for the final dashboard and public release

**Not ready for public release without the following addressed:**

- **R1 (blocker): no confirmed optimization to ship.** Section 2.1's
  conclusion is that the "optimized" configuration is not measurably
  different from the reference. If the final dashboard or release notes
  plan to claim a performance improvement from this optimizer
  recommendation, that claim is not supported by this campaign's data and
  should not ship as stated. The honest framing is "the search space tested
  so far (batching only, at this model size) found no configuration beating
  the default" -- a valid, useful finding, just not a speedup.
- **R2 (should-fix before release): `long_context_qa` prompts are
  unconditionally rejected.** 37.5% of the Section 3 mixed-workload trace
  fails pre-admission on every run, config-independent. If any real-world
  traffic resembles this category, the context_limit/model-config mismatch
  needs fixing (either raise `context_limit`, as the Day 12 ctx4096 config
  already demonstrates is possible, or filter that category out of intended
  traffic) before claiming the service handles "mixed workloads."
- **R3 (known, unfixed, documented across Days 11/15/21): latency/TTFT
  under concurrent streaming load is measured through a Starlette header-
  withholding gap** that understates real queueing delay at saturation. A
  public dashboard showing "p95 latency" numbers from this measurement path
  without this caveat would be misleading. Either fix the measurement (a
  cross-cutting change, scoped out of every day that has found it so far)
  or label affected panels explicitly.
- **R4 (should-fix): quality evidence is thin.** n=4 examples/task is below
  the project's own stated reliability floor of 5; every regression verdict
  so far is `inconclusive`, not `no_regression_detected`. A public quality
  claim needs either a larger eval set or an explicit "quality not yet
  statistically confirmed" caveat on the dashboard.
- **R5 (environment hygiene): `hardware-info` run this session reports
  `cuda_version: null` and 3.63 GB available RAM**, both different from the
  snapshot recorded in `CLAUDE.md` (CUDA 12.7, ~16.5 GB total RAM). Neither
  blocks this report's conclusions (this deployment is CPU-only regardless),
  but confirms CLAUDE.md's own warning that the hardware snapshot can go
  stale -- re-run `hardware-info` before trusting it for any future
  GPU-dependent decision.
- **What IS ready:** zero crashes/hangs across every stress scenario
  (Section 7), zero failures from pure concurrency up to 32 (Section 2),
  every fault-injection scenario fails in its intended, typed way, and the
  byte-identity check (1.2) rules out a whole class of batching-induced
  correctness bugs. The serving path itself is stable under load; the
  *performance story* is what needs correcting before any public claim.

## 9. Reproducibility

```
# Concurrency sweep (reference vs optimized, c=1/4/8/16/32)
python -m inference_optimizer optimize --config configs/week3/validation.yaml \
    --output reports/week3/validation_report.json   # NOTE: always pass --output

# Mixed-workload + burst comparison
python -m inference_optimizer simulate --config configs/simulator.yaml

# Direct batching output-identity check
python week3_batching_identity_check.py   # see Section 1.2; script lives in
                                            # this session's scratchpad, not
                                            # the repo -- reproduce by copying
                                            # the snippet in Section 1.2's
                                            # source if needed again.

# Stress / fault injection
python -m inference_optimizer reliability-test --config configs/reliability.yaml

# Full test suite
pytest tests/unit tests/integration -q
```

All raw artifacts: `reports/week3/validation_report.json`,
`reports/week3/simulator_report.json`,
`reports/week3/reliability_findings_week3.md`,
`results/week3/validation/` (per-candidate raw JSONL + profiler CSV/Parquet).

## 10. Unresolved engineering risks (carried forward)

1. R1-R4 above, restated as backlog items.
2. Day 20's `regression-check` CLI cannot be run directly on this campaign's
   reference/optimized pair because `BaselineConfig` has no batching field
   (section 1.1) -- there is currently no single CLI command that produces
   two directly-comparable `BaselineReport`s across a batching change. Not
   fixed this session (out of Day 21's stated scope); noted for a future day
   if batching-aware regression checks become a recurring need.
2b. The first attempt at section 2's run overwrote Day 14's committed
   `reports/optimizer/optimizer_report.json` (the `optimize` CLI's `--output`
   defaults to that exact path); recovered via `git checkout`, no data lost,
   but this is a sharp edge worth a safer default in the CLI (e.g. requiring
   `--output` explicitly, or defaulting under a run-specific path) -- not
   changed this session since it is outside Day 21's stated scope.
3. Burst-scenario failures (R2) were traced to Day 18's context-limit guard,
   not to the queue-backup mechanism Day 15 originally found -- the two
   failure modes have not been tested in isolation from each other; a future
   run with `long_context_qa` excluded from the category mixture would
   isolate whether the Day 15 queue-backup failure mode still exists at all
   under current code.
4. The 3 pre-existing `TestDetectGPU` failures (tracked since Day 16) remain
   unexamined this session -- unrelated to Day 21's scope, left as found.
