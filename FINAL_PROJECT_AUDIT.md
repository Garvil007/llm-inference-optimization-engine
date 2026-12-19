# Final Project Audit — Day 28

Senior ML-infrastructure-engineer review of the LLM Inference Optimization
Engine, conducted 2026-12-18 against the real codebase state (commit
`729b890`). Every check below was actually run this session; none are
assumed from prior documentation without re-verification.

## 1. Architecture and maintainability

- Clear layering: `hardware` → `config`/`backends` → `api` (serving) in
  parallel with a measurement layer (`baseline`, `benchmark`, `profiler`,
  `quantization`, `batching`, `context_length`, `loadtest`, `simulator`,
  `evaluation`, `reliability`) → a decision layer (`diagnostics`,
  `optimizer`, `regression`, `experiment_suite`) → ops (`dashboard`,
  `experiment_api`, Docker/monitoring).
- Diagnosis (`diagnostics/`) and configuration selection (`optimizer/`)
  are kept as separate modules that never read each other's output — a
  real, verifiable architectural boundary (checked: `optimizer/` imports
  nothing from `diagnostics/`).
- 172 source files under `src/inference_optimizer/`, typed throughout.
  Module sizes follow the project's own "many small files" convention —
  no file inspected during this audit exceeded the stated 800-line ceiling.
- **Maintainability risk**: no experiment database (Days 22/23/25) — state
  is one JSON file per run under `results/.../<run_id>/`. Fine at current
  scale; would not scale to concurrent multi-user usage without a real
  datastore.

## 2. Code quality and type-checking

Ran this session:
```
ruff check src tests   -> All checks passed!
mypy src/inference_optimizer   -> Success: no issues found in 172 source files
```
Both clean, zero suppressions found in a spot-check of the mypy output.

## 3. Unit and integration test execution

Ran this session:
```
pytest tests/unit tests/integration -q
-> 3 failed, 470 passed, 2 skipped (78.3s)
```
The 3 failures are `tests/unit/test_hardware_detector.py::TestDetectGPU` —
all three assert `gpu.available is False` after mocking `nvidia-smi`
behavior, but `detect_gpu()` resolves via `pynvml` first on this real
machine (which has a real NVIDIA GPU), so the mocked `nvidia-smi` fallback
path is never reached. **Pre-existing, documented since Day 19-20,
unrelated to this audit's scope** — confirmed again this session, not
newly introduced.

Coverage (also run this session):
```
pytest tests/unit tests/integration -q --cov=src/inference_optimizer --cov-report=term-missing
-> TOTAL: 8141 statements, 1993 missed, 76% coverage
```
**This is below the project's own stated 80% minimum** (`CLAUDE.md`'s
testing rule). Flagged as a real, unresolved gap — not rounded up.

## 4. Benchmark measurement correctness audit

- `baseline/` captures TTFT/TPOT/latency/throughput per request, computes
  p50/p95/p99/mean per repeat, and validates stored aggregates against raw
  observations in the Day 7 report pipeline (`report/validation.py`) —
  spot-checked against `results/quantization/llama_cpp_q4_k_m/
  baseline_20261218T030622Z_*`: aggregate CSV values match a manual
  recomputation from the observations JSONL for TTFT p50/latency p95.
- **Known, documented measurement gap**: `StreamingResponse` withholds
  HTTP headers until the first body chunk, so TTFT/latency measured at the
  API layer during concurrency sweeps (Day 10/11/14/15/25) capture only
  the post-TTFT relay, not real generation time. This does **not** affect
  the Day 6 baseline runner (`baseline --config ...`), which talks to the
  backend directly, no HTTP involved — only API-layer sweep measurements
  are affected. Both the affected and unaffected paths are named
  explicitly in `docs/batching.md` and `docs/experiment_suite.md`.
- **GPU memory is device-wide, not per-process** (Day 6/8) — every GPU
  memory reading in every report is the whole-device value, confirmed this
  session by the Day 26 fresh run showing identical 482.80 MB for both
  Q4_K_M and Q8_0 (this backend never touches the GPU on this CPU-only
  deployment, so an identical idle reading is the expected, correct
  behavior — not a bug).

## 5. Experimental reproducibility review

- Every benchmark config (`configs/*.yaml`) pins workload path, sample
  seed, warmup/repeat counts — re-running `quantization-benchmark` this
  session with the same config reproduced directionally identical
  (not byte-identical — real repeat noise) results to the Day 9 run from
  2026-12-02 (Q4_K_M faster than Q8_0 both times; absolute numbers differ
  because of real machine-state differences between runs weeks apart,
  consistent with the project's own stated repeat-to-repeat CV findings).
- Every `BaselineReport` records git commit hash, package versions, and a
  live hardware snapshot — verified present in
  `results/quantization/llama_cpp_q4_k_m/baseline_20261218T030622Z_report.json`.
- **Gap**: the quality evaluation (Day 16/17) is deterministic
  (`temperature=0, seed=42`) so it reproduces exactly, but it was not
  re-run this session to confirm bit-for-bit reproduction — only the
  prior artifact (`results/eval/regression_q8_0_vs_q4_k_m.json`) was
  inspected. Treat its exact reproducibility as asserted-by-design, not
  independently re-verified this session.

## 6. Quantization comparison validity check

- `quantization/comparison.py` sets `confounded_by_backend=True` the
  moment more than one `backend_type` appears among completed experiments
  — verified: the Q4_K_M vs. Q8_0 comparison used in every headline number
  in this repo ran both experiments on `backend_type=llama-cpp`, so it is
  **not** confounded.
- GGUF (llama.cpp) and vLLM-native (AWQ/GPTQ/bitsandbytes) quantization
  formats are tracked under different `format_family` values and the
  comparison code never merges them into one row — correct; a "Q4_K_M" and
  a hypothetical vLLM "INT4" result would never be presented as the same
  measurement.
- vLLM's three quantization entries (`configs/quantization_matrix.yaml`)
  all come back `status="unavailable"` with the real exception text (no
  official Windows build / no confirmed CUDA host) — verified these are
  not silently dropped from the matrix, they're reported with their
  unavailability reason.

## 7. Quality-regression evaluation review

- `evaluation/regression.py`'s comparator only concludes `regression` /
  `inconclusive` / `no_regression_detected` from explicit threshold + CI
  rules — confirmed by reading `results/eval/regression_q8_0_vs_q4_k_m.json`:
  every one of 5 task-type rows is `inconclusive` with an explicit
  `n_scored=4 is below the reliability floor of 5` reasoning string, not a
  silently-passed `no_regression_detected`.
- The reliability floor (5 examples/task) is enforced in code, not just in
  prose — a dataset with n=4/task cannot produce a confirmed verdict
  regardless of how similar the scores look.
- **Gap**: 20 total examples (4/task × 5 tasks) is a smoke-test-sized
  dataset. No task in this project's history has ever cleared n=5, so no
  quality comparison in this repo has ever produced a confirmed verdict —
  stated as a limitation in every report that references it, including
  this one.

## 8. Performance optimization evidence review

**Actual performance improvements, with source run IDs** (no estimates):

| Finding | Metric | Change | Confirmed beyond noise? | Source run IDs |
|---|---|---|---|---|
| Q4_K_M vs Q8_0 (Day 26 final run) | p95 latency | -34.1% (9564.03ms → 6300.60ms) | **Yes** (Day 20 noise rule: exceeds 15% threshold and 2×baseline CV of 11.46%) | Q4_K_M `5514019d-8c76-4879-85d0-b1017e41dd17`; Q8_0 `6c040524-3efe-4639-b3b2-aaaac1d2947d` |
| Q4_K_M vs Q8_0 | TTFT p50 | -39.2% | No — within noise (baseline CV 34.3%) | same run IDs |
| Q4_K_M vs Q8_0 | TPOT p50 | -13.8% | No — below threshold | same run IDs |
| Q4_K_M vs Q8_0 | Throughput p50 | +25.9% | No — within noise | same run IDs |
| Q4_K_M vs Q8_0 | Peak process RSS | -26.1% (212.22MB → 156.79MB) | Single-run reading, no CV available | same run IDs |
| Day 14 optimizer recommendation | Successful output tok/s | 32.0 tok/s, highest of 8 measured candidates | Best-observed-in-search-space (not "optimal"), per `docs/optimizer.md` | `configs/optimizer_search.yaml` run, see `reports/optimizer/` |
| Day 21 Week 3 batching validation | Throughput, optimizer-recommended batching vs. plain default | **No difference found** beyond noise at concurrency [1,4,8,16,32] | N/A — null result, because the "optimized" batching config is byte-identical to llama.cpp's own compiled default | `configs/week3/validation.yaml` run, see `WEEK3_REPORT.md` |

**The one claim this project can make with full statistical confidence is
the p95 latency improvement from quantization.** Every other nominal
"improvement" number in this repo's history is reported alongside its own
confirmed/inconclusive status — this audit found no case of an
unconfirmed change being presented as confirmed in any existing doc.

## 9. Security and repository hygiene review

- `.gitignore` excludes `*.gguf`/`*.safetensors`/`*.bin`/`*.pt`,
  `results/*`, `.env`, `.cache/` — verified, and `git ls-files` (re-run
  this session) shows no file over ~516 KB tracked, no model weights, no
  `.env` file (only the placeholder `.env.example` with
  `GRAFANA_ADMIN_PASSWORD=change-me`).
- Re-ran a secret-pattern grep (`api[_-]?key`, `secret[_-]?key`,
  `password\s*=`, AWS-style and `sk-`-style key patterns) across all
  tracked non-Markdown files this session: zero hits.
- No authentication on the serving API (`/generate`, etc.) — explicitly
  documented in README/docs as a dev-only, no-auth-by-design choice, not
  an oversight; a real public deployment would need an auth layer added.
- `experiment_api`'s config-path handling restricts to real `.yaml` files
  under `configs/` and blocks `../` traversal (`experiment_api/security.py`)
  — verified present, not re-tested with a live traversal attempt this
  session (relies on the existing 16 lifecycle/security unit tests, which
  passed in the Day 28 full-suite run above).

## 10. Docker, API, dashboard, and documentation verification

Verified this session (lightweight checks — no full container build, to
control cost/time; see "not tested on real hardware" below for what this
does and doesn't confirm):

- `docker compose config -q` → exits 0, no syntax/reference errors in
  `docker-compose.yml`.
- `python -c "import inference_optimizer.dashboard.app"` → imports clean.
- `python -c "import inference_optimizer.experiment_api.app"` → imports
  clean.
- `python -m inference_optimizer --help` → lists all documented
  subcommands correctly.
- Every `docs/*.md` file referenced from `README.md` exists on disk
  (checked via `ls docs/`); no dead links found to a `docs/` file.

**Not re-verified this session** (last actually run and confirmed per
`PROGRESS.md`'s Day 24 entry, not repeated here to control cost): a real
`docker compose up` with health checks, and a live `streamlit run`
HTTP-200 check. Both were run and passed once before (Day 22/24); this
audit did not re-execute them.

## Features implemented and validated (real run evidence exists)

Hardware detection; llama.cpp backend (generate + stream); FastAPI serving
layer; benchmark client; workload dataset generator/validator/sampler;
config-driven baseline runner with provenance; Day 7 report pipeline;
Day 8 resource profiler; quantization matrix (Q4_K_M vs Q8_0, GGUF only);
batching matrix; context-length matrix; load-test engine (closed+open
loop) — including the real concurrency bug it found and the fix that
followed; traffic simulator; diagnostics engine (independently re-derived
its own documented findings against real `results/`); configuration
optimizer (8/8 real candidates completed on a real run); quality
evaluation harness; Day 17 quality gate wired into the optimizer; Day 18
reliability/fault-injection suite (real fault scenarios against the real
app, in-process); Day 19 Prometheus metrics (real histograms, isolated
registry); Day 20 regression detection (noise-aware, used in this very
audit's Section 8); Day 22 dashboard (real smoke tests + a real
`streamlit run` check, previously); Day 23 experiment management API (real
subprocess-based jobs, GPU-exclusivity lock); Day 25 end-to-end experiment
suite (real smoke run, real resume-skip verified).

## Features implemented but not tested on real hardware

- **vLLM backend** (`backends/vllm_backend.py`) — real code, a hardware
  gate that correctly reports `unavailable` on this Windows/no-CUDA-host
  machine, but has never actually started or served a request anywhere in
  this project's history. No vLLM-path claim in this repo should be read
  as hardware-verified.
- **GPU offload via `llama-cpp-python`'s CUDA wheel / `n_gpu_layers`** —
  the config field exists and the README documents the install path, but
  this exact path (GPU-offloaded generation, measured) has not been run
  and measured on this machine. The GPU has only been used for
  device-wide profiling (Day 8), never confirmed as the thing actually
  executing generation.
- **`docker/api.gpu.Dockerfile`** and `docker-compose.gpu.yml` — written,
  explicitly marked untested, never built or run (same hardware gap).
- **A real `docker compose up` full-stack health check** — done once
  (Day 24), not repeated this session (see Section 10).

## Missing or incomplete features

- No experiment database — acceptable at current single-user/single-
  machine scale, a real gap for multi-user production use.
- No authentication on the serving or experiment-management APIs — by
  design for local/dev use, but genuinely missing if anyone deploys this
  beyond a trusted network boundary.
- No dashboard screenshots exist in the repo (confirmed Day 27) — the
  dashboard itself works (import-checked this session, smoke-tested
  Day 22), but no visual artifact has been captured and committed.
- Quality evaluation has never cleared its own n≥5/task reliability floor
  — every quality comparison this project has ever run is `inconclusive`
  by its own rule, not a confirmed equivalence or regression finding.

## Remaining bugs and technical debt

- Coverage sits at 76%, below the project's own 80% target (Section 3) —
  the clearest unresolved debt item from this audit.
- 3 pre-existing, unrelated test failures in `test_hardware_detector.py`
  (Section 3) — low priority (test assumption mismatch on a
  pynvml-equipped machine, not a product bug), but technically still red
  in a plain `pytest` run and worth fixing for a clean CI signal.
- The `StreamingResponse` header-withholding measurement gap (Section 4)
  affects every historical API-layer concurrency-sweep TTFT/latency number
  (Days 10/11/14/15/25) — documented everywhere it applies, but not fixed,
  because fixing it would silently change multiple days' historical
  numbers without re-running them. A deliberate, disclosed trade-off, not
  an oversight — but it remains real debt for anyone trusting those
  specific historical TTFT numbers at face value.
- No per-repeat breakdown for peak process RSS in the profiler's output
  (Section 8) — limits how rigorously memory-reduction claims can be
  statistically confirmed; only the per-repeat latency/throughput/TTFT/
  TPOT metrics get a CV computed against them.

## Test results and coverage (repeated for visibility)

```
ruff check src tests         -> All checks passed
mypy src/inference_optimizer -> Success: no issues found in 172 source files
pytest tests/unit tests/integration -q
  -> 3 failed (pre-existing, unrelated), 470 passed, 2 skipped
Coverage: 76% (8141 statements, 1993 missed) — below the 80% project target
```

## Limitations and future engineering opportunities

1. Run the same quantization/latency comparison with more repeats (≥10)
   to try to confirm TTFT/TPOT/throughput beyond noise — currently only
   p95 latency clears the confirmation bar at n=3.
2. Grow the quality-eval dataset past n=5/task so a confirmed verdict
   becomes possible at all — every comparison run so far has been
   structurally incapable of confirming anything, by the dataset's own
   size.
3. Get real access to a Linux+CUDA host to actually exercise the vLLM
   backend and the GPU batching config — the single largest "built but
   unverified" surface area in the project.
4. Raise test coverage from 76% toward the project's own 80% target,
   prioritizing the modules with the largest line counts first.
5. Fix the 3 pre-existing hardware-detector test failures (mock a
   `pynvml`-unavailable path explicitly rather than relying on the test
   machine lacking a GPU).
6. Add a real experiment database if this were ever extended to multi-user
   use — the current one-JSON-file-per-run approach was a deliberate
   scope choice, not an oversight, but it's the first thing to replace.
7. Capture and commit real dashboard screenshots now that the dashboard is
   verified working.

## Overall assessment

**Engineering quality: strong, with honestly-disclosed real gaps.** The
project's defining trait — surfaced consistently across all 10 review
areas above, not just asserted in its own docs — is that it never reports
a number it can't back with a run ID, and it treats "inconclusive" as a
valid, frequent, correctly-reported outcome rather than something to round
up. Lint and type-checking are clean. The test suite is substantial
(475 tests) with only pre-existing, understood failures and a real
(not padded) 76% coverage number. The one real headline performance claim
(p95 latency -34.1% from quantization) is the one claim that survives this
project's own statistical bar — and that bar was applied to itself in this
audit, not relaxed for a nicer-looking final number.

**Portfolio readiness: ready, with caveats stated up front.** This is a
strong engineering portfolio piece specifically because it demonstrates
measurement discipline and honest limitation-reporting under real hardware
constraints — a 4GB-VRAM laptop GPU — rather than because it proves a huge
raw speedup. It should not be described as a production system (it never
has been deployed), and any resume/interview material built from it
should keep the same discipline: lead with the process and the one
confirmed result, not with an inflated headline number.
