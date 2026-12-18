# Project: LLM Inference Optimization Engine

28-day build. One task per day from the user; implement only that day's scope,
never jump ahead. Full requirements are in the original project brief (see
PROGRESS.md Day 0 entry for the verbatim spec) — the rules below are the ones
that matter for every session.

## Hardware ground truth (this dev machine)

- Windows 11, Python 3.12.0, AMD64, 16 logical cores, ~16.5 GB RAM.
- GPU: NVIDIA RTX 3050 Laptop, **4096 MiB VRAM**, driver 566.36, CUDA 12.7,
  compute capability 8.6. 4 GB VRAM is the binding constraint — only small
  quantized models (≈3-7B at 4-bit) fit. Do not assume a bigger GPU.
- Docker 27.4.0 available. Disk: ~57 GB free (tight — avoid caching multiple
  large model checkpoints at once).
- Always re-run `python -m inference_optimizer hardware-info` rather than
  trusting this snapshot if hardware-dependent decisions matter — it can go
  stale.

## Hard rules

- Never fabricate benchmark numbers, optimization percentages, quality scores,
  or utilization data. If something can't be measured here, say so and give
  an executable alternative.
- Distinguish measured vs. estimated vs. unavailable metrics explicitly.
- Don't install GPU-only packages (the `gpu` extra) unless CUDA is confirmed
  working in the target environment.
- No speculative abstraction — build only what the current day's task needs.
- At the end of each session: summarize files touched, explain design
  decisions, report exact test outcomes, list unresolved issues, update
  PROGRESS.md and ARCHITECTURE.md, suggest a commit message.

## Current architecture (Day 25)

`src/inference_optimizer/{hardware,config,logging,backends,api,benchmark,workload,baseline,report,profiler,quantization,loadtest,batching,context_length,diagnostics,optimizer,simulator,cli}`
— see ARCHITECTURE.md for the full module map and rationale. Active model:
Qwen2.5-0.5B-Instruct GGUF (Q4_K_M), config at
`configs/models/qwen2.5-0.5b-instruct.yaml`. llama.cpp backend works here;
vLLM is a hardware-gated scaffold only (no Linux+CUDA host available).
FastAPI service (`python -m inference_optimizer serve`) wraps the backend
over HTTP: `/health`, `/models`, `/generate`, `/generate/stream`, `/metrics`.
No auth — local/dev only. `llama-cpp-python` is pinned exactly to `0.3.2`
(newer prebuilt wheels crash with an illegal-instruction error on this CPU
— see PROGRESS.md Day 3). Benchmark client (`python -m inference_optimizer
benchmark`) measures TTFT/latency/TPOT/throughput against the streaming
API — see docs/benchmarking.md for metric definitions/policies. Installing
the `benchmark` extra (`tokenizers`) can upgrade `click` past typer's pin;
re-pin `click<8.2,>=8.1` afterward if `hardware-info`/other flag-using
commands start crashing. Versioned workload dataset at
`data/workloads/prompts_v1.jsonl` (+ `.manifest.json`), built via
`workload-generate`/validated via `workload-validate`/sampled via
`workload-sample` — see docs/workload.md. Day 6 added a config-driven
end-to-end baseline runner (`python -m inference_optimizer baseline
--config configs/baseline.yaml`) that drives the backend directly (no
`serve` needed), with full provenance (git commit, package versions,
hardware) and raw JSONL + aggregate JSON/CSV output — see docs/baseline.md,
including the GPU-memory-is-whole-device caveat. Not yet wired into the
Day 4 `benchmark` CLI command (still takes one repeated prompt against a
running server) — kept as a separate command, see docs/baseline.md's
naming note. Day 7 adds a report pipeline (`python -m inference_optimizer
report --baseline-report <path> --observations <path> --output-dir <dir>`,
needs the `report` extra for matplotlib) that parses Day 6 artifacts,
validates stored aggregates against raw observations, computes
repeat-to-repeat variability, flags incomplete/failed/non-comparable runs,
and renders Markdown + HTML with distribution plots — see docs/reporting.md
and docs/week1_report.md (the Week 1 technical report, generated from the
real Day 6 run at `reports/week1/`). Day 8 adds a background resource
profiler (`profiler/`, needs the `profiling` extra for plotly/pyarrow) wired
automatically into every `baseline` run: configurable-interval CPU/RAM/
process/GPU sampling on a daemon thread (never blocks inference requests),
CSV/Parquet persistence, a Plotly time-series HTML plot, and an overhead
summary, all tied to that run's `run_id` via `BaselineReport.resource_profile`.
GPU metrics are device-wide; process metrics are the orchestrator's own
process, not the llama.cpp subprocess it spawns -- see docs/profiling.md's
measurement limitations before trusting a process-level number. Day 9 adds
a quantization benchmarking framework (`quantization/`, `python -m
inference_optimizer quantization-benchmark --config
configs/quantization_matrix.yaml`) that runs one Day 6 baseline per
precision/backend combination and compares them. Only llama.cpp GGUF
Q4_K_M vs. Q8_0 (same model/tokenizer/revision, `configs/models/
qwen2.5-0.5b-instruct{,-q8_0}.yaml`) actually completes on this machine;
the three configured vLLM entries (FP16/INT8/INT4) come back `unavailable`
for the same Windows/no-confirmed-CUDA-host reason vLLM has hit since Day 3
-- not three separate failed quantization attempts. GGUF and vLLM
quantization formats are tracked under different `format_family` values
and never presented as interchangeable even when both are casually
"4-bit"; a comparison spanning more than one `backend_type` is marked
`confounded_by_backend`. See docs/quantization.md. Day 10 adds a concurrent
load-testing engine (`loadtest/`, `python -m inference_optimizer load-test
--config configs/load_test.yaml --base-url <running serve instance>`):
closed-loop concurrency sweeps and open-loop arrival-rate sweeps against the
Day 4 API, with hardware-aware concurrency clamping, warmup/steady/cooldown
phases, no retries, and a throughput-vs-p95-latency saturation finding. A
real run found that concurrent requests to this project's single
`llama_cpp.server` instance could return empty completions (175/175 at
concurrency 4) or crash (HTTP 500 on direct reproduction) rather than just
run slower -- a backend concurrency-safety bug, not a performance effect.
Fixed in a same-day follow-up: `LlamaCppBackend.generate_stream`
(`backends/llama_cpp_backend.py`) now serializes requests to the backend
via an `asyncio.Lock`, trading backend-level parallelism for correctness.
A real re-run of the full concurrency matrix `[1,2,4,8,16,32]` against the
fixed backend showed zero empty-output responses at every level.
`RunSummary.empty_output_responses` still makes this visible in every
report so `achieved_throughput_requests_per_second` is never read in
isolation. See
docs/load_testing.md. Day 11 adds a batching benchmarking framework
(`batching/`, `python -m inference_optimizer batching-benchmark --config
configs/batching_matrix.yaml`): per batching configuration it measures
low-concurrency latency (direct `generate_stream()`, no HTTP) and
saturated throughput (a real Day 10-style concurrency sweep against the
Day 4 API, in-process via `httpx.ASGITransport`) separately, validates
configured params against the real server's own startup log, and writes
a comparison table, findings document, and tradeoff plot.
`BackendConfig` gained `llama_cpp_batching`/`vllm_batching`
(`LlamaCppBatchingConfig`: `n_batch`/`n_ubatch`/`n_threads_batch` --
verified this session to be the only batching fields pinned
`llama_cpp.server` 0.3.2 accepts; it has no parallel-slot/continuous-
batching setting at all, and `LlamaCppBackend` already serializes every
request via Day 10's lock regardless. `VLLMBatchingConfig`:
`max_num_seqs`/`max_num_batched_tokens`/`enable_chunked_prefill`, wired
into `vllm_backend.py` but untestable -- same Windows/no-CUDA-host gap).
**A real run surfaced a pre-existing Day 4/10 measurement gap**: Starlette's
`StreamingResponse` withholds HTTP headers until its first body chunk is
ready, so the saturation phase's `ttft_ms`/`latency_ms` (from
`benchmark/client.py`'s `_consume_sse_stream`, reused by
`loadtest/request.py`) measure only the near-instant post-TTFT relay, not
real generation time -- documented, not silently trusted, and left
unfixed this day (a cross-cutting change that would also alter Day 10's
historical numbers). `achieved_throughput_requests_per_second` and the
low-concurrency phase's TTFT/latency are unaffected. See docs/batching.md.
Day 12 adds a context-length/KV-cache benchmarking framework
(`context_length/`, `python -m inference_optimizer context-benchmark
--config configs/context_length_matrix.yaml`): per input-length target
(~128/512/1024/2048/4096 tokens; 4096 needs a second model config,
`qwen2.5-0.5b-instruct-ctx4096.yaml`, `context_limit: 4608`, since the
default is 2048) it measures sequential TTFT/TPOT/latency/failure-rate
directly against the backend, peak process/GPU memory (Day 8's profiler),
and throughput/failure-rate at one fixed concurrency (Day 10's
`run_closed_loop`, same ASGI-in-process pattern as Day 11). `BackendConfig`
gained `llama_cpp_cache` (`LlamaCppCacheConfig`: `enabled`/`cache_type`/
`cache_size_bytes`, verified against `llama_cpp.server.settings
.ModelSettings`'s real fields) for optional prefix-cache experiments, with
three `prompt_mode`s (`unique_per_request`/`repeated_identical`/
`shared_prefix_unique_suffix`) built specifically to tell genuine KV-cache
prefix reuse apart from merely resending identical text. **A real
10-experiment run found decode dominating sequential latency at every
tested length (91-94%, even at 4096 input tokens)** on this CPU-only 0.5B
setup, and found KV-cache reuse helping (1.21x TTFT speedup) only for
byte-identical repeated prompts while actually *hurting* (slower than no
caching) for shared-prefix/distinct-suffix prompts -- traced to this
server's cache saving the entire post-generation KV state on every
request, not just the shared prefix. See docs/context_length.md.
Day 13 adds a rule-based bottleneck diagnostic engine (`diagnostics/`,
`python -m inference_optimizer diagnose`) that reads every completed
Day 6/9/10/11/12 run artifact under `results/`, flattens each into a
`RunEvidence` record (with CPU/GPU usage aggregated directly from a run's
Day 8 `*_resource_samples.csv` when one exists -- the report JSON itself
only stores profiler overhead, not usage), and applies nine deterministic
rules (memory capacity pressure, GPU compute saturation, CPU-bound
processing, prefill-/decode-heavy workload, excessive queueing, low
batching efficiency, throughput saturation, network/client overhead).
Each rule reports `detected`/`not_detected`/`inconclusive` with a
`confidence` only when detected (never from utilization alone -- requires
a second corroborating signal for moderate/strong), cited evidence and
run IDs, and concrete follow-up experiments, kept strictly separate from
any configuration recommendation. **Run against this project's own real
`results/` directory**, it independently re-derives the project's own
documented findings without being told them: decode-heavy (strong, all 10
context-length runs), CPU-bound (moderate, 23 runs), excessive queueing
and low batching efficiency and throughput saturation (all strong, from
the Day 10/11 concurrency sweeps), no VRAM/GPU-compute pressure detected
(this 0.5B CPU-only deployment never stresses the 4 GB GPU), and
network/client overhead always inconclusive by design -- this project's
load tests run over an in-process ASGI transport with no real network hop
to measure. See docs/diagnostics.md.
Day 14 adds a rule-based inference configuration optimizer
(`optimizer/`, `python -m inference_optimizer optimize [--dry-run]`) that
grid-searches a configurable space of quantization/batching/cache/
context/concurrency choices, rejects structurally incompatible
combinations before counting against a `max_combinations` cap, and
measures every surviving candidate with real Day 10 closed-loop runs
(`config.repeats` independent repetitions each) against the real Day 4
API -- never Day 13's past evidence, which this module deliberately keeps
separate (diagnosis vs. configuration selection). The primary objective,
"successful output tokens/sec", is derived exactly from each successful
request's already-measured `output_tokens_per_second * latency_ms/1000`
(recovering its real token count), never estimated. Candidates are
ranked by that objective only among those satisfying the configured
p95-latency/peak-memory/failure-rate constraints; a Pareto frontier is
computed over every completed candidate regardless of feasibility; the
recommendation always states "best observed ... within this tested
search space", never "optimal" beyond it, and when nothing is feasible
the report names every violated constraint and its margin per candidate
instead of staying silent. **A real run against this machine** (2
quantization x 2 batching x 1 cache x 1 context x 2 concurrency = 8
candidates, 4 backend starts, `configs/optimizer_search.yaml`) completed
all 8 candidates, found all 8 feasible, and recommended
`q4_k_m__batch_default__cache_off__ctx_128__c2` at 32.0 successful output
tokens/sec -- the highest of the 8 measured, with a 3-candidate Pareto
frontier. See docs/optimizer.md and reports/week2/report.md.
Day 15 adds a realistic LLM serving workload simulator (`simulator/`,
`python -m inference_optimizer simulate --config configs/simulator.yaml`)
that builds one reproducible traffic trace (`trace_builder.py`: category
mixture over Day 5's existing `Category` literal, Poisson/exponential
open-loop arrivals or closed-loop concurrency, optional periodic bursts,
duration-mode presets, single seeded `random.Random`) and replays it,
byte-for-byte identical, against every config in `configs_to_compare` via
`loadtest.request.issue_request` directly (not Day 10's single-prompt
wrappers), recording full per-request outcomes (TTFT/p95/p99
latency/throughput/queue-wait/category/burst-flag) and both offered and
successful RPS per config. **A real run** (`configs/simulator.yaml`:
open-loop, short duration mode, 2.0 req/s with a 4x burst every 8s,
comparing plain Q4_K_M "baseline" against Q4_K_M + Day 14's recommended
batching "optimized") surfaced a genuine capacity/queueing failure mode
under the burst: both configs saw a 55-64% measured failure rate, traced
to the client-side `max_inflight` semaphore backing up for up to ~150s
behind this machine's single lock-serialized backend, each eventual
failure then showing a near-zero recorded latency because of the
already-documented (Day 11) `StreamingResponse` header-withholding gap --
not a new bug, see docs/simulator.md's full root-cause trace. The
synthetic trace is explicitly never labeled as real user/production
traffic (`SimulatorComparisonReport.synthetic_data_caveat`/
`real_vs_synthetic_caveat`), and the report states exactly where it
differs from real production traffic (hand-tuned distribution, small
fixed prompt pool, no real-user behavior, single-process scaling).
Day 16 adds output-quality evaluation (`evaluation/`, `python -m
inference_optimizer evaluate --config configs/evaluation.yaml`): a versioned
20-example dataset (`data/eval/eval_v1.jsonl`, 4 each of qa/
structured_extraction/math_reasoning/coding/summarization) scored with
task-appropriate metrics (exact match, JSON validity+match, a sandboxed
`assert`-test pass rate, optional ROUGE-L), deterministic generation
(`temperature=0, seed=42`), Wilson/normal-approximation confidence
intervals, and a reference-vs-candidate regression comparator that only
ever concludes `regression`/`inconclusive`/`no_regression_detected` from
explicit threshold/CI rules -- never from outputs merely looking similar.
**A real run** (`q8_0` reference vs. `q4_k_m` candidate, same
model/tokenizer/revision as Day 9's quantization matrix) found identical
accuracy on 4/5 tasks, including both precisions making the same wrong
answer on one `qa` example, and a differing-but-overlapping summarization
score; every task's verdict was `inconclusive` (n=4/task is below the
reliability floor), not a claim of preserved quality. See
docs/evaluation.md.
Day 17 extends Day 14's `optimizer/` with an optional output-quality gate
(`optimizer/quality.py`, `quality:` section in `configs/optimizer_search.
yaml`) that reuses Day 16's evaluation pipeline unchanged: quality is a
property of (model config, backend, dataset version, generation settings)
only, so it is evaluated once per distinct `quantization_choices` entry --
never once per candidate -- and cached under a sha256 identifier of those
exact immutable inputs (`quality_cache_key`), never silently reused for a
different configuration. A quantization choice whose evaluation is
unavailable, or whose reference has no completed evaluation, is always
excluded, never defaulted to passing. Per-task-type metrics (exact-match
accuracy, JSON-match accuracy, coding pass rate, ROUGE-L) are never
combined into one quality score (heterogeneous scales); quality instead
gates feasible-candidate membership (merged into the existing performance
`ConstraintCheck`) and contributes a plain violation-count axis to the
Pareto frontier, never a fabricated weighted number. **A real run**
(`configs/optimizer_search.yaml`'s 8-candidate q4_k_m/q8_0 search, quality
gate against `data/eval/eval_v1.jsonl`, reference `q8_0`) ran the quality
gate exactly twice, reproduced Day 16's measured scores exactly under
identical deterministic settings, found both quantization choices'
quality gates `satisfied=True`, and kept the Day 14 recommendation
(`q4_k_m__batch_default__cache_off__ctx_128__c2`, 32.0 successful output
tokens/sec) -- now with quality explicitly checked, not merely unexamined.
See docs/optimizer.md's Day 17 section.
Day 18 adds reliability/fault-injection testing: `api/concurrency.py`'s
`ConcurrencyLimiter` gained a bounded-queue `admission_mode` alongside
Day 10's reject-immediately default (`ApiSettings.admission_mode`/
`max_queue_size`/`max_queue_wait_seconds`); `api/app.py` gained a
pre-admission context-limit guard (approximate chars/token estimate,
`422`) and an opt-in `api/memory_guard.py::MemoryGuard` pre-admission
memory-pressure check (`503`, real `psutil` reading, disabled by default);
`exceptions.py` gained `ResourceExhaustedError` (503). New `reliability/`
package (`config`/`fault_backend`/`models`/`runner`/`persistence`/
`findings`) drives the real FastAPI app in-process over
`httpx.ASGITransport` against a controllable `FaultInjectingBackend`
double through all ten Day 18 fault scenarios (backend not responding,
timeout, worker crash, excessive concurrency under both admission modes,
invalid input, context-limit overflow, partial streaming, client
cancellation, memory pressure, restart/recovery) plus a healthy baseline,
via `python -m inference_optimizer reliability-test`. 40 new automated
tests (mocked backend) across `test_concurrency_queue.py`,
`test_reliability_fault_backend.py`, `test_api_reliability.py`,
`test_reliability_runner.py`; a safe, bounded real-backend check
(opt-in, `RUN_REAL_BACKEND_TESTS=1`) lives in
`tests/integration/test_reliability_real.py`. **A real run** against
`configs/reliability.yaml` found every pure-fault scenario fails exactly
as designed with zero hangs, `excessive_concurrency_queue` recovered more
requests than reject mode under an identical burst (4/10 vs. 2/10, after
retuning `queue_max_wait_seconds` once the original value proved shorter
than the fixture's own service time), and `backend_restart_recovery` went
from 100% failure during the simulated fault window to 100% success
after a controlled restart, with a measured time-to-first-success. See
docs/reliability.md.
Day 19 replaces Day 4's hand-rolled Prometheus text exposition
(`api/metrics.py`) with real `prometheus_client` Counters/Histograms/
Gauges, one `CollectorRegistry` per `Metrics()`/`create_app()` instance
(never the global default registry, since this project's own test suite
calls `create_app()` many times per process). `/metrics` now emits real
histogram buckets for request duration and TTFT, so percentiles come from
`histogram_quantile()` over real data instead of Day 4's sum/count mean.
Output tokens are an approximate (whitespace-based, `benchmark/
token_counter.py`'s `WhitespaceApproxCounter`) histogram per endpoint;
its built-in `_sum` series doubles as the cumulative-token counter for
throughput (`rate(..._sum[5m])`) rather than a separate, duplicate Counter.
Queue depth (from Day 18's `ConcurrencyLimiter.queued`) and in-flight count
are Gauges updated in the request middleware; backend health is a Gauge
updated on every `/health` call; CPU/GPU gauges reuse `profiler/sampler.py`
's `sample_resources()`, refreshed once per `/metrics` scrape (pull, not a
background thread) -- any unreadable field (no GPU, a psutil error) is left
unset, never a fabricated 0. Every label is drawn from a small closed set
fixed in code (method/path/status/endpoint/outcome/a bounded `error_type`
enum/backend_type) -- never a request ID or raw prompt, verified by a
dedicated test. New `monitoring/` directory (`prometheus.yml`, Grafana
provisioning + an `inference_optimizer.json` dashboard with real
`histogram_quantile()` panels) and a root `docker-compose.yml` run
Prometheus+Grafana scraping a host-run `serve` process via
`host.docker.internal` (the service itself stays out of the container,
given this project's already-fragile Windows/pinned-wheel/GGUF setup).
12 new tests in `tests/unit/test_metrics.py`, all passing; full suite
`pytest tests/unit -q` -> 384 passed, 3 pre-existing unrelated failures.
**Docker Desktop's engine was not running this session**, so live
container scrape verification against Prometheus was not performed --
documented as not run, with exact commands to do it, rather than assumed.
See docs/monitoring.md.
Day 20 adds reproducible benchmark regression detection (`regression/`,
`python -m inference_optimizer regression-check --baseline-report <path>
--candidate-report <path>`). Reuses Day 6's `RunMetadata.run_id` (a uuid4
minted once, never mutated) as the immutable run identifier -- no new ID
scheme needed. Refuses to compare two incompatible `BaselineReport`s
(model/hardware/workload/backend-version/sampling-config mismatch, CLI
exit 3) before computing anything. For compatible pairs, compares
throughput/TTFT/TPOT (p50) and latency (**p95** specifically, per the
brief) with absolute + percent change against configurable thresholds
(`configs/regression.yaml`). A threshold crossing alone is never enough to
call it a regression: `regression_confirmed` additionally requires the
baseline to have >= 2 repeats and the percent change to exceed a
configurable multiple of the baseline's own repeat-to-repeat coefficient
of variation (reusing Day 7's `report/variability.py` unchanged) --
otherwise it's reported as `inconclusive`, distinguishing a statistically
supported regression from ordinary benchmark noise (see docs/regression.md).
Writes Markdown + JSON reports; CLI exits 2 for a confirmed regression, 3
for incompatible runs. 12 new tests in `tests/unit/test_regression.py`
(threshold logic + incompatible-comparison cases), all passing; full suite
`pytest tests/unit -q` -> 396 passed, same 3 pre-existing unrelated
failures. New `.github/workflows/ci.yml` (CPU-only: ruff, mypy, full mocked
test suite, plus `scripts/ci_regression_smoke.py`'s mock-server CLI exit-code
smoke check) and `.github/workflows/gpu-benchmark.yml`
(`workflow_dispatch`-only, `runs-on: [self-hosted, gpu]` -- never runs on
standard CI, queues harmlessly with no such runner registered). See
docs/regression.md.
Day 21 runs the Week 3 validation campaign on this hardware: no new
source module, reuses Day 14's optimizer grid (the only module that can
vary `BackendConfig` batching at all), Day 15's simulator, Day 16/17's
eval results, and Day 18's reliability suite unchanged. Reference = Day
6's `configs/baseline.yaml`; "best eligible optimized" = Day 14/17's real
recommendation, which Day 11's own docs already establish is llama.cpp's
compiled default -- confirmed this session with a direct byte-identity
check (3 fixed prompts, `temperature=0.0`, identical output both configs).
A real concurrency sweep (1/4/8/16/32, `configs/week3/validation.yaml`,
zero failures throughout) found no throughput difference between
reference and optimized exceeding measured repeat-to-repeat noise at any
level, per Day 20's own CV-based logic. Day 15's mixed-workload+burst
comparison found a 45.45% failure rate on both configs, root-caused to
`long_context_qa` prompts exceeding the deployed model's 2048-token
context limit (Day 18's guard) -- config-independent, a workload/model
mismatch, not a capacity failure. **Central finding, stated plainly: this
campaign found no statistically supported performance improvement from
the optimizer's recommendation over the plain reference.** Full suite
`pytest tests/unit tests/integration -q` -> 419 passed, same 3
pre-existing unrelated failures, 2 skipped. See `WEEK3_REPORT.md` for the
comparison table, readiness review, and reproduction commands.
Day 22 adds a Streamlit dashboard (new `dashboard/` package, `python -m
inference_optimizer dashboard`, needs the pre-existing `dashboard` extra
-- streamlit+plotly). There is no experiment database in this project
(checked); it reads only the result/report files every earlier day's CLI
already writes under `results/`/`reports/`, via a fixed glob-pattern
registry (`discovery.py`). `loaders.py` is the only file touching
benchmarking-domain schemas directly (`BaselineReport`, Day 14's
`OptimizerReport`, Day 9's quantization CSV, etc.) and returns typed,
None-safe views; `app.py` (the Streamlit script) imports only
`inference_optimizer.dashboard.*` and the read-only hardware detector --
never `benchmark/`/`baseline/`/`optimizer/` directly, keeping dashboard
code separate from benchmarking logic. All 10 brief sections (system
overview, experiment selector, KPIs, latency distribution, latency-vs-
throughput, quantization comparison, resource utilization, quality-vs-
performance, Pareto frontier reusing Day 14's own frontier unchanged, and
exports of already-existing files) render against this machine's real
results with zero fabricated values -- missing data shows "N/A", never a
guessed number. 22 new smoke tests in `tests/unit/test_dashboard_loaders.py`
(real-data cases against actual files on this machine, zero skips, plus
missing/malformed-input cases), full suite `pytest tests/unit
tests/integration -q` -> 441 passed, same 3 pre-existing unrelated
failures, 2 skipped. The app itself was also smoke-tested by actually
launching `streamlit run` and confirming HTTP 200 with no traceback, not
just at the loader layer. See docs/dashboard.md.
Day 23 adds an experiment management API (new `experiment_api/` package,
`python -m inference_optimizer experiment-api`, default port 8100) -- a
separate FastAPI service from `serve`'s inference API, with nine endpoints
(models/backends/configs listing, start/status/list/metrics/compare/
recommended-config/cancel). Every experiment is a real child OS process
(`asyncio.create_subprocess_exec` running one of the nine already-built CLI
subcommands, fixed argv, never a shell string) -- never an in-process
FastAPI background task, per the brief. `security.py` restricts
`config_path` to a real `.yaml` file inside `configs/` (blocks `../`
traversal) before building that argv. `ExperimentRunner` bounds job
concurrency with `max_concurrent_jobs` worker tasks pulling from a bounded
queue (429 when full) and serializes every GPU-using experiment type
through one shared `asyncio.Lock` regardless of that bound -- this
machine's single GPU can't run two such jobs at once unless a caller
explicitly sets `gpu_exclusive: false`. No experiment database exists
(same as Day 22); status persists as one atomically-written JSON file per
experiment under `results/experiments/<id>/status.json`. Metrics reuse Day
22's `dashboard.loaders` and comparison reuses Day 20's real
`check_compatibility` rather than re-parsing/re-deriving either; the
recommended-config endpoint reads Day 14/17's own recommendation
unchanged. The Streamlit dashboard gained a "Live experiments" section
talking to this API over plain HTTP only (`dashboard/experiment_client.py`
-- never imports `experiment_api` directly), consistent with Day 22's
dashboard/benchmarking-logic separation. 18 new tests (16 lifecycle/
security/registry/GPU-exclusivity tests against mocked subprocess
commands, plus 2 real-uvicorn-server dashboard-client tests); full suite
`pytest tests/unit tests/integration -q` -> 459 passed, same 3
pre-existing unrelated failures, 2 skipped. See docs/experiment_api.md.
Day 24 containerizes the engine: `docker/api.Dockerfile` (CPU control
plane, shared by both `serve` and `experiment-api` -- same image, two
compose services, different CMD), `docker/api.gpu.Dockerfile` (NVIDIA
CUDA variant, explicitly marked UNTESTED -- no CUDA host exists in this
environment, same documented gap as vLLM since Day 3/9; this image only
gives llama.cpp's existing backend GPU offload, never makes vLLM usable),
`docker/dashboard.Dockerfile` (Day 22's dashboard). `docker-compose.yml`
now runs `api`/`experiment-api`/`dashboard` by default plus
`prometheus`/`grafana` behind an opt-in `monitoring` profile;
`docker-compose.gpu.yml` is an override adding the NVIDIA device
reservation (also untested here). Named volumes (`results_data`/
`reports_data`) persist experiment output across container recreation;
the GGUF model cache and `configs/` are host bind-mounts, never baked
into an image, and no HF token or secret is ever baked in either --
passed at runtime only. `experiment_api/runner.py`'s `stop_workers()` was
extended this session to actually terminate (SIGTERM then SIGKILL after a
timeout) any still-running benchmark subprocess and mark it cancelled
*before* cancelling its wrapping asyncio task -- the real "clean shutdown
procedure for benchmark workers" the brief asked for, verified by a new
test (`test_shutdown_terminates_running_subprocess`). A new `/health`
endpoint was added to `experiment_api`'s app for its Docker healthcheck.
Docker Desktop's engine, not running at session start, was started and
confirmed live; the CPU `api` and `dashboard` images were actually built
and the full `docker compose up` stack was started and health-checked --
see docs/deployment.md for the exact commands and results, and
PROGRESS.md's Day 24 entry for anything that could not be verified. Full
suite `pytest tests/unit tests/integration -q` -> 460 passed, same 3
pre-existing unrelated failures, 2 skipped.
Day 25 adds an end-to-end automated benchmark experiment suite
(`experiment_suite/`, `python -m inference_optimizer experiment run
--config configs/full_experiment.yaml`, a nested Typer sub-app) that
orchestrates existing, already-tested day modules per configured
quantization choice -- real readiness/config validation (hardware +
every referenced model config/workload/GGUF path actually checked to
exist), Day 6's baseline (warmup + workload + Day 8 profiling), a Day
14-pattern closed-loop concurrency sweep (`experiment_suite/sweep.py`,
new), optional Day 16 quality evaluation with a reference-vs-candidate
regression comparison, then a recommendation ranked by measured
throughput (falling back to baseline throughput when the sweep is
disabled/unavailable, `metrics_source` says which) among choices
satisfying configured p95-latency/failure-rate constraints. Adds no new
measurement logic of its own -- every number comes from an already-built
day's own function. A per-choice `try`/`except` means one bad
quantization config never aborts the rest of the run (failure recovery);
`--resume` reloads a run's persisted `state.json` (atomic write-then-
rename, same pattern as Day 23's experiment store) and skips any choice
already `completed`, retrying `failed` ones. Every stage starts and stops
its own backend in its own `try`/`finally`, so nothing is left running
once a choice returns (clean shutdown, by construction, not a new
mechanism). `--dry-run` shows readiness + the per-choice stage plan with
no backend started. **A real run** of the new, deliberately tiny
`configs/full_experiment_smoke.yaml` (1 quantization choice, 2 workload
samples, 1 warmup/repeat, a 2-level sweep, no quality eval) completed in
seconds against the real GGUF checkpoint on this machine and recommended
its only choice; a `--resume` rerun against the same `run_id` confirmed
in ~2.5s that the completed choice was skipped, no new backend started.
`configs/full_experiment.yaml` (both real quantization choices, a
6-level sweep, quality eval) was validated via `--dry-run` only and
deliberately **not run for real this session**, per the brief's "Do not
perform the full expensive benchmark suite automatically unless resources
permit." A unit test building the suite's own recommendation logic with
the sweep disabled caught a real integration gap before any live run hit
it (no recommendation possible with zero sweep data for every completed
choice) -- fixed by adding a baseline-throughput fallback. 10 new tests in
`tests/unit/test_experiment_suite.py` (config validation, readiness,
dry-run, happy path, resume-skip, one-choice-failure-does-not-abort),
all against a fake backend, no real subprocess/model/network call. Full
suite `pytest tests/unit tests/integration -q` -> 470 passed, same 3
pre-existing unrelated failures, 2 skipped. See docs/experiment_suite.md.
