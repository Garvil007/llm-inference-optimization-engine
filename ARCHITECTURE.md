# Architecture

## Module map (Day 1)

```
src/inference_optimizer/
├── __main__.py          python -m inference_optimizer entry shim
├── exceptions.py         InferenceOptimizerError hierarchy
├── hardware/
│   ├── models.py         pydantic models: CPUInfo, MemoryInfo, GPUInfo, DiskInfo,
│   │                      SoftwareInfo, HardwareReport
│   └── detector.py       probing functions (detect_cpu/memory/gpu/disk/docker)
├── config/
│   └── settings.py       pydantic-settings Settings + get_settings()
├── logging/
│   └── setup.py          structlog configuration (console or JSON renderer)
└── cli/
    └── main.py            typer app; `hardware-info` command
```

## Key decisions

**pydantic-settings for config.** The project already needs pydantic for the
hardware report's structured JSON output, so pydantic-settings adds typed env
parsing (required-field errors, type coercion, `.env` support) without a new
dependency family. `get_settings()` is not cached — settings are cheap to
build and tests mutate env vars per-case, so a cached singleton would make
tests order-dependent.

**GPU detection: pynvml first, nvidia-smi fallback.** `pynvml` gives structured
data (no text parsing) and lives behind the optional `gpu` extra, so most dev
environments won't have it installed. `detect_gpu()` tries it first and falls
back to parsing `nvidia-smi --format=csv`, which only requires the NVIDIA
driver (not the full CUDA toolkit) — this is why the dev machine, which has
the driver but not `pynvml` installed, is correctly detected via the fallback
path. If neither path finds a GPU, `GPUInfo.available=False` is returned, never
an exception — hardware-info must work on CPU-only machines.

**Every hardware probe degrades, never raises.** Missing binaries, timeouts,
and permission errors are caught per-probe and logged as warnings; the field
is left `None`/`False`. `detect_hardware()` only raises
`HardwareDetectionError` for a genuine programming bug — environmental
absence is expected and must not crash the CLI.

**structlog over stdlib logging directly.** Gives structured key-value
logging with a one-line switch between human-readable console output (dev)
and JSON (CI/log collectors), via `INFERENCE_OPTIMIZER_LOG_JSON`.

**typer over argparse for the CLI.** Declarative options/help with minimal
boilerplate; the project will likely grow more subcommands (benchmark, serve,
report) over the next 27 days, and typer scales to that without rewriting the
argument-parsing layer.

**`click` pinned to `<8.2`.** `typer==0.12.5` crashes on boolean
`--flag/--no-flag` options under `click>=8.2` (`TypeError: Secondary flag is
not valid for non-boolean flag`) — a known upstream incompatibility, found by
actually running the CLI, not by unit tests. Pinned in `pyproject.toml` rather
than worked around in application code.

**Windows subprocess calls use `shell=True` conditionally.** `docker` and
`nvidia-smi` resolved via `shutil.which` can point at a `.cmd`/`.bat` shim on
Windows, which `CreateProcess` can't exec directly (`WinError 193`).
`detect_docker`/`_detect_gpu_via_nvidia_smi` pass `shell=True` only when
`sys.platform == "win32"`; POSIX systems are unaffected.

**Package named `logging/`, not `log/`.** Python 3 uses absolute imports by
default, so `import logging` inside `inference_optimizer/logging/setup.py`
correctly resolves to the stdlib module, not itself — verified by running the
test suite and CLI rather than assumed.

## Module map (Day 2 additions)

```
src/inference_optimizer/backends/
├── models.py              ModelConfig, BackendConfig, HealthStatus, GenerationResult,
│                            GenerationParams, LlamaCppModelSource, VLLMModelSource
├── base.py                 InferenceBackend ABC (model_info, health_check,
│                            generate_stream, generate, start/stop, async context manager)
├── llama_cpp_backend.py    LlamaCppBackend: subprocess-manages llama_cpp.server
├── vllm_backend.py         VLLMBackend: hardware-gated scaffold, same HTTP contract
├── registry.py             create_backend(backend_type, model_config, backend_config)
└── config_loader.py        load_model_config(path) -> ModelConfig from YAML

configs/models/qwen2.5-0.5b-instruct.yaml   model identity + both backends' sources
```

## Key decisions (Day 2)

**Every backend is an OpenAI-compatible HTTP client, not an in-process library
call.** `LlamaCppBackend` launches `python -m llama_cpp.server` as a subprocess
and talks to its `/v1/chat/completions` over `httpx`; `VLLMBackend` does the
same against `vllm.entrypoints.openai.api_server`. Both backends are therefore
interchangeable from the caller's point of view (same request/response shape),
which is what later benchmarking days need — swapping backends means swapping
one factory call, not rewriting the client. The cost is one extra process
hop vs. an in-process `Llama()` call; acceptable since benchmarking day will
measure realistic server-serving numbers anyway, not raw library overhead.

**Model chosen: Qwen2.5-0.5B-Instruct.** Apache-2.0, tokenizer/base repo
`Qwen/Qwen2.5-0.5B-Instruct`, GGUF from `Qwen/Qwen2.5-0.5B-Instruct-GGUF`
@ `9217f5db79a29953eb74d5343926648285ec7e67` (quant Q4_K_M, ~491 MB,
downloaded and verified this session). Small enough to run on CPU or the
4 GB VRAM GPU detected Day 1; real generations were produced and checked
for factual correctness (see PROGRESS.md).

**Real bug found and fixed: subprocess stdout pipe deadlock.** The first
`backend-status` run against the real server hung for the full 60s startup
timeout and failed. Root cause: `llama_cpp.server` prints a large chat-template
dump to stdout at startup; nothing was draining the `asyncio.subprocess.PIPE`
concurrently, so the OS pipe buffer filled and blocked the subprocess before
it ever reached "Uvicorn running". Fixed by spawning a background
`_pump_output()` task immediately after `create_subprocess_exec` in both
`LlamaCppBackend` and `VLLMBackend`, which continuously reads stdout into a
bounded tail buffer (used for error messages on crash). This was only
findable by actually running the backend against a real server — the mocked
unit tests never spawn a subprocess and would never have caught it.

**vLLM backend is gated, not simulated.** `VLLMBackend._check_hardware_support()`
reuses Day 1's `detect_hardware()` to fail fast with a specific message
(wrong OS, no GPU, or package not installed) before ever attempting a
subprocess launch. On this Windows/no-confirmed-CUDA machine this always
raises `UnsupportedHardwareError`, which the CLI surfaces as a clean exit 1 —
verified this session (`backend-status --backend vllm`), and this is the
*correct* outcome per the Day 2 brief ("enabling actual execution only when
hardware and dependencies support it"), not a defect.

**llama-cpp-python installed from a prebuilt wheel index, not PyPI sdist.**
`pip install llama-cpp-python` tries to compile from source via CMake, which
fails on this machine (no C/C++ compiler installed). Installed instead from
`https://abetlen.github.io/llama-cpp-python/whl/cpu`, which ships a prebuilt
CPU wheel for this Python/platform combination. Documented in `pyproject.toml`
and README so a fresh clone doesn't hit the same build failure blind.

**Streaming tested with `httpx.MockTransport`, not a fake server process.**
Unit tests inject a mocked `httpx.AsyncClient` directly into `backend._client`
and assert against synthetic SSE bodies shaped like the real server's output
(captured from the actual running server this session). This avoids spawning
real subprocesses in the unit suite while still exercising the exact SSE
parsing path (`data: {...}` chunks, `[DONE]` sentinel) that real traffic uses.
The one real-subprocess path is `tests/integration/test_llama_cpp_smoke.py`,
skipped by default and opt-in via `RUN_REAL_BACKEND_TESTS=1`.

## Module map (Day 3 additions)

```
src/inference_optimizer/api/
├── schemas.py       GenerateRequest, GenerateResponse, ModelInfo, HealthResponse, ErrorResponse
├── config.py          ApiSettings (env prefix INFERENCE_OPTIMIZER_API_), get_api_settings()
├── concurrency.py     ConcurrencyLimiter / AdmissionRejected -- bounded admission, no queueing
├── metrics.py          Metrics -- hand-rolled Prometheus text exposition
└── app.py               create_app(settings, backend) -- FastAPI factory, routes, middleware
```

## Key decisions (Day 3)

**`create_app(settings, backend)` keeps the backend out of FastAPI's hands.**
Production (`serve` CLI command) passes `backend=None` and the `lifespan`
builds a real one via the Day 2 `create_backend`/`load_model_config`
functions -- unchanged. Tests pass a fake `InferenceBackend` directly, so
the API test suite (`tests/unit/test_api.py`, 15 tests) never spawns a real
subprocess. `api/app.py` has zero `import` of `llama_cpp_backend` or
`vllm_backend` by name; it only knows the `InferenceBackend` ABC.

**Bounded concurrency admission, not a queue.** `ConcurrencyLimiter` is a
plain counter guarded by `asyncio.Lock`, not `asyncio.Semaphore` -- asyncio's
`Semaphore` has no non-blocking try-acquire, and a queued semaphore would let
request latency grow unbounded under load instead of giving callers a fast,
explicit 429. For the streaming route specifically, admission is acquired
*before* `StreamingResponse` is constructed (not inside the generator):
once ASGI streaming starts, status 200 is already committed, so an
`AdmissionRejected` raised mid-generator could never surface as a 429.

**Streaming timeout is per-chunk, not one `wait_for` around the whole
generator.** `asyncio.wait_for(stream.__anext__(), timeout=remaining)` is
called on every chunk against a shared wall-clock deadline, so a stream that
keeps producing tokens past its total time budget is still cut off -- a
single outer `wait_for` around the entire async-for loop would not time out
a generator that's still actively yielding. Since HTTP status can't change
after streaming starts, a timeout or backend error mid-stream is surfaced as
one `data: {"error": ...}` SSE event, not an HTTP error code.

**Metrics are hand-rolled, not `prometheus_client`.** Three counters/gauges
(`requests_total`, `request_duration_seconds_{sum,count}`,
`requests_in_flight`) don't justify a new dependency; `Metrics.render_prometheus()`
emits the standard text exposition format directly so `/metrics` is
Prometheus-scrapeable without the library.

**Real bug found and fixed: llama-cpp-python's newer prebuilt wheel crashes
on this CPU.** Verifying end-to-end against the real server (not just the
mocked API tests) surfaced `OSError: [WinError -1073741795]`
(`STATUS_ILLEGAL_INSTRUCTION`) inside `llama_backend_init()` with
`llama-cpp-python` 0.3.38 (the version `>=0.3,<0.4` resolved to today) on
this AMD Ryzen 7 5800H. `llama-cpp-python==0.3.2` from the same wheel index
runs cleanly and served real completions and streams this session. Pinned
exactly in `pyproject.toml`'s `serving` extra with a comment explaining why
-- this is exactly the kind of thing that's only findable by actually
running inference, not by any mocked test, per the project's "never claim
inference works unless a real response was generated" rule.

## Module map (Day 4 additions)

```
src/inference_optimizer/benchmark/
├── models.py          RequestObservation, MetricStats, BenchmarkSummary, BenchmarkResult
├── token_counter.py     TokenCounter protocol, HFTokenizerCounter, FixedTokenCounter,
│                          WhitespaceApproxCounter
├── aggregate.py          summarize() -- percentile/stddev math + aggregation policies
└── client.py              BenchmarkClient, clock-injectable _consume_sse_stream

docs/benchmarking.md   metric definitions (TTFT/TPOT/inter-token latency/throughput/
                         end-to-end latency) and aggregation policies
```

## Key decisions (Day 4)

**Exactly 3 clock samples per request, never one per SSE chunk.** A
streaming chunk is not a token -- llama.cpp/vLLM's deltas are arbitrary text
fragments. `_consume_sse_stream` samples `time.perf_counter()` only at
request start, first non-empty content, and stream end. TPOT is derived
arithmetically from those 3 samples plus a token count
(`(latency_ms - ttft_ms) / (token_count - 1)`), not from per-chunk
timestamps -- this system explicitly does not measure true inter-token
latency (the per-token-gap distribution), and docs/benchmarking.md says so
rather than letting TPOT be mistaken for it.

**Token counting prefers the real model tokenizer over chunk/word
counting.** `HFTokenizerCounter` loads the actual model's tokenizer (HF
`tokenizers` library, lazy, degrades to `method="unavailable"` on any
failure rather than raising) and counts real token IDs on the concatenated
output text. `FixedTokenCounter`/`WhitespaceApproxCounter` exist for tests
and as an explicit fallback, respectively -- every `RequestObservation`
carries which method actually ran, so an estimate is never silently
presented as a measurement.

**The SSE-parsing core is clock-injectable and httpx-independent.**
`_consume_sse_stream(lines: AsyncIterator[str], clock: Callable[[], float])`
takes a plain async iterator, not an httpx response -- `BenchmarkClient`
wires in `response.aiter_lines()` and `time.perf_counter` for real runs, and
tests inject a fake clock (a predetermined sequence of values) plus a
canned line sequence, making every timing assertion in
`tests/unit/test_benchmark_client.py` exact and deterministic with zero
real `asyncio.sleep` calls anywhere in the suite.

**Aggregation policies are explicit, not implicit in the math.**
`aggregate.py`'s module docstring states the warmup-exclusion, failed-
request, missing-token-count, percentile (linear interpolation, numpy's
default method), and stddev (sample, ddof=1) policies in full, mirrored in
docs/benchmarking.md -- per the brief's explicit "define clear policies"
requirement.

**Real bug found and fixed: installing `tokenizers` reopened the Day 1
click/typer bug.** `pip install tokenizers` pulled in `huggingface-hub`,
which requires `click>=8.4.2`, silently upgrading past the `<8.2` pin typer
needs (same `TypeError: Secondary flag is not valid for non-boolean flag`
failure mode as Day 1). Fixed by re-pinning `click<8.2,>=8.1` immediately
after installing the `benchmark` extra; this is a real, currently
unresolved tension between the `benchmark` extra's dependency tree and the
CLI's click pin, noted in PROGRESS.md rather than hidden.

## Module map (Day 5 additions)

```
src/inference_optimizer/workload/
├── models.py       PromptRecord, WorkloadManifest
├── dataset.py         JSONL load/save
├── generator.py         generate_dataset() -- categories x tiers x variants,
│                          tokenizer-aware padding
├── validator.py          validate_dataset() -- errors vs. warnings
├── sampler.py             sample_records() -- seeded, reproducible
└── manifest.py             build_manifest()/save_manifest() -- sha256 provenance

data/workloads/prompts_v1.jsonl + .manifest.json   version-controlled dataset deliverable
docs/workload.md   categories/tiers, reproduction steps, clamping policy
```

## Key decisions (Day 5)

**Padding never touches the footer.** Every prompt is `header + padding +
footer`; padding only adds/removes whole filler units (a coarse paragraph,
then a fine sentence for precise top-up). The footer -- the actual
question/instruction/record -- is built once and never trimmed, so no
amount of length-targeting can corrupt the task itself.

**The 2048-token input tier is clamped to the model's real context budget,
not generated at the raw label.** `effective_target = min(input_label,
context_limit - output_target - safety_margin)`, which is 1760 for this
model's 2048-token context with a 256-token output target. Generating a
literal 2048-token prompt would leave zero room for any output. `models.py`
keeps `input_length_target` (the categorical label from the brief) and
`input_tokens_measured` (the real tokenizer count) as two separate fields
specifically so this clamping is never hidden -- the same
target-vs-observed discipline Day 4 applies to output tokens.

**Token counting is reused from Day 4, not duplicated.** `generator.py`
takes any `inference_optimizer.benchmark.token_counter.TokenCounter` (the
same protocol the benchmark client uses) -- `HFTokenizerCounter` for real
generation, `WhitespaceApproxCounter` for offline/deterministic tests. One
counting abstraction serves both benchmarking and workload generation.

**Validation separates errors from warnings.** Structural/safety problems
(duplicate ids, empty prompts, zero token counts, exceeding the model's
context budget) are errors; a measured length far from its target is a
warning -- because a user-provided dataset (the brief's "option to use
user-provided datasets") may legitimately not hit exact target lengths
without being unusable for benchmarking.

**Sampling uses a private seeded `random.Random`, never the global
`random` module.** `sample_records(records, count, seed, ...)` is a pure
function of its inputs -- the same call always returns the same sequence,
independent of what else in the process has consumed randomness, verified
this session by running the real CLI command twice with the same seed and
getting identical output.

**All prompt content is original.** Headers, filler paragraphs, and
footers (questions/instructions/records) were written for this project --
no existing dataset, benchmark suite, or licensed corpus is used anywhere
in `generator.py`, per the brief's explicit instruction to avoid
copyrighted or restricted datasets.

## Module map (Day 6 additions)

`src/inference_optimizer/baseline/`:
- `models.py` — `RunMetadata`, `SoftwareVersions`, `MemorySample`,
  `RepeatResult`, `BaselineReport`.
- `config.py` — `BaselineConfig` (pydantic, YAML-loaded via
  `load_baseline_config`), the schema behind `configs/baseline.yaml`.
- `metadata.py` — `collect_run_metadata`: git commit hash, installed
  package versions, full `HardwareReport`, model/backend config snapshots.
- `resources.py` — `sample_memory`: process RSS (`psutil`) + GPU memory
  used (`pynvml`), both degrading to `None`/`"unavailable"` on failure.
- `runner.py` — `run_baseline`: the orchestration itself (readiness,
  warmup, fixed-workload repeats, JSONL/JSON/CSV output).

## Key decisions (Day 6)

**Drives the `InferenceBackend` directly, not through the Day 3 HTTP API.**
A baseline run's job is to answer "does this actually work end-to-end and
how fast," so it shouldn't need a second process (`serve`) already running.
`_run_one_against_backend` in `runner.py` reimplements the same
three-clock-sample policy as `benchmark/client.py`'s `_consume_sse_stream`
(start / first non-empty chunk / completion) but over the backend's own
`AsyncIterator[str]` chunks directly -- genuinely simpler than Day 4's
version (no SSE line/JSON parsing needed), so this is deliberately not
sharing code with `_consume_sse_stream` rather than forcing a coupling
between the two contexts.

**"Fixed workload" = sample once, reuse every repeat.** `sample_records()`
is called a single time before the repeat loop; the same prompts, in the
same order, feed every one of the `repeats` passes. This isolates what
varies between repeats to the backend's own run-to-run variance, not the
input -- the thing a baseline is supposed to characterize.

**Unavailable backend writes nothing.** If `backend.start()` raises or
`health_check()` reports unhealthy, `run_baseline` returns immediately with
`BaselineReport.status="unavailable"` and the real exception text as
`unavailable_reason` -- before `output_dir` is even created. No
observation/aggregate file exists for a run that never actually measured
anything, so a later reader can't mistake "the run failed" for "the run
measured near-zero latency."

**Reuses Day 4's `summarize()`/`RequestObservation`/`BenchmarkSummary`
unmodified.** The per-request measurement contract and aggregation policies
(warmup exclusion, failure handling, missing-token-count handling,
percentile method, stdev) don't change just because requests now come from
a direct backend call instead of an HTTP stream -- same functions, called
with a different data source.

**GPU memory is a whole-device reading, documented as such.** `pynvml`'s
`nvmlDeviceGetMemoryInfo` reports total device memory in use, not this
process's share. Confirmed on the real run (docs/baseline.md): since the
llama.cpp backend here is CPU-only, the sampled GPU numbers reflect
unrelated GPU activity on the machine, not the backend's own consumption --
reported as "GPU memory in use on this machine" rather than mislabeled as
the backend's footprint.

**`token_counter`/`backend_factory` are optional constructor parameters on
`run_baseline`**, mirroring `BenchmarkClient`'s injectable `http_client` --
lets tests exercise the full orchestration (readiness/warmup/repeats/file
writing) against a `FakeBackend` and `FixedTokenCounter`, with no real
subprocess, model, or tokenizer download.

## Module map (Day 7 additions)

`src/inference_optimizer/report/`:
- `models.py` — `RawObservationRecord`, `ValidationResult`,
  `VariabilityStat`, `RunFlag`, `ComparisonNote`, `ReportData`.
- `parser.py` — `load_baseline_report`/`load_raw_observations`: reads real
  Day 6 artifacts back into typed objects.
- `validate.py` — `validate_aggregates`: recomputes `BenchmarkSummary` from
  raw observations via Day 4's `summarize()` and diffs against the stored
  aggregate.
- `variability.py` — `compute_variability`: repeat-to-repeat mean/stddev/
  coefficient-of-variation per metric.
- `flags.py` — `compute_flags`: incomplete/failed/mismatched/contended/
  non-comparable quality flags.
- `comparison.py` — `build_comparisons`: internal-consistency checks only
  (no external SLA exists yet).
- `plots.py` — `generate_distribution_plots`: matplotlib Agg histograms.
- `content.py` — shared table-row builders for both renderers.
- `markdown_renderer.py` / `html_renderer.py` — `render_markdown`/
  `render_html`.
- `generator.py` — `generate_report`: orchestrates parse → validate →
  variability → flags → comparisons → plots → render.

## Key decisions (Day 7)

**Validation reuses Day 4's `summarize()` unmodified**, the same reuse
discipline as Day 6 — a report that recomputed aggregates with different
logic than the runner that produced them would validate against its own
assumptions, not the actual pipeline.

**Flags annotate, never mutate.** `compute_flags` never changes a stored
number; a run with `requests_failed` or `aggregate_mismatch` still renders a
full report with that flag attached, so the reader sees both the data and
the reason to distrust it.

**"Comparison against expectations" is internal-consistency only.** There is
no documented SLA or vendor-published expected-performance number for this
model+hardware combination — this week produced the *first* baseline, so
`comparison.py` checks only that measured numbers are mutually consistent
(TTFT p50 <= latency p50) and explicitly notes `no_external_baseline` rather
than fabricating a target to compare against.

**Markdown/HTML renderers share table-building logic (`content.py`)** so the
two output formats can't drift apart in content, only in layout — adding a
field means editing one function, not two renderers independently.

**Plots are skipped, not degraded, below 2 data points.** A single-point
"distribution" would misrepresent spread that doesn't exist; `plots.py`
simply omits that metric from `plot_paths` rather than drawing a misleading
chart.

**Fixture data for plot tests is explicitly labeled.** `test_report_plots.py`
names its synthetic values `_FIXTURE_*` and documents them as fixture data
in the module docstring — the only place in this codebase a plot is ever
drawn from invented numbers, and it's never confused with a real
measurement in any generated report.

## Module map (Day 8 additions)

`src/inference_optimizer/profiler/`:
- `models.py` — `ResourceSample` (one tick: monotonic + wall timestamps,
  process-specific fields, device-wide GPU fields kept separate),
  `OverheadSummary`, `ProfilerReport`.
- `sampler.py` — `sample_resources`/`prime_cpu_percent`: psutil + pynvml, one
  independent try/except per metric.
- `background.py` — `BackgroundProfiler`: daemon-thread sampling loop,
  `start()`/`stop()`, `_summarize_overhead`.
- `storage.py` — `write_csv` (stdlib, always available) / `write_parquet`
  (pyarrow, optional, returns `None` gracefully).
- `plot.py` — `build_resource_plot`: Plotly HTML, GPU traces only when
  present in the data.
- Integration point: `baseline/runner.py` starts/stops a `BackgroundProfiler`
  around the warmup+repeats loop and persists its artifacts via
  `_persist_resource_profile`, recorded on the new
  `BaselineReport.resource_profile: ResourceProfileArtifacts | None` field.

## Key decisions (Day 8)

**Every resource metric degrades independently.** A missing GPU, a missing
pynvml install, or one unsupported metric (e.g. power on a GPU that doesn't
expose it) never blanks out the other metrics in the same sample — each
field has its own try/except, mirroring the existing
`hardware/detector.py`/`baseline/resources.py` degrade-to-None pattern.

**GPU metrics are device-wide, process-specific metrics are process-wide —
and that process is the orchestrator, not the inference engine.** For the
llama.cpp backend specifically, `process_cpu_percent`/`process_rss_mb`
measure this CLI's own Python process, since `llama_cpp_backend.py` runs the
actual model server as a separate OS subprocess. This was discovered by
actually running the profiler against a real baseline (see PROGRESS.md Day
8), not assumed in advance, and is documented as an open limitation rather
than silently producing numbers that look like model-level metrics but
aren't.

**Overhead is the profiler's own cost, not an inference-slowdown
measurement.** `OverheadSummary` reports how long each sample took to
collect relative to the configured interval — a real, direct measurement —
rather than comparing a profiled run's latency against an unprofiled one,
which would require a second run this project doesn't fabricate.

**Background sampling never blocks inference.** `BackgroundProfiler.start()`
returns as soon as the daemon thread is launched; all sampling (including
pynvml's potentially slow first init) happens off the caller's thread. The
baseline runner's `await backend.generate_stream(...)` calls are unaffected.

## Module map (Day 9 additions)

`quantization/` adds a config-matrix benchmark on top of the Day 6 baseline
runner, without modifying it: `models.py` (QuantizationExperimentSpec/
Result/ComparisonRow/MatrixReport), `config.py` (QuantizationMatrixConfig +
YAML loader, `configs/quantization_matrix.yaml`), `runner.py`
(`run_quantization_matrix` — builds one `BaselineConfig` per experiment and
calls `baseline/runner.py::run_baseline()` unmodified), `comparison.py`
(builds the comparison table from completed experiments only, computes
`confounded_by_backend`), `plots.py` (matplotlib bar charts), `findings.py`
(renders the Markdown findings document). `cli/main.py` gained a
`quantization-benchmark` command.

## Key decisions (Day 9)

**The matrix runner never duplicates baseline orchestration.** Each
experiment is just a `BaselineConfig` built from the matrix's shared
settings plus one experiment's `model_config_path`/`backend_type`, run
through the existing `run_baseline()`. An unavailable backend (vLLM on this
machine) is caught by that function's existing exception handling and comes
back as `status="unavailable"` with the real exception text — the matrix
runner adds no new fabrication risk on top of what Day 6 already prevents.

**GGUF and vLLM quantization are tracked as different format families, not
flattened into a shared "bit width" axis.** `QuantizationExperimentSpec` and
`QuantizationComparisonRow` both carry a `format_family` field
("gguf"/"vllm_native") specifically so a report can never present "Q4_K_M"
and "INT4" as the same measurement just because both are casually 4-bit —
see docs/quantization.md.

**Cross-backend comparisons are marked confounded, not silently merged.**
`confounded_by_backend` is computed once `comparison.py` knows the full set
of *completed* experiments: true the moment more than one `backend_type`
appears among them. This was verified on this machine's real run to stay
`False` (both completed experiments used llama-cpp) and separately exercised
with fakes in `test_quantization_runner.py` for the cross-backend case.

**A new GGUF quant file was downloaded rather than inferring a comparison
from the existing one.** `configs/models/qwen2.5-0.5b-instruct-q8_0.yaml` +
the actual `qwen2.5-0.5b-instruct-q8_0.gguf` file give a second, real,
same-model-family data point — the only way to avoid "comparing different
model families as though only quantization changed" while still having more
than one completed experiment to compare.

## Module map (Day 10 additions)

`loadtest/` adds a concurrent load-testing engine on top of the Day 4 HTTP
API: `models.py` (RequestOutcome/RunSummary/ClosedLoopRunResult/
OpenLoopRunResult/LoadTestReport), `config.py` (LoadTestConfig + YAML
loader, `configs/load_test.yaml`), `hardware_limits.py` (clamps configured
concurrency levels to a fresh `detect_hardware()`-derived ceiling),
`request.py` (`issue_request` — the shared per-request SSE issuer, reusing
`benchmark/client.py::_consume_sse_stream`), `closed_loop.py`
(`run_closed_loop` — fixed-client-count, barrier-synchronized), `open_loop.py`
(`run_open_loop` — Poisson arrival-rate scheduling), `comparison.py`
(throughput-vs-p95-latency table + `detect_saturation`), `plots.py`
(matplotlib line charts), `findings.py` (renders the Markdown findings
document), `persistence.py` (raw JSONL + report JSON). `cli/main.py` gained
a `load-test` command.

## Key decisions (Day 10)

**Closed-loop and open-loop share one request issuer, not two.**
`loadtest/request.py::issue_request` is called by both `closed_loop.py` and
`open_loop.py`; it reuses `benchmark/client.py`'s private
`_consume_sse_stream` SSE-parsing core rather than re-implementing TTFT/
latency measurement a third time in this codebase.

**Hardware-aware clamping is a ceiling, not a target.** `2x logical_cores`
(always from a fresh `detect_hardware()` call, per CLAUDE.md's hardware
rule) is generous enough to let a run observe real contention building
rather than refusing to test anywhere near the core count; anything above
it is recorded with its real reason in `LoadTestReport.
hardware_skipped_concurrency_levels`, never silently dropped.

**Saturation detection states its exact threshold, not a judgment call.**
`detect_saturation()`'s 1.5x-latency / <10%-throughput-gain rule is a fixed,
documented methodology so the same run always produces the same verdict;
"not observed" is a real, reportable outcome, not a failure to find
something.

**The real run surfaced a backend bug the design didn't anticipate, and the
reporting model was extended to make it visible rather than averaged away.**
`RunSummary.empty_output_responses` was added *after* a real closed-loop run
at concurrency 4 showed every "successful" response returning zero
generated tokens — confirmed by direct reproduction outside the engine
(concurrent requests to llama.cpp produced an HTTP 500 and hangs). It is
derived from the existing `output_tokens_per_second == 0.0` signal (no new
raw field invented) and is surfaced in every comparison table and the
findings document's dedicated warning section — see docs/load_testing.md.
Without it, `achieved_throughput_requests_per_second` alone would present a
~6.7x throughput "improvement" that is actually mostly empty responses.

## Day 10 follow-up: the concurrency bug is fixed

`LlamaCppBackend.generate_stream` (`backends/llama_cpp_backend.py`) now
holds a per-instance `asyncio.Lock` (`self._generation_lock`) around its
request to `llama_cpp.server`, serializing concurrent calls instead of
letting them race against the single shared model context. This is a
backend-layer mitigation, not a fix inside llama.cpp itself (a pinned
third-party dependency, 0.3.2) — it trades real backend-level parallelism
for correctness, which is the right trade for a single-instance CPU
backend: a fast wrong answer is worse than a queued right one. A real
re-run of the full brief-specified concurrency matrix
(`[1, 2, 4, 8, 16, 32]`) against the fixed backend showed zero empty-output
responses at every level, and a trustworthy saturation verdict (observed at
concurrency 2) — see docs/load_testing.md.

An alternative not taken: running multiple model instances (one per some
N concurrent requests) instead of serializing. Rejected for now because it
would multiply VRAM/RAM usage on a 4GB-VRAM machine that already runs a
4-bit quantized model to fit — serializing costs latency under load, not
memory, which is the scarcer resource here.

## Day 11: inference batching

`batching/` (`config.py`, `models.py`, `validation.py`, `runner.py`,
`comparison.py`, `findings.py`, `plots.py`, `persistence.py`, CLI command
`batching-benchmark`) measures low-concurrency latency and saturated
throughput *separately* per batching configuration. `BackendConfig` gained
two optional nested configs, each wired into its backend's launch command:
`LlamaCppBatchingConfig` (`n_batch`, `n_ubatch`, `n_threads_batch` — the
only batching-relevant fields `llama_cpp.server` 0.3.2 actually accepts,
confirmed by inspecting `ModelSettings`' field signature directly; this
server build has no `n_parallel`/slots setting and no continuous-batching
toggle at all, which is also moot given `LlamaCppBackend`'s Day 10
serialization lock) and `VLLMBatchingConfig` (`max_num_seqs`,
`max_num_batched_tokens`, `enable_chunked_prefill` — vLLM's real
continuous-batching scheduler parameters, untestable on this Windows
machine, same gate as every prior day). The two are never treated as
equivalent.

Each experiment starts ONE backend instance and measures two different
things against it without restarting: (1) `backend.generate_stream()`
driven directly and sequentially (no HTTP) for low-concurrency latency,
reusing `baseline.runner.run_one_against_backend` (promoted from private to
public this day so both modules share it); (2) a real closed-loop
concurrency sweep (Day 10's `run_closed_loop`, unmodified) against the
actual Day 4 FastAPI app, driven in-process via `httpx.ASGITransport` so no
extra port is bound and the admission-control layer, backend lock, and
real request path are all exercised exactly as a live `serve` deployment
would. `batching/validation.py` confirms configured `n_batch`/`n_ubatch`
values by grepping the real server's own startup log (verified this
session: this server logs those two fields but never `n_threads_batch`) —
never assumes a launch flag took effect.

**A real run surfaced a pre-existing, previously-unnoticed measurement gap
in Day 4/10's shared SSE-timing code** (`benchmark/client.py`'s
`_consume_sse_stream`, reused by `loadtest/request.py`): because
`/generate/stream` is a Starlette `StreamingResponse` that withholds HTTP
headers until its body generator's first chunk is ready, `httpx`'s
`client.stream(...)` context-entry absorbs the *entire* real time-to-first-
token before `_consume_sse_stream`'s own clock starts — so every
saturation-phase `ttft_ms`/`latency_ms` measures only the (near-instant)
relay of an already-generated response, not real generation time.
`achieved_throughput_requests_per_second` (a request count over wall-clock
time) and the low-concurrency phase (no HTTP/SSE layer) are both
unaffected. This is documented prominently in every generated findings
document rather than silently presented as accurate, and is left unfixed
this day — fixing it would retroactively change Day 10's historical
numbers too, a cross-cutting change outside this day's scope. See
docs/batching.md.

## Day 12: context length and KV-cache behavior

`context_length/` (`config.py`, `models.py`, `prompts.py`, `runner.py`,
`comparison.py`, `findings.py`, `plots.py`, `persistence.py`, CLI command
`context-benchmark`) measures, per configured input-length target
(~128/512/1024/2048/4096 tokens): sequential TTFT/TPOT/latency/failure-rate
(direct, no HTTP, reusing `baseline.runner.run_one_against_backend`); peak
process RSS and device-wide GPU memory (Day 8's `BackgroundProfiler` plus
explicit before/after snapshots); and throughput/failure-rate at one fixed
concurrency level (a real closed-loop sweep via `httpx.ASGITransport`
against the Day 4 API, same in-process pattern as Day 11's batching
module). A target whose `input_length_target + output_target_tokens +
safety_margin` exceeds the model's `context_limit` is recorded
`unavailable` with the real arithmetic, never silently clamped (unlike
`workload/generator.py`'s Day 5 tiers, which intentionally clamp).

The ~4096-token tier needed a second model config
(`configs/models/qwen2.5-0.5b-instruct-ctx4096.yaml`, same GGUF file,
`context_limit: 4608` instead of the default 2048) — documented as raising
`--n_ctx` within Qwen2.5-0.5B-Instruct's published 32768-token native
window, not a RoPE-scaling context-extension trick.

`BackendConfig` gained a third optional nested config,
`LlamaCppCacheConfig` (`enabled`/`cache_type`/`cache_size_bytes`), wired
into `LlamaCppBackend.start()`'s launch command as
`--cache`/`--cache_type`/`--cache_size` — verified this session against
`llama_cpp.server.settings.ModelSettings`'s real field signature (pinned
0.3.2). Inspecting `llama_cpp/llama.py` confirmed this cache
(`LlamaRAMCache`/`LlamaDiskCache`) performs genuine longest-token-KV-prefix
lookup and `save_state`/`load_state` reload, not literal-string matching —
but it is a whole-backend launch setting here, since this server's
`/v1/chat/completions` request schema has no per-request `cache_prompt`
field (confirmed via `CreateChatCompletionRequest`'s field list), so
on/off comparisons in this matrix are between two separate backend
launches, never two requests to the same running one.

**Distinguishing true KV-cache prefix reuse from merely resending
identical text is mechanical, not just asserted**: three `prompt_mode`s
(`unique_per_request`, `repeated_identical`, `shared_prefix_unique_suffix`
— the last builds one shared long prefix with distinct, never-byte-
identical suffixes) let an experiment name a same-input-length baseline
via `compare_against`, and per-request TTFT is kept
(`SequentialRequestRecord`), not only aggregated, so a cache's first-hit
vs. later-hit signature is directly visible rather than averaged away.

**A real 10-experiment run on this machine** (5 length-scaling +
5 cache/prefix-reuse experiments, all completed, zero failures) found
decode dominating sequential latency at every tested length (91-94%, even
at 4096 input tokens) on this 0.5B CPU-only setup — TTFT grew ~2.2x
(129 ms → 282 ms) over the length series while decode's fixed-output-token
cost (~1500-3000 ms) stayed far larger throughout, so decode's *share* of
latency fell slightly as input length grew rather than rising. KV-cache
prefix reuse gave a real 1.21x TTFT speedup for identical repeated
prompts, but was measurably *slower* than no caching at all for the
shared-prefix/distinct-suffix case — traced to this server's cache saving
the *entire* post-generation KV state on every request (not just the
shared prefix), so save overhead outweighed partial-reuse benefit at this
model/output scale. Reported as measured, not generalized beyond this
exact backend/model/scale. See docs/context_length.md for full numbers and
interpretation.

## Day 13: automated bottleneck diagnostic engine

`diagnostics/` (`models.py`, `evidence.py`, `rules.py`, `engine.py`,
`persistence.py`, CLI command `diagnose`) is a read-only analysis layer:
it never launches a benchmark itself, only reads what Days 6/9/10/11/12's
commands already wrote under `results/`.

`evidence.py` builds one `RunEvidence` per run/row from each source's own
real report schema (`BaselineReport`, `LoadTestReport`,
`BatchingMatrixReport`, `ContextLengthMatrixReport`) — a one-way flattening
into a common shape, never a re-estimate of a metric those days didn't
already produce. The one exception: where a run has a Day 8 resource
profile, `evidence.py` aggregates mean/max CPU and GPU numbers directly
from that run's `*_resource_samples.csv`, since the report JSON itself
only stores the profiler's own sampling overhead
(`profiler/models.py`'s `OverheadSummary`), not usage aggregates — this is
new computation over existing raw samples, not a new measurement.

`rules.py` holds nine pure, deterministic functions (one per category:
memory capacity pressure, GPU compute saturation, CPU-bound processing,
prefill-/decode-heavy workload, excessive queueing, low batching
efficiency, throughput saturation, network/client overhead), each with
named, commented threshold constants. Every rule's `status` is one of
`detected`/`not_detected`/`inconclusive` — `not_detected` is a real
conclusion, `inconclusive` is reserved for missing or unmeasurable
evidence, never interchanged. `confidence` is only set when detected and
always requires a second corroborating signal to reach
`moderate`/`strong`, never a bare utilization number alone (the task's
explicit anti-fabrication requirement). Every diagnosis cites
`EvidenceRef`s and `supporting_run_ids` back to the exact source artifact,
and `recommended_experiments` names a follow-up measurement, never a
configuration change — diagnosis stays separate from configuration
optimization by construction.

`engine.py` has no diagnostic logic of its own; it only sequences
`rules.ALL_RULES` over the loaded evidence into a `DiagnosticReport`.

**Run against this project's own real `results/` directory** (35 evidence
rows across all five sources), the engine independently re-derives this
project's already-documented findings without being told them:
`decode_heavy_workload` detected/strong (all 10 context-length runs,
matching Day 12's 91-94% decode-dominance finding), `cpu_bound_processing`
detected/moderate (23 runs combine system CPU >= 60% with GPU utilization
< 40%, consistent with this CPU-only llama.cpp deployment),
`excessive_queueing`/`low_batching_efficiency`/`throughput_saturation` all
detected/strong (from the Day 10/11 concurrency sweeps — p95 latency grew
~30x from concurrency 1 to 32 while throughput grew only ~1.2x),
`memory_capacity_pressure`/`gpu_compute_saturation` both not_detected
(peak VRAM usage never exceeded ~18% of the 4096 MiB GPU),
`prefill_heavy_workload` not_detected, and `network_client_overhead`
always inconclusive by design — this project's load tests run over an
in-process ASGI transport with no real network hop to measure, and Day
11's StreamingResponse header-withholding finding further muddies even
that in-process signal, so the rule reports inconclusive rather than
inventing a network/server split. See docs/diagnostics.md for the full
table and rationale.

## Day 14: automated inference configuration optimizer

`src/inference_optimizer/optimizer/{models,config,compatibility,
search_space,objective,runner,analysis,engine,persistence,dry_run}.py`,
exposed via `python -m inference_optimizer optimize [--dry-run]`.
Separate module from `diagnostics/` — Day 13 explains *why* something is
slow from past artifacts; this module only selects a configuration from
its own freshly-measured candidates, never from diagnostics' evidence.

- `search_space.py` crosses four choice dimensions (quantization/backend,
  batching, llama.cpp cache, workload context length) with a list of
  concurrency levels, rejects structurally incompatible combinations via
  `compatibility.py`, and raises `ConfigurationError` if the surviving
  candidate count exceeds `max_combinations` rather than truncating.
- `runner.py` groups candidates by `(quantization, batching, cache)` so
  each distinct backend configuration starts once and is reused across
  every `(context, concurrency)` candidate sharing it; each candidate runs
  `config.repeats` independent Day 10 closed-loop measurements (ASGI
  in-process against the real Day 4 API), each profiled by a fresh Day 8
  `BackgroundProfiler`.
- `objective.py` derives "successful output tokens/sec" exactly from each
  successful `RequestOutcome.output_tokens_per_second * latency_ms/1000`
  (recovering the real token count that already produced that rate, see
  `loadtest/request.py`), never an estimate, and evaluates
  `OptimizerConstraints` (p95 latency / peak process RSS / peak GPU memory
  / failure rate) against the repeat-aggregated metrics.
- `analysis.py` ranks constraint-satisfying candidates by the objective,
  computes a Pareto frontier (maximize throughput, minimize p95 latency,
  minimize peak memory) over every completed candidate regardless of
  feasibility, and builds a recommendation naming the exact config + its
  repeats' run IDs — or, when nothing is feasible, an explanation naming
  every violated constraint and its margin per candidate.
- `engine.py` composes the above into one `OptimizerReport`, carrying an
  explicit `search_scope_caveat`: any recommendation is "best observed
  within this tested search space", never claimed optimal beyond it.

**A real run against this machine's own `configs/optimizer_search.yaml`**
(2 quantization x 2 batching x 1 cache x 1 context x 2 concurrency = 8
candidates, 4 backend starts, `repeats=2`) completed all 8 candidates; all
8 satisfied the configured constraints; the optimizer recommended
`q4_k_m__batch_default__cache_off__ctx_128__c2` at 32.0 successful output
tokens/sec, the highest of the 8 measured, with a 3-candidate Pareto
frontier. See docs/optimizer.md and reports/week2/report.md.

## Day 15: realistic LLM serving workload simulator

`src/inference_optimizer/simulator/{models,config,validation,trace_builder,
runner,engine,persistence}.py`, exposed via `python -m inference_optimizer
simulate [--config PATH] [--output PATH]`.

- `trace_builder.py::build_trace` draws one reproducible `TrafficTrace`
  from a single seeded `random.Random`: category mixture over Day 5's
  existing `Category` literal, Poisson/exponential open-loop arrivals
  (same technique as Day 10's `loadtest/open_loop.py`, generalized to a
  precomputed/replayable sequence) or a closed-loop worker-sized sequence,
  periodic burst windows (rate multiplier over an interval/duration),
  duration-mode presets (`short`/`long`).
- `runner.py` replays a `TrafficTrace` against one already-started backend
  via `loadtest.request.issue_request` directly (not Day 10's single-prompt
  `run_open_loop`/`run_closed_loop` wrappers), producing
  `SimulatorRequestOutcome`s that carry `request_id`/`category`/
  `in_burst`/`queue_wait_ms` alongside the usual TTFT/latency/TPOT/
  throughput fields; `max_inflight` is an optional client-side semaphore,
  same safety-valve role as Day 10's open-loop engine.
- `engine.py::run_simulator` builds the trace once, then replays that exact
  same trace object against every `ComparisonConfigSpec` in
  `configs_to_compare` — a fresh backend start per config — so a
  baseline-vs-optimized comparison is genuinely apples-to-apples. It
  computes both `offered_requests_per_second` (steady-phase requests
  actually measured / steady_seconds) and the existing `achieved_
  throughput_requests_per_second` (successful-only) per config, plus Day
  8's peak process RSS / GPU memory via a fresh `BackgroundProfiler`.
  Backend-start failure marks that one config `unavailable` with the real
  exception text; it never fabricates numbers for a config that didn't run.
- Every `SimulatorComparisonReport` carries a fixed `synthetic_data_caveat`
  and `real_vs_synthetic_caveat` string — this trace is never presented as
  real user/production traffic.

**A real run** (`configs/simulator.yaml`: open-loop, short duration mode,
2.0 req/s base rate with a 4x burst every 8s for 2s, comparing plain
Q4_K_M "baseline" against Q4_K_M + Day 14's recommended batching
"optimized") completed both configs against the real `llama_cpp.server`
backend, replaying one identical 40-request trace (seed 0) against each.
Both configs showed a high measured failure rate (baseline 54.5%,
optimized 63.6%) under the burst. Traced, not left unexplained: demand
during the burst exceeds what this machine's single, Day-10-lock-
serialized backend can drain in real time, so the client-side
`max_inflight` semaphore backs up for up to ~150 seconds (`queue_wait_ms`
on the failed requests) before issuing late requests, which then fail
almost instantly with a bare (message-less) `asyncio.wait_for` `TimeoutError`
raised inside `api/app.py`'s `/generate/stream` handler while still queued
on the backend's generation lock — and the already-documented (Day 11)
`StreamingResponse` header-withholding gap makes that failure's recorded
`latency_ms` look near-zero even though the real wait was long. This is a
genuine measured capacity/queueing finding (consistent with Day 10's
original concurrency-safety findings), not a bug this day's new code
introduced; the inherited empty-error-message formatting gap in Day 4's
handler is left unfixed, out of this day's scope. See docs/simulator.md
for the full trace and root-cause chain.

## Day 16: output-quality evaluation

`src/inference_optimizer/evaluation/{models,dataset,metrics,confidence,
config,runner,comparison}.py`, exposed via `python -m inference_optimizer
evaluate [--config PATH]`. Detects accuracy regressions from inference
optimization (quantization here) by scoring deterministic outputs against a
versioned hand-written dataset, not by comparing outputs for similarity.

- `data/eval/eval_v1.jsonl` + `eval_v1.manifest.json`: 20 examples, 4 each
  of qa/structured_extraction/math_reasoning/coding/summarization, with
  `dataset.py` cross-validating the manifest's declared counts against the
  file's actual contents (same pattern as Day 5's workload validator).
- `metrics.py`: `exact_match_score` (normalized string match), `math_score`
  (last-number extraction + `math.isclose`), `structured_score` (JSON
  validity, then exact field match), `coding_score` (extracts a fenced code
  block, runs each `assert` test independently in an isolated `python -I`
  subprocess with a hard timeout -- partial credit per test, never silently
  skipped), `summarization_score` (ROUGE-L F1 via the optional `rouge-score`
  dependency; `metric_available=False` with no score, not an approximation,
  when it isn't installed).
- `confidence.py`: Wilson score interval for binary-correctness task
  accuracy, normal-approximation interval for summarization's continuous
  mean score -- both stdlib-only, both carry their own `n` so a tight-
  looking n=4 interval is never read as strong evidence.
- `runner.py::run_evaluation` reuses Day 6's `collect_run_metadata` for full
  provenance, generates every example with `temperature=0.0`/`top_p=1.0`/
  `seed=42` (deterministic wherever the backend supports it), scores each
  prediction, and writes one `EvalRunReport` JSON per model+backend.
- `comparison.py::compare_runs` flags a task `regression` only via an
  explicit rule (point-estimate drop >= `regression_threshold`, or the
  candidate's CI falling entirely below the reference's); below a 5-example
  reliability floor it reports `inconclusive`, never `no_regression_detected`
  from similarity alone, and every `RegressionReport` carries a caveat
  stating that outputs looking similar is not itself evidence of preserved
  quality.

**A real run** (`configs/evaluation.yaml`: `q8_0` reference vs. `q4_k_m`
candidate, same model/tokenizer/revision/backend as Day 9's quantization
matrix, differing only in GGUF quantization) completed both 20-example runs
against the real `llama_cpp.server` backend. Measured accuracy was identical
between the two precisions on 4 of 5 tasks (coding/math_reasoning/qa/
structured_extraction, including both making the same wrong `qa` answer --
"6 continents" instead of 7, a real reproducible model error, not noise);
summarization's mean ROUGE-L F1 differed (0.406 vs 0.488) with heavily
overlapping confidence intervals. Overall regression verdict:
`inconclusive` on every task -- n=4 per task is enough to catch a gross
regression but not to statistically confirm equivalence, and the report
says so explicitly rather than claiming quality was "preserved". See
docs/evaluation.md for the full table and root-cause note on the shared
`qa` miss.

## Day 17: quality-aware configuration optimizer

Extends Day 14's `optimizer/` with output-quality gating, wired through
`optimizer/{models,config,quality,analysis,engine,plots}.py` and
`python -m inference_optimizer optimize` unchanged (quality is activated by
an optional `quality:` section in `configs/optimizer_search.yaml`).

- `QualityGateConfig` (new, `models.py`): `eval_dataset_path`,
  `reference_quantization_id`, Day 16 generation settings (`temperature`/
  `top_p`/`seed`/`max_tokens`/`coding_timeout_seconds`), `min_quality_score`
  (per-task_type absolute floor, dict), `max_quality_degradation` (reused
  directly as Day 16 `comparison.py`'s regression threshold), `cache_dir`.
- `quality.py::run_quality_gate`: quality is a property of (model config,
  backend_type, dataset version, generation settings) only -- never of
  batching/cache/context/concurrency -- so it runs Day 16's
  `run_evaluation` **once per distinct `quantization_choices` entry**, not
  once per `OptimizerCandidateSpec`, and caches the resulting `EvalRunReport`
  on disk under `quality_cache_key()`'s sha256 of exactly those immutable
  inputs (`results/optimizer/quality_cache/<key>.json`). A second run with
  the same quantization/dataset/generation settings reuses the cached report
  without starting a backend; a corrupted cache file falls back to
  recomputing rather than crashing.
- `quality.py::evaluate_quality_constraints`: for each quantization choice,
  checks (a) every configured `min_quality_score` task_type against that
  task's measured accuracy/mean_score -- a task absent from the evaluation
  report is a `missing_quality_data` violation, **never** treated as passing
  -- and (b) for every non-reference quantization, reuses Day 16's
  `compare_runs` against the reference's `EvalRunReport`; any task whose
  verdict is `"regression"` becomes a `regression_vs_reference` violation.
  If the reference quantization itself has no completed evaluation, every
  non-reference candidate is rejected too (`missing_quality_data`) -- there
  is no basis to confirm it isn't a regression, so it is never silently
  passed through. `QualityConstraintCheck.non_combinable_note` is always
  present and states plainly that exact-match accuracy, JSON-match accuracy,
  coding pass rate, and ROUGE-L F1 are never combined into one overall
  quality score (Day 17 requirement 10) -- each is checked independently.
- `engine.py::run_optimizer`: merges each candidate's quantization choice's
  `QualityConstraintCheck` into its existing `ConstraintCheck`
  (`satisfied = performance_satisfied and quality_satisfied`), so a
  quality-failing quantization choice automatically excludes every
  candidate built from it from `ranked_feasible` and the recommendation,
  using the same machinery Day 14 already had for latency/memory/
  failure-rate constraints.
- `analysis.py`: `rank_candidates` still sorts by throughput alone among
  candidates that passed every constraint (quality included) -- there is no
  single quality score to rank by, so quality is a gate on list membership,
  not a second sort key, consistent with requirement 10.
  `compute_pareto_frontier` gained a fourth dominance axis,
  `quality_violation_count` (an integer count of violated quality
  constraints, never a weighted score), so the frontier reflects
  performance-quality tradeoffs (requirement 7) without fabricating a
  combined number; it defaults to 0 for every candidate when no quality
  gate is configured, exactly reproducing Day 14's three-axis frontier.
- `plots.py::generate_quality_vs_throughput_plot`: a bar chart of each
  quantization choice's best observed throughput, colored pass/green or
  fail/red by its quality-gate outcome, annotated with its violation count
  -- the comparison chart from requirement 8 -- written to
  `reports/optimizer/quality_vs_throughput.png`.

**A real run** (`configs/optimizer_search.yaml`'s existing 8-candidate
search, q4_k_m vs. q8_0, now with `quality:` configured against
`data/eval/eval_v1.jsonl`, reference `q8_0`) ran the quality gate exactly
twice (once per quantization choice, not once per candidate) and reproduced
Day 16's real measured scores exactly (deterministic generation, same
dataset/settings): both precisions scored `qa=0.75`,
`math_reasoning=coding=structured_extraction=1.0`, and summarization mean
ROUGE-L F1 `q4_k_m=0.488` vs. `q8_0=0.406` -- both passed every configured
`min_quality_score`, and the summarization difference did not trigger
`compare_runs`'s regression rule, so both quantization choices' quality
gates reported `satisfied=True`. All 8 performance candidates still
completed and were feasible; the recommendation remained
`q4_k_m__batch_default__cache_off__ctx_128__c2` at 32.0 successful output
tokens/sec -- unchanged from Day 14's result, now with an explicit
confirmation that quality was checked and passed, not merely unexamined.
See docs/optimizer.md's Day 17 section for the full table and the tests
that exercise exclusion when quality does fail.

## Day 18: reliability and fault-injection testing

Adds `reliability/{config,fault_backend,models,runner,persistence,
findings}.py` and `python -m inference_optimizer reliability-test`, plus
two changes inside the Day 4 service itself.

- **Service changes**: `api/concurrency.py`'s `ConcurrencyLimiter` gained a
  second `admission_mode` ("queue" alongside Day 10's "reject"): up to a
  configurable `max_queue_size` over-limit requests may wait up to
  `max_queue_wait_seconds` for a free slot before being rejected, via
  `asyncio.Condition` (not `Semaphore`, which has no non-blocking
  try-acquire and no separate queue-depth cap). `api/memory_guard.py`
  (new) adds an opt-in pre-admission memory-pressure check
  (`ApiSettings.min_available_memory_mb`, default 0/disabled) using
  `psutil.virtual_memory().available`, injectable for tests. `api/app.py`
  gained a pre-admission context-limit guard (`_context_limit_violation`,
  ~4 chars/token heuristic, always labeled an estimate) rejecting oversized
  prompts with `422` before they reach the backend. `exceptions.py` gained
  `ResourceExhaustedError`, mapped to `503` alongside the existing
  backend-unavailable errors.
- `reliability/fault_backend.py::FaultInjectingBackend`: a controllable
  `InferenceBackend` test double (no subprocess, no real model) with six
  scenarios (`none`/`not_responding`/`hang`/`process_terminated`/
  `crash_mid_stream`/`oom`); `stop()`/`start()` toggle a "process down" flag
  so a restart-and-recovery cycle is just two lifecycle calls on the same
  instance.
- `reliability/runner.py::run_reliability_suite`: drives the real FastAPI
  app (`api/app.py::create_app`) in-process over `httpx.ASGITransport`
  through all ten Day 18 fault scenarios plus a healthy baseline, using
  `benchmark/aggregate.py`'s existing `_stats` helper (same reuse
  convention as `loadtest/closed_loop.py`) for latency percentiles.
  `reliability/models.py` defines `ScenarioAttempt`/`ScenarioResult`/
  `RecoveryObservation`/`ReliabilitySuiteReport`, tracking rejection rate,
  error-type counts, and (for the restart scenario) fault-window vs.
  post-recovery failure counts and time-to-first-success.
- Automated tests (mocked backend, no real model):
  `tests/unit/test_reliability_fault_backend.py` (9),
  `tests/unit/test_api_reliability.py` (19, all ten scenarios through the
  real app), `tests/unit/test_concurrency_queue.py` (7, bounded-queue
  admission control in isolation), `tests/unit/test_reliability_runner.py`
  (5, suite-level aggregation). Safe real-backend check (opt-in, same
  `RUN_REAL_BACKEND_TESTS=1` convention as `test_llama_cpp_smoke.py`):
  `tests/integration/test_reliability_real.py` -- 3 bounded requests, a
  controlled stop/start restart, verifying real recovery without a
  capacity benchmark (Day 10's `load-test` already covers that).

**A real run** (`python -m inference_optimizer reliability-test` against
`configs/reliability.yaml`) found: every non-admission fault scenario fails
exactly as designed with no hangs (`backend_not_responding`/`request_
timeout`/`partial_streaming`/`memory_pressure` all 100% failure, 0%
unexpected errors); `excessive_concurrency_queue` succeeded on 4/10 vs.
`reject`'s 2/10 under the identical burst (the measured, run-specific
benefit of bounded queueing); the restart scenario recovered 100% of
post-recovery requests after a 100%-failure fault window; and the
client-cancellation scenario confirmed (via a separately instrumented
check, not just the aggregate) that a cancelled stream's admission slot is
released immediately, not leaked. See docs/reliability.md for the full
table, the real measured numbers, and the caveats on what the in-process
suite does and does not prove about a real backend's behavior.

## Day 19: production-style Prometheus monitoring

`api/metrics.py` now wraps real `prometheus_client` Counters, Histograms,
and Gauges behind the same `Metrics` class name/interface Day 4 used, with
one `CollectorRegistry` per instance (never the global default registry --
`create_app()` is called many times per process throughout this project's
test suite, and the default registry raises on a duplicate name). `/metrics`
exposes: `inference_optimizer_requests_total` (HTTP-level, method/path/
status), `inference_optimizer_inference_requests_total`/`_failures_total`
(inference-level, scoped to `/generate`+`/generate/stream`, labeled
`endpoint`/`outcome`/a bounded `error_type`), real-bucketed Histograms for
request duration and TTFT (so Grafana/PromQL get real
`histogram_quantile()` percentiles instead of Day 4's sum/count mean), an
`output_tokens` Histogram per endpoint (approximate, whitespace-based via
`benchmark/token_counter.py`'s `WhitespaceApproxCounter` -- its built-in
`_sum` series is the cumulative-token/throughput counter, so no separate
Counter duplicates it), `requests_in_flight`/`queue_depth` Gauges (the
latter sourced from Day 18's `ConcurrencyLimiter.queued`, updated in the
request middleware), a `backend_healthy` Gauge updated on every `/health`
call, and CPU/GPU Gauges that reuse `profiler/sampler.py`'s
`sample_resources()` (Day 8's own psutil/pynvml code), refreshed once per
`/metrics` scrape rather than on a background thread -- any field that
sampler can't read is left unset, never written as a fabricated 0. Every
label is drawn from a small closed set fixed in code; none is ever a
request ID or raw prompt (`tests/unit/test_metrics.py` asserts this
directly). New `monitoring/` directory (`prometheus.yml`; Grafana
datasource + dashboard provisioning; `inference_optimizer.json`, a
dashboard whose panels are PromQL expressions matching the service's real
metric names) plus a root `docker-compose.yml` run Prometheus+Grafana,
scraping a host-run `serve` process via `host.docker.internal` -- the
service itself is not containerized, given this project's already-pinned,
fragile Windows/CPU llama-cpp-python wheel and GGUF setup. 12 new tests in
`tests/unit/test_metrics.py`; full suite `pytest tests/unit -q` -> 384
passed, 3 pre-existing unrelated failures (`test_hardware_detector.py`).
Docker Desktop's engine was not running this session, so a live scrape
verification against a running Prometheus container was not performed --
documented as such, with the exact commands to do it, in docs/monitoring.md.

## Day 20: reproducible performance regression detection

`regression/` compares two already-completed Day 6 `BaselineReport` JSON
files (a reference "baseline" and a new "candidate") for performance
regressions. `RunMetadata.run_id` (a `uuid4` minted once at baseline-run
time, never mutated) already serves as the immutable run identifier the
brief asks for -- no new ID scheme was built.

`compatibility.py::check_compatibility` checks five dimensions before any
metric is compared: model (name/revision/quantization), hardware (OS/CPU
arch/GPU presence+name), workload (the exact `workload_record_ids` set),
backend version (`backend_type` + installed `llama-cpp-python` version),
and sampling config (temperature/top_p/max_tokens). An incompatible pair
produces `RegressionReport.status = "incompatible"` with zero metric
comparisons -- comparing throughput between two different models would
report a number with no real meaning.

`comparator.py::compare_runs` then computes, for compatible pairs, four
metrics per brief item 5: throughput/TTFT/TPOT (each run's p50 across
repeats, matching `report/variability.py`'s existing convention) and
latency **p95** specifically (not p50, per the brief). Each gets an
absolute change, a percent change, and a verdict against a configurable
threshold (`configs/regression.yaml` / `RegressionThresholds`).

The variability-aware part: a threshold crossing (`exceeds_threshold`)
alone never becomes `regression_confirmed`. Confirmation additionally
requires the baseline to have `>= min_baseline_repeats_for_confirmation`
repeats (default 2) and the percent change to exceed
`noise_multiplier` (default 2.0x) times the baseline's own measured
repeat-to-repeat coefficient of variation -- reusing Day 7's
`report/variability.py::compute_variability` unchanged, rather than
building a second variability calculation. A threshold-exceeding metric
that can't clear this bar is `inconclusive`, not silently dropped or
silently upgraded: it is a real, separate, surfaced verdict, since "the
baseline only ran once" and "the candidate is genuinely slower" produce
the same raw percent-change number and must not be conflated. See
docs/regression.md's full writeup of why this is a pragmatic noise filter,
not a formal significance test (the project's typical 2-4 repeats are too
few for a reliable p-value).

`render.py` writes both Markdown (a comparison table + an "Inconclusive
metrics" section when applicable) and JSON (the full typed model,
unmodified) reports. The `regression-check` CLI command exits 0 (no
regression), 2 (`regression_confirmed` -- the brief's required nonzero
exit), or 3 (`incompatible`).

**Testing**: `tests/unit/test_regression.py` (12 tests) covers all five
compatibility dimensions independently and the threshold/noise logic
(small changes within threshold, a large stable drop that confirms, a
threshold-exceeding change with only 1 baseline repeat staying
inconclusive, throughput improvements never flagged, custom thresholds
respected). `scripts/ci_regression_smoke.py` separately drives the real
packaged `regression-check` CLI as a subprocess against hand-built
synthetic `BaselineReport` JSON, asserting its exit codes -- exercising the
actual entrypoint, not just the library functions. Full suite
`pytest tests/unit -q` -> 396 passed, same 3 pre-existing unrelated
`test_hardware_detector.py` failures.

**CI**: `.github/workflows/ci.yml` runs on every push/PR to `main` on
GitHub-hosted `ubuntu-latest`: ruff, mypy, the full mocked `tests/unit` +
`tests/integration` suite, and the mock-server CLI smoke script above --
no GPU, no real model, no real backend subprocess anywhere in this
workflow. `.github/workflows/gpu-benchmark.yml` is `workflow_dispatch`-only
(manual trigger, never push/PR/schedule) targeting `runs-on: [self-hosted,
gpu]`; this repo has no such runner registered, so a trigger today simply
queues with no job starting -- it costs nothing and runs nothing on
standard infrastructure, satisfying "do not run expensive real GPU
benchmarks on standard CI runners" by construction, not by a conditional
that could be bypassed.

**Not validated this session**: no second real baseline run (with a
deliberately introduced slowdown) was executed on this machine to
exercise the full CLI against genuine `baseline_*_report.json` files --
validation used hand-built synthetic fixtures instead (same schema the
CLI already reads/writes either way). See docs/regression.md's "Known
limitations".

## Day 21: Week 3 validation campaign

No new source module -- Day 21 is a measurement campaign, not a feature,
reusing Day 14's optimizer grid, Day 15's simulator, Day 16/17's eval
results, and Day 18's reliability suite unchanged. Reference = Day 6's
`configs/baseline.yaml` (no batching override). "Best eligible optimized" =
Day 14/17's real recommendation (`llama_cpp_batching: {n_batch:512,
n_ubatch:512}` explicit) -- which Day 11's own docs already establish is
llama.cpp's compiled default, so this pair differs structurally only in
whether that default is pinned explicitly. A new direct check this session
(two backends started, 3 fixed prompts, `temperature=0.0`) confirmed
byte-identical output between the two, before anything downstream assumed
it.

Concurrency sweep (new `configs/week3/validation.yaml`, run through Day
14's optimizer runner -- the only module that can vary `BackendConfig`
batching at all, since `baseline`/`evaluate`/`serve` all take only a
`ModelConfig` path) covered 1/4/8/16/32 concurrency, 3 repeats each, zero
failures throughout. Applying Day 20's own noise-aware comparison logic
(not eyeballing the raw numbers) to the per-repeat coefficient of variation
found no throughput difference between reference and optimized that
exceeds measurement noise at any concurrency level -- consistent with the
byte-identity finding above. Day 15's simulator (already configured to
compare this exact pair under mixed-category + burst traffic) found a
45.45% failure rate on both configs, root-caused to one cause: every
`long_context_qa` prompt in the trace exceeds the deployed model's
`context_limit: 2048` and is rejected by Day 18's pre-admission guard
before generation -- a workload/model-config mismatch, not a capacity
failure and not config-dependent. Day 18's reliability suite was re-run in
full and reproduced its original documented behavior exactly (zero hangs,
every fault scenario fails as designed).

**The central finding, stated plainly per the project's hard rule against
fabricating improvements: this campaign found no statistically supported
performance improvement from Day 14's optimizer recommendation over the
plain reference configuration.** The recommendation is not wrong to have
made (it was the best *observed* candidate in a search dominated by noise,
exactly as Day 14 always framed it), but validating it under heavier,
repeated, and burst load did not turn that observation into a confirmed
result. First attempt at the concurrency sweep accidentally overwrote Day
14's committed `reports/optimizer/optimizer_report.json` (CLI default path
when `--output` is omitted) -- recovered via `git checkout`, disclosed, not
hidden. See `WEEK3_REPORT.md` for full tables, the readiness review (5
named risks, none of them silent), and reproduction commands.

## Day 22: Streamlit dashboard

New `src/inference_optimizer/dashboard/` package (`discovery.py`,
`loaders.py`, `models.py`, `app.py`), run via `python -m inference_optimizer
dashboard` (subprocess-launches `streamlit run dashboard/app.py`) or
directly with `streamlit run`. Needs the pre-existing `dashboard` extra
(`streamlit`+`plotly`, declared in `pyproject.toml` since before this day,
unused until now).

**No experiment database.** Checked: no SQLite file, no DB client
dependency anywhere in this repo. "The existing experiment database and
result files" from the brief is, here, just the result/report files
every earlier day's CLI command already writes under `results/`/
`reports/`. `discovery.py` scans a fixed registry of glob patterns against
both trees and returns `ExperimentRef`s for the selector; an empty
registry match (no files found) returns an empty list, never an error.

**Dashboard code kept separate from benchmarking logic**, structurally,
not just by convention: `loaders.py` is the only file that parses
benchmarking-domain JSON/CSV shapes (`BaselineReport`, Day 14's
`OptimizerReport`, Day 9's quantization comparison CSV, Day 10/15/16/18's
report JSON) directly, and it always returns typed, `None`-safe
`dashboard/models.py` views. `app.py` (the actual Streamlit script)
imports only `inference_optimizer.dashboard.*` plus Day 2's read-only
`detect_hardware()` for the system-overview panel -- never `benchmark/`,
`baseline/`, `optimizer/`, or `backends/` directly, and it never starts a
backend or runs a benchmark itself.

All 10 brief sections render against this machine's real data: system
overview (live `detect_hardware()`), an experiment selector, KPIs (mean
across a run's repeats, p50/p95 per `BenchmarkSummary`), a latency
distribution histogram (from a run's companion `*_observations.jsonl`),
a latency-vs-throughput scatter (Day 10 load-test + Day 15 simulator,
units labeled per point rather than forced onto one fabricated axis), the
Day 9 quantization comparison bar chart + full table, a resource
utilization time series (from the run's own `resource_profile.csv_path`,
Day 8's profiler, GPU series explicitly labeled device-wide), a quality-
vs-performance scatter (Day 16/17 eval scores paired with quantization
throughput by label, `x=None` when no match exists rather than a
fabricated pairing), a Pareto frontier plot reading Day 14/17's own
`pareto_frontier`/`ranked_feasible` fields directly (never recomputed
here, to avoid silently disagreeing with the optimizer's own answer), and
export buttons for already-existing report files (nothing generated on
the fly). Missing data renders as the literal string "N/A", never a
fabricated number -- verified by dedicated missing/malformed-input test
cases, not just by real-data cases.

**Testing**: 22 new smoke tests in `tests/unit/test_dashboard_loaders.py`,
split between real-data cases (every one validated against an actual file
already on this machine -- a Day 6 baseline report, Day 10 load-test
report, Day 15 simulator report, Day 9 quantization CSV, a Day 16 eval
report, Day 14 optimizer report, and Day 18 reliability report -- zero
skips this session) and `tmp_path`-based missing/malformed-input cases.
Full suite `pytest tests/unit tests/integration -q` -> 441 passed, same 3
pre-existing unrelated `test_hardware_detector.py` failures, 2 skipped.
The Streamlit app itself was also smoke-tested by actually launching it
(`streamlit run ... --server.headless true`) and confirming an HTTP 200
from its root and `/_stcore/health` with no traceback in its log -- a
real end-to-end check, not only a loader-layer unit test.

**Not built this session**: no authentication (same local/dev-only scope
as Day 4's `serve`); the latency-vs-throughput plot mixes requests/s and
tok/s across its two sources rather than converting one to the other
(not always well-defined, stated as a labeling choice); the Pareto
frontier section only reads the single most-recent optimizer report type
per selector choice, not a cross-report frontier merge across multiple
optimizer runs -- out of the brief's stated scope.

## Day 23: Experiment management API

New `experiment_api/` package: `schemas.py` (typed request/response
models, closed `ExperimentType` Literal of the nine startable experiment
types -- `regression` excluded since it compares two existing reports
rather than starting a run), `security.py` (path-traversal-safe
`resolve_config_path`, fixed-argv `build_command`, per-type GPU-exclusive
defaults, known report-glob table), `store.py` (`ExperimentStore`:
atomically-written JSON status file per experiment under
`results/experiments/<id>/status.json` -- no experiment database, same
decision as Day 22), `registry.py` (lists models via
`backends.load_model_config`, backends as a static table with vLLM marked
unavailable per the documented Windows/no-CUDA-host gap, and known
default configs per experiment type), `runner.py` (`ExperimentRunner`:
bounded-concurrency worker pool over a bounded `asyncio.Queue`, a shared
`asyncio.Lock` serializing GPU-exclusive jobs, real `asyncio.subprocess`
child processes, safe terminate-then-kill cancellation), `metrics.py`
(dispatches to Day 22's `dashboard.loaders` by experiment type -- no
duplicate parsing logic), `compare.py` (reuses Day 20's
`check_compatibility` for baseline/quantization-shaped reports; a weaker
same-experiment_type-only check for everything else, stated explicitly in
the response so it's never mistaken for the stronger check),
`recommendation.py` (reads Day 14/17's `OptimizationRecommendation`
unchanged), `app.py` (wires all nine endpoints). New `experiment-api` CLI
command launches it via uvicorn on port 8100, separate from `serve`.

**Process management.** Every experiment launches as
`asyncio.create_subprocess_exec(sys.executable, "-m",
"inference_optimizer", <subcommand>, "--config", <path>)` -- a fixed argv
list, never a shell string, and `config_path` must resolve (via
`Path.resolve()` + `is_relative_to`) to a real `.yaml` file inside
`configs/`, blocking `../` traversal and absolute-path escapes before the
argv is even built. The brief explicitly forbids running heavy GPU
benchmarking as an in-process FastAPI background task; this API's process
only awaits the child's exit from a worker task, it never runs
benchmark/backend code in its own event loop.

**Bounded concurrency and GPU exclusivity.** `max_concurrent_jobs` worker
tasks (default 1, this machine's single GPU) pull from one
`asyncio.Queue(maxsize=max_queue_size)`; a full queue rejects new
submissions with 429 rather than growing unboundedly. Every experiment
type that starts a backend defaults `gpu_exclusive=true` (only
`reliability`, which never touches a real backend, defaults false); a
single shared `asyncio.Lock` serializes every `gpu_exclusive` job
regardless of `max_concurrent_jobs`, so two GPU-using experiments can
never run simultaneously unless a caller explicitly passes
`gpu_exclusive: false` on both (the brief's "unless intentionally
configured" clause). Verified directly in
`TestGpuExclusivity::test_two_gpu_exclusive_jobs_serialize`: two
gpu_exclusive jobs submitted together with `max_concurrent_jobs=2` never
both report `running`.

**Reuse over reimplementation.** `/experiments/{id}/metrics` reuses Day
22's `dashboard.loaders`, never a second parser for the same report
schemas. `/experiments/compare` reuses Day 20's real
`regression.compatibility.check_compatibility`. `/recommended-config`
reads Day 14/17's own stored recommendation, never recomputing it (same
rationale as Day 22's Pareto section: a second code path could silently
disagree with the optimizer's own answer).

**Connecting the Streamlit dashboard.** New
`dashboard/experiment_client.py`: a thin `httpx` wrapper that never
imports `experiment_api` or any benchmarking module directly -- same
HTTP-only boundary as every other external call this project makes from
the dashboard. `app.py` gained a "Live experiments" section (lists
configs, starts an experiment, polls status, shows metrics, cancels a
running job) that shows an "unavailable" warning instead of crashing when
the experiment API isn't running.

**Testing.** 16 tests in `tests/unit/test_experiment_api.py` (registry
against real configs on this machine; config-path-traversal rejection;
full start-to-completed lifecycle against a mocked fast subprocess
command; cancel-while-running; cancel/get on an unknown id -> 404; bad
config path -> 422; metrics-unavailable-while-queued; GPU-exclusivity
serialization under `max_concurrent_jobs=2`; recommended-config against
the real `reports/optimizer/optimizer_report.json` and against an empty
repo) plus 2 tests in `tests/unit/test_dashboard_experiment_client.py`
(a real uvicorn server in a background thread, exercising
`ExperimentApiClient`'s actual HTTP calls over a real socket -- not just
an ASGI transport -- plus an unreachable-server case). Full suite
`pytest tests/unit tests/integration -q` -> 459 passed, same 3
pre-existing unrelated `test_hardware_detector.py` failures, 2 skipped.
ruff/mypy clean. The updated Streamlit app was also relaunched
(`streamlit run ... --server.headless true`) and confirmed HTTP 200 with
no traceback, including the new section.

**Not built this session**: no authentication (same local/dev-only scope
as `serve`/`dashboard`); no log-streaming endpoint (stderr is captured
only on failure, truncated to 4000 chars, in the status record); fixed-
filename reports for `load_test`/`batching`/`context_length`/`simulator`/
`optimizer`/`reliability` can be overwritten by a later same-type run
(correct under this scheduler's own GPU-exclusivity serialization, the
default, but ambiguous if a caller disables it) -- a limitation of nine
already-built CLI commands' own output paths, not solved here; no
dashboard loader exists for `batching`/`context_length` report shapes, so
their `/metrics` responses are reported unavailable rather than guessed.

## Day 24: Containerized deployment

New `docker/api.Dockerfile` (CPU control plane -- `python:3.12-slim`,
installs this repo's own `serving`/`profiling`/`benchmark`/`evaluation`/
`report` pyproject extras, shared by both the `serve` and `experiment-api`
compose services via different `command:` overrides on the same image),
`docker/api.gpu.Dockerfile` (NVIDIA CUDA variant, `nvidia/cuda:12.4.1-
devel-ubuntu22.04` base, builds llama-cpp-python from source with
`CMAKE_ARGS="-DGGML_CUDA=on"` per that package's own documented CUDA
build procedure -- explicitly marked UNTESTED in the file itself, since no
CUDA host exists in this development environment, the same documented gap
behind vLLM's scaffold-only status since Day 3/9; this image gives
llama.cpp's existing, working backend GPU offload, it does not make vLLM
usable), `docker/dashboard.Dockerfile` (Day 22's dashboard). New root
`docker-compose.yml` replaces Day 19's monitoring-only file: `api`
(port 8000), `experiment-api` (port 8100), and `dashboard` (port 8501)
now run by default; `prometheus`/`grafana` moved behind an opt-in
`monitoring` Compose profile (brief: "optional monitoring"). New
`docker-compose.gpu.yml` overrides `api`/`experiment-api` to the GPU
Dockerfile and adds a `deploy.resources.reservations.devices` NVIDIA GPU
reservation (Compose Specification's documented non-Swarm GPU syntax) --
also untested here.

**Volumes and configuration.** Named volumes `results_data`/`reports_data`
persist experiment output across container recreation (brief: "Persistent
volumes for experiment results"); the GGUF model cache and `configs/` are
host bind-mounts instead, since both are human-managed inputs, not
application-written state. No model checkpoint and no secret/token is
ever baked into an image -- the GGUF download happens before `docker
compose up`, into a path that is only ever mounted in, and any future
gated model's `HF_TOKEN` would be passed as a runtime environment
variable the same way. Environment-based configuration reuses the
existing `pydantic-settings` `Settings`/`ApiSettings` classes unchanged
(`INFERENCE_OPTIMIZER_*`/`INFERENCE_OPTIMIZER_API_*` prefixes); Compose
sets `LOG_LEVEL`, `API_CONCURRENCY_LIMIT`, and (new) `EXPERIMENT_API_BASE_URL`
(the dashboard's experiment-API target, read via `os.environ.get` in
`dashboard/app.py`, falling back to `http://127.0.0.1:8100` for a bare
host-run dashboard).

**Health checks and resource limits.** `api`/`experiment-api` each got a
Docker healthcheck hitting a new `GET /health` endpoint (added to
`experiment_api/app.py` this session -- `api/app.py` already had one
since Day 4); `dashboard`'s healthcheck uses Streamlit's own built-in
`/_stcore/health`. Every service sets `deploy.resources.limits.{cpus,
memory}`, which Docker Compose v2's CLI applies directly without Swarm.

**Clean shutdown procedure for benchmark workers.** `experiment_api/
runner.py`'s `ExperimentRunner.stop_workers()` was extended this session:
previously it only cancelled the asyncio worker tasks, which interrupts a
task's own `await process.communicate()` but never touches the real child
OS process underneath it -- an orphaned benchmark subprocess would keep
running after the container exited. It now terminates (SIGTERM, then
SIGKILL after `terminate_timeout_seconds`, default 10s) every still-running
subprocess and marks that experiment `cancelled` in the persistent status
store *before* cancelling the worker tasks, with `ProcessLookupError`
guards for the race where a subprocess already exited (e.g. cancelled via
the API moments earlier). Both Dockerfiles use exec-form `ENTRYPOINT`/`CMD`
so `docker stop`'s SIGTERM reaches uvicorn's lifespan shutdown directly,
and the `experiment-api` Compose service sets `stop_grace_period: 30s` to
give this real time to run. Verified by a new test,
`TestLifecycleCancel::test_shutdown_terminates_running_subprocess`
(exits the lifespan context with a job still running, asserts its stored
status becomes `cancelled` rather than staying `running` forever).

**Testing performed this session (real, not simulated).** Docker
Desktop's engine was not running at session start; it was started and
`docker version`/`docker info` confirmed live before building anything.
`docker build -f docker/api.Dockerfile ...` and `docker build -f
docker/dashboard.Dockerfile ...` both completed (exit 0). A full `docker
compose up --build` (api + experiment-api + dashboard) brought all three
containers to `healthy`; `curl` confirmed `/health` on `api` (showing
`model_loaded: true` against the real GGUF checkpoint) and
`experiment-api`, `/_stcore/health` on `dashboard`, a real `POST
/generate` against the containerized backend returned real generated
text, and `GET /experiment-configs` on the containerized experiment API
returned the real nine-entry registry. `docker compose down` completed
in ~2 seconds with no orphaned processes. The GPU Dockerfile/compose
override was not built or run here (no CUDA host available) -- stated
explicitly, not assumed to work. Found and fixed during this testing: the
original `GRAFANA_ADMIN_PASSWORD:?required` default broke plain `docker
compose up` even without the `monitoring` profile, because Compose
interpolates every service's env vars at parse time regardless of
profile -- switched to a labeled placeholder default instead (see
docs/deployment.md's troubleshooting section).

**Not built this session**: the GPU path is unverified by construction
(no CUDA host); no container-to-container TLS or auth (same local/dev
scope as every other day's API); a crashed (not gracefully stopped)
`experiment-api` container still leaves a `running` status record with a
stale PID after restart, since persistent status doesn't re-verify a PID
across a container restart -- a pre-existing Day 23 limitation, not
addressed by containerizing it.

## Day 25: end-to-end automated benchmark experiment suite

New `experiment_suite/` package, driven by a new nested Typer sub-app
(`python -m inference_optimizer experiment run --config <path>
[--dry-run] [--resume]`). Orchestrates existing, already-tested day
modules per `quantization_choices` entry -- it is deliberately an
orchestration layer, not a new measurement engine:

- `config.py`: `ExperimentSuiteConfig`/`QuantizationChoice`, same
  `load_*_config` pattern every other day's config module already uses.
  Rejects duplicate choice ids and an `eval_reference_choice_id` that
  doesn't name a configured choice before anything runs.
- `readiness.py`: real `detect_hardware()` plus a real attempt to load
  every referenced model config/workload/eval-dataset path and (for
  llama.cpp) confirm the GGUF checkpoint actually exists on disk --
  never a plausibility check on a path string. A blocking issue stops the
  whole run before any backend starts; `vllm` choices get a warning
  (this project's vLLM path has never run successfully here, CLAUDE.md
  Day 3/9).
- `state.py`: `SuiteState`/`ChoiceResult`/`SuiteStateStore`, one JSON
  file per run (`<output_dir>/<run_id>/state.json`), atomic
  write-then-rename -- same pattern as Day 23's `experiment_api/store.py`.
  Backs `--resume`.
- `sweep.py` (new logic, but entirely reused structure): a closed-loop
  concurrency sweep for one quantization choice, built from Day 14's own
  backend-start -> in-process `create_app` -> `httpx.ASGITransport` ->
  Day 10 `run_closed_loop` pattern (`optimizer/runner.py::_run_group`)
  copied verbatim rather than re-derived. Starts and stops its own
  backend in its own `try`/`finally`.
- `runner.py`: the orchestrator. Per choice: Day 6's `run_baseline`
  (warmup + workload + Day 8 profiling, raw+aggregate persistence) ->
  this package's `run_concurrency_sweep` (optional) -> Day 16's
  `run_evaluation` (optional) -> Day 16's `compare_runs` regression
  comparison against a configured reference choice (optional). Each
  choice runs inside its own `try`/`except`: a real exception marks only
  that choice `"failed"` with the real error message, and the suite
  continues with the next choice -- the brief's "failure recovery"
  requirement, verified by a unit test
  (`test_one_choice_failure_does_not_abort_the_suite`), not just
  asserted in a docstring. `--resume` reloads a prior `SuiteState` and
  skips any choice already `"completed"` (a `"failed"` one is retried).
  `backend_factory`/`token_counter` are threaded through every stage
  call (new params added to `run_concurrency_sweep` specifically this
  day, for the same testability reason every earlier day's
  `backend_factory` convention exists) so the suite's own orchestration
  can be unit-tested against a fake backend with no real
  subprocess/model/network call.
- `report.py`: ranks completed choices by mean successful throughput
  from the concurrency sweep, falling back to the baseline's own
  throughput when the sweep is disabled or unavailable
  (`metrics_source` field records which was actually used -- a real
  integration gap this session found and fixed, see below), among
  choices satisfying `max_p95_latency_ms`/`max_failure_rate`. "Best
  observed ... within this tested search space," never a claim of
  global optimality, same framing Day 14's optimizer already
  established. Writes `suite_report.json` and `suite_report.md`.
- `dry_run.py`: real readiness check plus the per-choice stage plan, no
  backend started -- `--dry-run` exits non-zero if readiness fails, so a
  config can be validated before spending any real compute.

**Clean shutdown (brief item 11)** is satisfied by construction, not a
new mechanism: `run_baseline`, `run_concurrency_sweep`, and
`run_evaluation` each already start and stop their own backend in their
own `try`/`finally`; this orchestrator launches no process of its own
outside those calls, so nothing is left running once a choice's stages
return, success or failure.

**A real smoke-test run** (`configs/full_experiment_smoke.yaml`: one
quantization choice, 2 workload samples, 1 warmup/repeat, a 2-level
concurrency sweep, no quality eval) completed in a few seconds against
the real GGUF checkpoint on this machine, readiness OK, baseline
completed, sweep completed, recommended its only choice. A `--resume`
rerun against the same fixed `run_id` completed in ~2.5 seconds and
confirmed via log output that the already-completed choice's
`backend_factory` was never called again (no re-measurement).
`configs/full_experiment.yaml` (the "full" campaign: both real
quantization choices, a 6-level sweep, quality eval with a regression
comparison) was validated via `--dry-run` only -- not run for real this
session, per the brief's explicit "Do not perform the full expensive
benchmark suite automatically unless resources permit."

**Integration problem found and fixed before any real run completed**: a
unit test exercising the recommendation stage with
`run_concurrency_sweep=False` found that every completed choice stayed
unranked (no recommendation at all) because the original
`build_suite_report` only ever read concurrency-sweep throughput. Fixed
by adding a baseline-throughput fallback (`_baseline_metrics` in
`report.py`) and recording which source was actually used, rather than
leaving a real gap for a user who disables the sweep to discover later.

10 new tests in `tests/unit/test_experiment_suite.py` (config
validation, readiness, dry-run plan, happy path, resume-skip, one-choice
failure not aborting the suite), all against a fake `InferenceBackend`
with injected `backend_factory`/`token_counter` -- no real
subprocess/model/network call. Full suite `pytest tests/unit
tests/integration -q` -> 470 passed, same 3 pre-existing unrelated
`test_hardware_detector.py` failures, 2 skipped. See
docs/experiment_suite.md.

## Not yet built

A real run confirming the
prefill-dominates-past-~1300-input-tokens-per-output-token extrapolation
at larger scales (within this model's native 32768-token window, but past
Day 12's ~4096 scope); a cache-capacity sweep beyond the single 1 MiB
vs. 2 GiB comparison; vLLM context-length/KV-cache comparison data
(blocked on a Linux+CUDA host, same gate as every prior day); the Day 11
saturation-phase SSE-timing measurement gap (fix would need to move
`_consume_sse_stream`'s clock start to before `client.stream()` is
entered, in both `benchmark/client.py` and `loadtest/request.py`, which
also still underestimates this day's throughput-phase TTFT/latency); a
real OOM/unsupported-after-startup case to exercise
`batching/runner.py`'s `saturation_unavailable_reason` path for real;
a real out-of-process network-hop measurement to move Day 13's
`network_client_overhead` rule past `inconclusive`; a Linux+CUDA host to
let Day 14's optimizer search space exercise its `vllm` branches for
real; fixing the empty-error-message gap in `api/app.py`'s
`/generate/stream` `TimeoutError` handling and re-tuning Day 15's demo
burst multiplier for a lower-failure-rate example run (both deliberately
left for a later day); evaluation harness,
dashboard, Docker/CI, config recommendation,
process-level profiling of the llama.cpp subprocess itself (vs. the
orchestrator), wiring the workload dataset into the Day 4 benchmark CLI
(which still takes a single repeated prompt), vLLM FP16/INT8/INT4
quantization runs (blocked on a Linux+CUDA host and, for INT8/INT4, on
wiring `--quantization` into `vllm_backend.py`'s launch command) — scoped
to later days per the 28-day plan.
