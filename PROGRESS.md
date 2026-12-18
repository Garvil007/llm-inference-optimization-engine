# Progress Log

## Day 0 — Project brief received

User specified the full 28-day LLM Inference Optimization Engine project
(objective, tech stack, 15 engineering requirements, daily-task workflow).
No code written yet; waiting for Day 1 task.

## Day 1 — Foundation scaffold

**Environment detected on this machine:**
- Windows 11 (10.0.26200), Python 3.12.0, AMD64, 16 logical cores, 16.54 GB RAM
- GPU: NVIDIA RTX 3050 Laptop, 4096 MiB VRAM, driver 566.36, CUDA 12.7, compute 8.6
- Disk: 57 GB free of 953 GB
- Docker 27.4.0 available

**Built:**
- `src/inference_optimizer/` package: `hardware/` (models + detector),
  `config/` (pydantic-settings), `logging/` (structlog setup),
  `cli/` (typer app with `hardware-info` command), `exceptions.py`.
- `pyproject.toml` with `core`, `gpu`, `dev`, `dashboard` dependency groups.
  `gpu` extra deliberately not installed (no CUDA toolkit confirmed, only
  the driver — see ARCHITECTURE.md).
- Unit tests: `tests/unit/test_hardware_detector.py`,
  `tests/unit/test_settings.py` — all hardware/software probes mocked.
- `.gitignore`, `.env.example`, `README.md`, `CLAUDE.md`, `ARCHITECTURE.md`.
- `Makefile` + `tasks.py` (cross-platform equivalent for Windows).

**Test/CLI results (measured, this session):**
- `pytest`: 13/13 passed.
- `ruff check src tests`: all checks passed.
- `mypy src`: no issues found (12 source files).
- `python -m inference_optimizer hardware-info` (both `--pretty` and
  `--no-pretty`): runs clean, correctly reports 8 physical / 16 logical
  cores, 16.54 GB RAM, RTX 3050 Laptop (4096 MiB, driver 566.36, compute
  8.6, via nvidia-smi fallback), ~1 TB disk, and Docker 27.4.0.

**Bugs found and fixed during verification (not caught by mocked unit
tests — only surfaced by actually running the CLI):**
1. `typer==0.12.5` + `click==8.5.1` crash on any boolean `Option` with
   `--flag/--no-flag` syntax (`TypeError: Secondary flag is not valid for
   non-boolean flag`) — a known upstream incompatibility. Fixed by pinning
   `click>=8.1,<8.2` in `pyproject.toml`.
2. Docker detection failed on Windows (`WinError 193: %1 is not a valid
   Win32 application`) because `docker` resolves via PATH to a `.cmd`
   shim, and `subprocess.run` can't exec that without a shell. Fixed by
   passing `shell=True` on Windows only (`sys.platform == "win32"`) in
   `detect_docker`/`_detect_gpu_via_nvidia_smi`.

**Unresolved / deferred:**
- `gpu` extra (torch, nvidia-ml-py) intentionally not installed/tested —
  only the NVIDIA driver is present, not a confirmed CUDA toolkit.
- No git repository initialized yet (not requested for Day 1).
- Hardware/software probe branches not covered by mocked tests
  (`pynvml` success path, nvidia-smi unparsed-output path, CLI error
  path) are implemented but only exercised via the manual CLI run above,
  not asserted in `tests/`; coverage is 66% (`hardware/detector.py` 68%,
  `cli/main.py` and `logging/setup.py` 0%/57% — CLI and logging setup
  have no dedicated tests yet).

## Day 2 — First operational inference backend

**Model selected:** Qwen2.5-0.5B-Instruct (Apache-2.0).
- Tokenizer/base repo: `Qwen/Qwen2.5-0.5B-Instruct`.
- GGUF: `Qwen/Qwen2.5-0.5B-Instruct-GGUF` @ commit
  `9217f5db79a29953eb74d5343926648285ec7e67` (verified via HF API this
  session), file `qwen2.5-0.5b-instruct-q4_k_m.gguf` (Q4_K_M, 491,400,032
  bytes, downloaded to `.cache/models/`).
- Context limit configured: 2048 tokens.

**Built:**
- `src/inference_optimizer/backends/`: `models.py` (ModelConfig,
  BackendConfig, HealthStatus, GenerationResult, etc.), `base.py`
  (`InferenceBackend` ABC), `llama_cpp_backend.py`, `vllm_backend.py`,
  `registry.py` (`create_backend`), `config_loader.py`
  (`load_model_config`).
- `configs/models/qwen2.5-0.5b-instruct.yaml`.
- CLI commands: `backend-status --backend <llama-cpp|vllm>`,
  `generate "<prompt>" [--stream/--no-stream] [--backend ...] [--config ...]`.
- Unit tests (mocked `httpx.MockTransport`, no real subprocess):
  `test_llama_cpp_backend.py` (8), `test_vllm_backend.py` (5),
  `test_config_loader.py` (3), `test_backend_registry.py` (3).
- Optional real-backend smoke test:
  `tests/integration/test_llama_cpp_smoke.py`, skipped unless
  `RUN_REAL_BACKEND_TESTS=1`.

**Real inference verified this session (not simulated):**
- `backend-status --backend llama-cpp`: started `llama_cpp.server` as a
  subprocess, health check returned `{"healthy": true, "model_loaded": true}`.
- `generate "What is the capital of France? Answer in one short sentence." --max-tokens 40`
  (streaming): produced "Paris, the capital of France, is located in the
  Île de la Cité region." (an accented character rendered as `�` in the
  Windows console due to cp1252 encoding — a display issue, not a
  generation bug; the raw HTTP response bytes were correct UTF-8).
- `generate "Name one primary color." --no-stream --max-tokens 20`:
  produced "The primary color is red."
- `backend-status --backend vllm`: correctly raised
  `UnsupportedHardwareError` ("vLLM has no official Windows build...") and
  exited 1 — the intended behavior per the brief's "enabling actual
  execution only when hardware and dependencies support it," not a defect.
- `RUN_REAL_BACKEND_TESTS=1 pytest tests/integration/test_llama_cpp_smoke.py -v -s`:
  1 passed in 2.93s (real model load + real generation).

**Bugs found and fixed during verification (only surfaced by running a
real backend, not by the mocked unit tests):**
1. `pip install llama-cpp-python` failed to build from source (no C/C++
   compiler on this machine — `CMake Error: No CMAKE_C_COMPILER could be
   found`). Fixed by installing the prebuilt CPU wheel from
   `https://abetlen.github.io/llama-cpp-python/whl/cpu` instead; documented
   in `pyproject.toml` and README.
2. `llama_cpp.server --help` crashed with a `UnicodeEncodeError` under the
   Windows cp1252 console codepage — cosmetic, `--help` only, no effect on
   real usage (confirmed by running the server for real immediately after).
3. **Subprocess stdout pipe deadlock** (the significant one): the first
   real `backend-status` run hung for the full 60s startup timeout and
   failed with `BackendStartupError`. Root cause: `llama_cpp.server`'s
   startup log (chat-template dump) is large enough to fill the OS pipe
   buffer; nothing was draining `asyncio.subprocess.PIPE` concurrently, so
   the subprocess blocked on a full buffer before ever printing "Uvicorn
   running". Fixed by adding a background `_pump_output()` task in both
   `LlamaCppBackend` and `VLLMBackend` that continuously drains stdout into
   a bounded tail buffer. Re-ran after the fix: ready in ~4s.

**Test/CLI results (measured, this session):**
- `pytest`: 32 passed, 1 skipped (the real-backend test, opt-in) — plus
  the 1 real-backend test passing separately when explicitly enabled.
- `ruff check src tests`: all checks passed.
- `mypy src`: no issues found (19 source files).
- Coverage: 63% overall (`backends/models.py`, `config_loader.py`,
  `registry.py` 100%; `llama_cpp_backend.py` 57%, `vllm_backend.py` 50% —
  the un-mocked subprocess-lifecycle lines are covered only by the manual
  CLI runs and the opt-in smoke test above, not asserted in the default
  suite).

**Unresolved / deferred:**
- `vllm` extra not installed/tested anywhere (no Linux+CUDA host
  available) — `VLLMBackend`'s HTTP/streaming code path is verified via
  mocked transport only; its subprocess-launch path has never run for
  real against an actual vLLM server.
- `cli/main.py`'s new commands have no dedicated unit tests (only manual
  CLI runs); CLI coverage remains 0% in the automated suite.
- No benchmarking/metrics yet — this day only proves one backend works
  end-to-end, not its performance.

## Day 3 — Production-style FastAPI service

**Built:**
- `src/inference_optimizer/api/`: `schemas.py` (`GenerateRequest`,
  `GenerateResponse`, `ModelInfo`, `HealthResponse`, `ErrorResponse`),
  `config.py` (`ApiSettings`, env prefix `INFERENCE_OPTIMIZER_API_`),
  `concurrency.py` (`ConcurrencyLimiter` — bounded admission, rejects
  immediately over the limit instead of queueing), `metrics.py`
  (hand-rolled Prometheus text exposition, no new dependency), `app.py`
  (`create_app()` — FastAPI app factory, routes, request-ID/logging
  middleware, exception handlers).
- Routes: `GET /health`, `GET /models`, `POST /generate`,
  `POST /generate/stream` (SSE), `GET /metrics`.
- CLI: `python -m inference_optimizer serve [--host] [--port]` (lazy
  `uvicorn`/`fastapi` imports so the other CLI commands never require
  the `serving` extra).
- Small backend edit (both `LlamaCppBackend` and `VLLMBackend`): optional
  `seed` passthrough in the chat-completions payload when the caller
  supplies one, so the API's `seed` field has somewhere to go.
- `tests/unit/test_api.py` (15 tests) against a fake `InferenceBackend`
  (`FakeBackend`) — no real subprocess spawned: valid requests, malformed
  input (empty prompt, out-of-range temperature, missing field), backend
  unavailability (`BackendConnectionError` → 503), timeout (slow backend +
  short `timeout_seconds` → 504), request-ID echo, SSE streaming (chunks +
  `[DONE]`, and an error event mid-stream), concurrency admission (429 when
  `concurrency_limit=1` and a second request arrives while the first is
  still in flight, using `httpx.AsyncClient` + `ASGITransport` for real
  overlap), and `/metrics` content.
- Added `fastapi` to the `dev` extra (tests need `TestClient`, not just
  `serving` users) and pinned `llama-cpp-python==0.3.2` exactly in
  `serving` (see bug below).

**Design decisions:**
- The backend stays framework-agnostic: `create_app(settings, backend)`
  accepts an already-constructed `InferenceBackend`; production (`serve`)
  leaves it `None` and the FastAPI `lifespan` builds one via the existing
  `create_backend`/`load_model_config`. Tests inject a fake backend
  directly — `api/app.py` imports nothing backend-implementation-specific.
- Bounded admission over queueing: `ConcurrencyLimiter` is a plain counter
  + `asyncio.Lock` (not `asyncio.Semaphore`, which has no non-blocking
  try-acquire in asyncio) that rejects immediately with 429 past the
  limit, so load past capacity fails fast instead of piling up latency.
- Streaming admission is acquired *before* `StreamingResponse` is
  constructed, not inside the generator: once the ASGI response starts
  streaming, status 200 is already committed, so an `AdmissionRejected`
  raised mid-generator could never become a 429. The non-streaming
  `/generate` path doesn't have this constraint and uses a normal
  `async with limiter.admit():`.
- Streaming timeout is enforced per-chunk against a wall-clock deadline
  (`asyncio.wait_for(stream.__anext__(), timeout=remaining)`), not a
  single overall `wait_for` around the whole generator — a single
  `wait_for` can't time out a generator that's still actively yielding one
  chunk every few ms but never finishing within the window otherwise. A
  timeout or backend error mid-stream yields one `data: {"error": ...}`
  SSE event rather than changing the HTTP status (can't, after streaming
  started) — documented in the README.
- Metrics are a hand-rolled Prometheus text exposition format, not
  `prometheus_client` — three counters/gauges don't justify a new
  dependency; swap in the real client library later if cardinality grows.
- `seed` is passed through to the backend only when the caller supplies
  it (`payload["seed"] = ...` only if not `None`), so existing behavior
  and existing tests are unaffected when it's omitted.

**Real end-to-end verification (not simulated):**
- `python -m inference_optimizer serve --port 8000` against the real
  Qwen2.5-0.5B-Instruct GGUF via `LlamaCppBackend`:
  - `GET /health` → `{"healthy":true,"backend_type":"llama-cpp","detail":"Reachable at http://127.0.0.1:8731.","model_loaded":true}`
  - `GET /models` → `[{"name":"qwen2.5-0.5b-instruct","backend":"llama-cpp","context_limit":2048,"quantization":"Q4_K_M","license":"apache-2.0"}]`
  - `POST /generate {"prompt":"What is the capital of France? Answer in one short sentence.","max_tokens":40}`
    → `{"text":"The capital of France is Paris.", ..., "latency_seconds":0.609}`
  - `POST /generate/stream {"prompt":"Name one primary color.","max_tokens":20}`
    → six `data: {"text": ...}` SSE events ("One primary color is red.")
    followed by `data: [DONE]`.
  - Malformed request (`{"prompt":""}`) → `422` (schema validation).
  - `X-Request-ID: real-check-1` sent on request → echoed back verbatim in
    both the response header and the JSON body's `request_id` field.
  - `GET /metrics` after the above → non-zero `inference_optimizer_requests_total`
    counters per method/path/status and a populated `_duration_seconds_sum`.
  - Server shut down cleanly afterward (`llama_cpp.server` subprocess and
    the uvicorn process both terminated; a follow-up `GET /health` timed
    out/refused as expected).

**Bugs found and fixed during verification (only surfaced by running the
real server, not by the mocked unit tests):**
1. **llama-cpp-python 0.3.38 crashes on this CPU.** The prebuilt CPU wheel
   for `llama-cpp-python` versions newer than 0.3.2 (confirmed through
   0.3.38, the latest at the time) raises
   `OSError: [WinError -1073741795]` (`STATUS_ILLEGAL_INSTRUCTION`) inside
   `llama_backend_init()` on this AMD Ryzen 7 5800H, even though Day 2's
   session worked (it must have resolved an older build). Root-caused by
   trying `llama-cpp-python==0.3.2` from the same wheel index, which
   starts and serves real completions cleanly. Pinned exactly in
   `pyproject.toml` with a comment; re-verify before ever bumping it.
2. **Port collision between the API and the backend's internal server.**
   The API's own `serve --port 8731` collided with `BackendConfig`'s
   default internal port (also 8731) — the llama.cpp subprocess bound
   8731 first, then uvicorn failed with `[Errno 10048] ... only one usage
   of each socket address`. Not a code bug — a test-run mistake caught
   immediately via the real server log; documented the two separate ports
   in the README example (`serve --port 8000`, backend stays on 8731).
3. `sse_starlette`/`starlette_context`/`uvicorn`/`fastapi` were missing
   from this environment at the start of the session (a previous Day 2
   session likely had them in a different environment); reinstalled per
   the `serving` extra.

**Test/CLI results (measured, this session):**
- `pytest tests/unit/test_api.py -v`: 15/15 passed.
- `pytest` (full suite): 44 passed, 1 skipped (opt-in real-backend test),
  **3 pre-existing failures** in `tests/unit/test_hardware_detector.py`
  (`TestDetectGPU`) — unrelated to any Day 3 change (`hardware/detector.py`
  was not touched this session). Root cause: `nvidia-ml-py` (a transitive
  dependency of an unrelated package, `ultralytics`, already present in
  this global Python environment) is now importable, so `detect_gpu()`
  takes the real `pynvml` path and returns the real GPU instead of the
  `nvidia-smi`-fallback path those three tests expect when they only mock
  `shutil.which`/`subprocess.run`. Pre-existing test gap from Day 1
  (mocks never patched the `pynvml` import path), not a regression from
  today — left unfixed since it's out of Day 3's scope.
- `ruff check src tests`: all checks passed.
- `mypy src`: no issues found (25 source files).

**Unresolved / deferred:**
- The 3 pre-existing `test_hardware_detector.py` failures above (Day 1
  test gap, exposed by an unrelated package in this environment).
- `vllm` backend still untested for real (same as Day 2 — no Linux+CUDA
  host).
- No auth/rate-limiting beyond the concurrency admission control; the API
  is explicitly local/dev-only per the README's deployment note.
- `api/app.py` middleware/exception-handler lines aren't separately
  coverage-measured here (not run with `--cov` this session), but every
  branch is exercised by at least one of the 15 API tests plus the real
  end-to-end run above.

## Day 4 — Core inference performance measurement system

**Built:**
- `src/inference_optimizer/benchmark/`: `models.py` (`RequestObservation`,
  `MetricStats`, `BenchmarkSummary`, `BenchmarkResult`), `token_counter.py`
  (`TokenCounter` protocol, `HFTokenizerCounter`, `FixedTokenCounter`,
  `WhitespaceApproxCounter`), `aggregate.py` (`summarize()`, percentile/
  stddev math, aggregation policies), `client.py` (`BenchmarkClient`,
  clock-injectable `_consume_sse_stream`).
- `docs/benchmarking.md` — full writeup of TTFT/TPOT/inter-token-latency/
  throughput/end-to-end-latency definitions and the warmup/failure/missing-
  token/percentile policies (required deliverable, not just a code comment).
- CLI: `python -m inference_optimizer benchmark PROMPT [--base-url]
  [--iterations] [--warmup] [--tokenizer-repo] [--config] [--max-tokens]` —
  runs sequentially against a running API server, prints the aggregate
  summary, writes raw observations + summary to
  `results/benchmark_<timestamp>.json`.
- New `benchmark` extra (`tokenizers>=0.19,<1.0`) in `pyproject.toml` for
  real per-model token counts; optional, `HFTokenizerCounter` degrades to
  `method="unavailable"` without it rather than crashing.
- `tests/unit/test_token_counter.py` (8 tests), `test_benchmark_aggregate.py`
  (9 tests, hand-computed percentile/stddev values), `test_benchmark_client.py`
  (12 tests, fully deterministic via an injected fake clock + `httpx.MockTransport`
  — no real sleeps anywhere).

**Design decisions:**
- Only 3 `time.perf_counter()` samples per request (start, first non-empty
  content, stream end) — never one per SSE chunk, since a chunk is not a
  token and per-chunk timing would imply a false granularity. TPOT is
  derived arithmetically from these 3 samples plus the token count, not
  from per-token timestamps (this system does not measure true inter-token
  latency — documented explicitly in docs/benchmarking.md, including why
  TPOT is a different statistic from it).
- Token counting prefers the real model tokenizer (`HFTokenizerCounter`,
  method `"tokenizer"`) over counting SSE chunks or words, per the literal
  "never assume one SSE event or streaming chunk equals one token"
  instruction. `FixedTokenCounter` exists purely so tests can assert exact
  TPOT/throughput arithmetic without a real tokenizer dependency.
- `_consume_sse_stream(lines, clock)` is a free function taking a plain
  `AsyncIterator[str]` and an injectable clock callable, independent of
  httpx — this is what makes `test_benchmark_client.py` fully deterministic
  (a fake clock supplies exact timestamps; no `asyncio.sleep` anywhere in
  the test suite) while the real `BenchmarkClient.run_one()` wires in
  `response.aiter_lines()` and `time.perf_counter` unchanged.
- Aggregation policies (warmup exclusion, failed-request exclusion,
  per-metric missing-data handling, linear-interpolation percentiles,
  sample stdev) are stated as an explicit module docstring in
  `aggregate.py` and mirrored in docs/benchmarking.md, per the "define
  clear policies" instruction — not left to be inferred from the code.
- Sequential requests only (no concurrency) — Day 4's brief is measurement
  correctness, not load generation; concurrent/sustained-load benchmarking
  is left for a later day, consistent with "no speculative abstraction."

**Real end-to-end verification (not simulated):** started the real API
server (`serve --port 8000`) against the actual Qwen2.5-0.5B-Instruct GGUF,
installed the `tokenizers` package, and ran:
```
python -m inference_optimizer benchmark "Name one primary color." \
  --base-url http://127.0.0.1:8000 --iterations 8 --warmup 2 --max-tokens 20
```
Real measured results (6 measured requests after 2 warmup, 0 failures,
`token_count_method: "tokenizer"` on every observation — confirmed the
actual Qwen2.5-0.5B-Instruct tokenizer was downloaded and used, not an
estimate):
- TTFT (ms): p50 23.93, p95 24.65, p99 24.74, mean 24.00, stddev 0.50
- Latency (ms): p50 133.49, p95 308.57, p99 354.43, mean 172.34, stddev 94.83
- TPOT (ms): p50 21.77, p95 22.27, p99 22.35, mean 21.26, stddev 1.61
- Throughput (tok/s): p50 45.20, p95 52.36, p99 54.20, mean 46.53, stddev 4.02

Raw observations + this summary written to
`results/benchmark_20261124T172233Z.json` (gitignored, kept locally).
Server shut down cleanly afterward (confirmed `GET /health` refused).

**Bug found and fixed during verification:** installing the `tokenizers`
package pulled in `huggingface-hub`, which upgraded `click` to 8.5.1 —
reopening the exact Day 1 bug (typer's `--flag/--no-flag` options crash on
`click>=8.2`). Fixed by re-pinning `click<8.2,>=8.1` after installing
`tokenizers`; confirmed `hardware-info` still works. This is an inherent
tension between `benchmark`'s dependency tree and the `click` pin — anyone
installing the `benchmark` extra should re-check `pip show click` afterward
until a cleaner fix (e.g. vendoring just the tokenizer load, or a stricter
constraints file) is worth the complexity.

**Test/CLI results (measured, this session):**
- `pytest tests/unit/test_token_counter.py tests/unit/test_benchmark_aggregate.py tests/unit/test_benchmark_client.py`:
  25/25 passed.
- `pytest` (full suite): 69 passed, 1 skipped (opt-in real-backend test),
  same **3 pre-existing failures** in `test_hardware_detector.py` as Day 3
  (unrelated environment issue, not touched again this session).
- `ruff check src tests`: all checks passed.
- `mypy src`: no issues found (30 source files).

**Unresolved / deferred:**
- The 3 pre-existing `test_hardware_detector.py` failures (still Day 1
  scope, still out of today's scope).
- No concurrent/load benchmarking yet — sequential only, by design this
  session; throughput under concurrent load is a different measurement
  than the per-request throughput reported here.
- Inter-token latency (the actual per-token-gap distribution) is not
  measured and is explicitly documented as out of reach without backend-
  side per-token timestamps or one-SSE-event-per-token framing.
- The `click`/`tokenizers` dependency tension noted above.

## Day 5 — Reproducible workload generation framework

**Built:**
- `src/inference_optimizer/workload/`: `models.py` (`PromptRecord`,
  `WorkloadManifest`), `dataset.py` (JSONL load/save), `generator.py`
  (`generate_dataset()` — 5 categories x 3 tiers x 2 variants, tokenizer-aware
  padding), `validator.py` (`validate_dataset()` — errors vs. warnings),
  `sampler.py` (`sample_records()` — seeded, reproducible), `manifest.py`
  (`build_manifest()`/`save_manifest()` — sha256 of generator + dataset).
- `docs/workload.md` — categories/tiers, reproduction steps, clamping policy,
  why no copyrighted text is used.
- CLI: `workload-generate [--path] [--tokenizer-repo] [--config]
  [--dataset-version] [--seed]`, `workload-validate [--path]`,
  `workload-sample [--path] --count --seed [--category]... [--input-length]...`.
  `--path` on all three accepts any JSONL — the "user-provided datasets"
  option is just pointing `--path` elsewhere.
- `data/workloads/prompts_v1.jsonl` (30 records) + `prompts_v1.manifest.json`
  — version-controlled (unlike `results/`, which is gitignored run output).
- `tests/unit/test_workload_{generator,validator,sampler,dataset,manifest}.py`
  (30 tests total; generator tests use `WhitespaceApproxCounter` — offline,
  deterministic — not a real tokenizer, to stay network-independent).

**Design decisions:**
- Prompts are `header + padding + footer`; padding only ever adds/removes
  whole filler units (a coarse paragraph, then a fine sentence for precise
  top-up) — the footer (the actual question/instruction/record) is never
  touched, so padding can never corrupt the task itself.
- The 2048-token input tier is clamped during generation to
  `context_limit - output_target_tokens - safety_margin` (1760 for this
  model), not the raw label — a literal 2048-token prompt would leave zero
  room for any output in a 2048-token-context model. `input_length_target`
  (label) and `input_tokens_measured` (real count) are kept as separate
  `PromptRecord` fields specifically so this is never hidden, mirroring Day
  4's target-vs-observed discipline for output tokens.
- Token length is reused from Day 4's `TokenCounter` infrastructure
  (`HFTokenizerCounter`/`WhitespaceApproxCounter`) rather than duplicating
  tokenization logic — one `.count()` interface for both benchmarking and
  workload generation.
- Validation separates **errors** (duplicate ids, empty prompts, zero token
  counts, exceeding the model's context budget) from **warnings** (measured
  length far from target) — a user-provided dataset may legitimately miss
  exact target lengths without being unusable.
- Sampling uses its own seeded `random.Random` instance per call, never the
  shared global `random` module, so sampling is reproducible independent of
  what else in the process has consumed randomness.
- All prompt content (headers, filler paragraphs, footers/questions) is
  original text written for this project — no existing dataset, benchmark
  suite, or licensed corpus is used, per the brief's explicit instruction to
  avoid copyrighted/restricted datasets.

**Real end-to-end verification (not simulated):** ran
`workload-generate` against the real `Qwen/Qwen2.5-0.5B-Instruct` tokenizer:
- 30 records written to `data/workloads/prompts_v1.jsonl`; `workload-validate`
  reports **0 errors, 0 warnings** — the real tokenizer's word/token ratio
  landed every record within tolerance (e.g. `short_qa-128-1` measured 126
  tokens against a target of 128; `short_qa-512-1` measured 507 against 512).
- All ten 2048-tier records measured 1752–1759 input tokens; combined with
  their 256-token output target, every one sums to 2008–2015 — safely under
  the model's 2048-token context limit (confirmed by inspecting the real
  generated file, not assumed).
- `workload-sample --count 3 --seed 7` run twice produced the identical
  sequence of record ids both times (`summarization-2048-1`,
  `short_qa-2048-1`, `code_generation-128-1`); `--category code_generation`
  correctly restricted the sample pool.

**Test/CLI results (measured, this session):**
- `pytest tests/unit/test_workload_*.py`: 30/30 passed (one assertion
  adjusted after discovering paragraph-granular padding legitimately
  undershoots the target with a crude word-count counter — fixed by adding
  a fine-grained filler sentence for top-up, which also improved real-world
  accuracy, not just the test).
- `pytest` (full suite): 99 passed, 1 skipped, same 3 pre-existing
  `test_hardware_detector.py` failures as Days 3–4 (unrelated, untouched).
- `ruff check src tests`: all checks passed.
- `mypy src`: no issues found (37 source files).

**Unresolved / deferred:**
- The 3 pre-existing `test_hardware_detector.py` failures (still Day 1
  scope).
- Dataset reproducibility is pinned to a tokenizer *repo id*, not a
  specific HF revision/commit SHA — a future change to that repo's
  `tokenizer.json` could shift measured lengths on a later regeneration;
  documented as a caveat in docs/workload.md rather than solved today.
- The workload dataset is not yet wired into the Day 4 benchmark CLI (which
  still takes a single repeated prompt) — that integration is left for a
  future day, consistent with "implement only today's scope."

## Day 6 — End-to-end baseline benchmark

**Built:**
- `src/inference_optimizer/baseline/` — new module:
  - `models.py`: `RunMetadata`, `SoftwareVersions`, `MemorySample`,
    `RepeatResult`, `BaselineReport`.
  - `config.py`: `BaselineConfig` (pydantic, YAML-loaded) + `load_baseline_config`.
  - `metadata.py`: `collect_run_metadata` — run id, git commit hash (`git
    rev-parse HEAD`, degrades to `None` + reason), installed package
    versions (`importlib.metadata`, `None` if not installed), full
    `HardwareReport` (Day 1), model/backend config snapshots.
  - `resources.py`: `sample_memory` — process RSS via `psutil`, GPU memory
    used via `pynvml` (device 0), both degrading to `None`/`"unavailable"`
    on any failure.
  - `runner.py`: `run_baseline` — verifies backend readiness
    (`start()`+`health_check()`), discards `warmup_count` requests, samples
    the Day 5 workload **once** (fixed across repeats), runs `repeats`
    sequential passes (concurrency=1) driving the `InferenceBackend`
    directly (no HTTP layer), reuses Day 4's `summarize()` unmodified per
    repeat, and writes JSONL (raw observations) + JSON (full report) + CSV
    (per-repeat summary) to `output_dir`. Accepts optional `token_counter`/
    `backend_factory` injection points for testing.
- `configs/baseline.yaml` — default run config.
- CLI: `python -m inference_optimizer baseline --config configs/baseline.yaml`
  (new command; kept separate from Day 4's `benchmark`, which has an
  incompatible single-prompt/running-server contract — see docs/baseline.md
  naming note).
- `docs/baseline.md` — full writeup: readiness/warmup/repeat policy, metrics,
  provenance fields, the GPU-memory-is-whole-device-not-process caveat
  (confirmed by the real run below, since this backend is CPU-only), and the
  unavailable-backend path.
- Tests: `tests/unit/test_baseline_config.py` (4),
  `tests/unit/test_baseline_resources.py` (4),
  `tests/unit/test_baseline_metadata.py` (5),
  `tests/unit/test_baseline_runner.py` (5) — all against a `FakeBackend`
  double and `FixedTokenCounter`, no real subprocess/model/network call.

**Design decisions:**
- Drives `InferenceBackend` directly rather than through the Day 3 HTTP API:
  a baseline run needs nothing already running, only a model file (and, for
  llama.cpp, a CPU) — simpler failure mode for "verify readiness first."
- "Fixed workload" means `sample_records()` is called once before the repeat
  loop and the exact same prompts/order are reused every repeat — only the
  backend's own run-to-run variance differs, not the input.
- Backend-unavailable short-circuits before any output file is written:
  `BaselineReport.status="unavailable"` with the real exception as
  `unavailable_reason`, so a failed run can never be mistaken for a zero- or
  near-zero-latency successful one.
- `token_counter`/`backend_factory` are optional constructor-style injection
  points on `run_baseline` (mirrors `BenchmarkClient`'s `http_client` param)
  so tests exercise the full orchestration without a real tokenizer download
  or subprocess.

**Real end-to-end verification (measured, this session):**
- Ran `python -m inference_optimizer baseline --config configs/baseline.yaml`
  against the real llama.cpp backend (Qwen2.5-0.5B-Instruct GGUF) with the
  real HF tokenizer: 6 sampled prompts x 3 repeats = 18 requests, all
  succeeded (`failure_rate: 0.0` every repeat).
- Measured p50 latency: repeat 0 = 3829.3 ms, repeat 1 = 5163.1 ms, repeat 2
  = 5980.5 ms (p95: 5239.3 / 8665.8 / 15170.8 ms). TTFT p50: 805.6 / 1019.4 /
  1338.9 ms. TPOT p50: 32.8 / 38.6 / 48.5 ms. Throughput p50: 19.0 / 11.0 /
  10.8 tok/s. req/s: 0.268 / 0.206 / 0.138.
- Latency grew across repeats; measured available RAM at run time was only
  2.41 GB free of 16.54 GB total — read as CPU/memory contention on this
  shared dev machine, not a runner bug; documented in docs/baseline.md as a
  noisy single-machine baseline, not a clean reference number.
- GPU memory sampled via `pynvml` (382.93 / 298.41 / 243.25 MB across the
  run) — confirmed this is whole-device usage, not attributable to this
  (CPU-only) backend; documented as a caveat rather than presented as the
  backend's own consumption.
- Git commit hash captured correctly: `c73c2ea7579fba717c964166c78620571e749440`.
- Output files confirmed on disk: `results/baseline/baseline_20261125T235104Z_
  {observations.jsonl (18 lines), report.json, summary.csv (3 rows)}` — not
  committed (gitignored, like all of `results/`).

**Test/CLI results (measured, this session):**
- `pytest tests/unit/test_baseline_*.py`: 18/18 passed.
- `pytest` (full suite): 117 passed, 1 skipped, same 3 pre-existing
  `test_hardware_detector.py` failures as every prior day (unrelated,
  untouched).
- `ruff check src tests`: all checks passed.
- `mypy src`: no issues found (43 source files).

**Unresolved / deferred:**
- The 3 pre-existing `test_hardware_detector.py` failures (still Day 1
  scope).
- GPU memory sampling is whole-device, not process-scoped — acceptable for
  now since this backend is CPU-only, but would need a different approach
  (e.g. diffing against a GPU-idle baseline, or a CUDA-capable backend that
  reports its own allocator stats) to attribute memory to the backend
  specifically on a GPU-serving setup.
- No config-recommendation or optimization logic yet — this is explicitly a
  measurement-only baseline, consistent with "establish measurement
  correctness first" from Day 4 and "implement only today's scope."

## Day 7 — Week 1 reporting, validation, and risk review

**Built:**
- `src/inference_optimizer/report/`: a report pipeline over Day 6's baseline
  artifacts — `parser.py` (reads the real JSON report + JSONL raw
  observations), `validate.py` (recomputes every aggregate from raw data via
  Day 4's `summarize()`, unmodified, and diffs against the stored values),
  `variability.py` (repeat-to-repeat mean/stddev/coefficient-of-variation per
  metric, `None` not `0` with < 2 repeats), `flags.py` (`run_unavailable`,
  `incomplete_repeats`, `requests_failed`, `aggregate_mismatch`,
  `low_available_memory`, `high_repeat_variability`,
  `gpu_memory_not_process_attributed`), `comparison.py` (internal-consistency
  checks only — explicitly no external SLA exists yet to compare against),
  `plots.py` (matplotlib Agg histograms for TTFT/latency/throughput, real
  data only outside tests), `content.py` + `markdown_renderer.py` +
  `html_renderer.py` (shared table data, two output formats), and
  `generator.py` (orchestrates all of the above, writes `report.md` +
  `report.html` + plot PNGs).
- New `report` CLI command: `python -m inference_optimizer report
  --baseline-report <path> --observations <path> --output-dir <dir>`.
- New `report` optional dependency group (`matplotlib>=3.8,<4.0`) in
  pyproject.toml.
- `docs/reporting.md`: metric definitions (pointers to Day 4/6 docs), flag
  definitions, the "no external baseline yet" comparison caveat, and
  measurement limitations.
- `docs/week1_report.md`: the Week 1 technical report — architecture
  overview, the real baseline run's findings (transcribed from the generated
  `reports/week1/report.md`), and a review of what's working/untested/risks
  for Week 2.
- `reports/week1/{report.md, report.html, ttft_distribution.png,
  latency_distribution.png, throughput_distribution.png}`: generated (not
  hand-written) from the real Day 6 artifacts
  (`results/baseline/baseline_20261125T235104Z_*`) via `python -m
  inference_optimizer report`.

**Design decisions:**
- Validation reuses Day 4's `summarize()` unmodified rather than
  reimplementing aggregation — a report pipeline that recomputed metrics
  differently than the runner that produced them would defeat the point of
  validating.
- Flags only annotate; they never mutate the stored numbers. A run with
  `requests_failed` or `aggregate_mismatch` still renders its full report —
  the flag is the signal to distrust it, not a reason to hide it.
- "Comparison against expectations" is implemented as internal-consistency
  checks (TTFT p50 <= latency p50) plus an explicit `no_external_baseline`
  note, not a fabricated target number — there is no documented SLA for this
  model+hardware combination yet, and inventing one would violate the
  project's no-fabrication rule.
- Markdown and HTML renderers share table-building logic (`content.py`) so
  the two formats can't drift apart in content, only in layout.
- Plots skip a metric entirely (rather than drawing a 1-point "distribution")
  when fewer than 2 real successful observations have that field.

**Real end-to-end verification (measured, this session):**
- Ran `python -m inference_optimizer report` against the real Day 6
  artifacts. Output: 3 flags surfaced on the real run —
  `low_available_memory` (2.41 GB free), `high_repeat_variability`
  (throughput p50 CV = 0.34, over the 0.3 threshold), and
  `gpu_memory_not_process_attributed` (informational). All 3 repeats'
  validation passed (`OK`) — the stored aggregates are exactly reproducible
  from the raw JSONL, confirming no drift between what the baseline runner
  computed and what's on disk.
- Confirmed on disk: `reports/week1/report.md` (58 lines, correct hardware/
  model/metrics tables, correct git commit hash) + `report.html` + 3 real
  PNG plots, all non-empty.

**Test/CLI results (measured, this session):**
- New tests: `test_report_parser.py` (4), `test_report_analysis.py` (10),
  `test_report_plots.py` (3, fixture data explicitly labeled `_FIXTURE_*` in
  the module docstring and constant names), `test_report_render.py` (4),
  `tests/integration/test_week1_pipeline.py` (3 — workload generation
  through report creation, offline via FakeBackend/WhitespaceApproxCounter).
  24/24 new tests passed.
- `pytest` (full suite): 141 passed, 1 skipped, same 3 pre-existing
  `test_hardware_detector.py` failures as every prior day (unrelated,
  untouched).
- `ruff check src tests`: all checks passed.
- `mypy src`: no issues found (55 source files).

**Unresolved / deferred (see docs/week1_report.md's full review):**
- The 3 pre-existing `test_hardware_detector.py` failures (still Day 1
  scope).
- No controlled/isolated-machine run exists yet to separate "this model's
  real latency" from "this shared dev machine's contention at the time" —
  the `low_available_memory` and `high_repeat_variability` flags on the real
  run document the open question rather than resolving it.
- vLLM remains entirely unexercised end-to-end (no Linux+CUDA host); no
  concurrency > 1 has been measured anywhere yet; no quantization/batching
  comparison exists yet (all explicitly Week 2+ scope).

## Day 8 — Hardware-level resource profiling

**Built:**
- `src/inference_optimizer/profiler/{models,sampler,background,storage,plot}.py`
  — background CPU/RAM/process/GPU sampling at a configurable interval
  (`BackgroundProfiler`, daemon thread, `time.monotonic()` timestamps),
  CSV (stdlib)/Parquet (pyarrow) persistence, and a Plotly HTML
  visualization. See docs/profiling.md.
- Wired into `baseline/runner.py`: `BaselineConfig.enable_profiling`
  (default `True`) / `.profiling_interval_seconds` (default `0.5`); the
  profiler starts after the backend's health check and stops after the
  last repeat, writing `baseline_<timestamp>_resource_samples.{csv,parquet}`
  and `_resource_profile.html`, recorded on `BaselineReport.resource_profile`
  tied to the same `run_metadata.run_id`.
- New `pyproject.toml` `profiling` extra (plotly, pyarrow), duplicated into
  `dev` so the test suite exercises the real plot/Parquet code paths.

**Design decisions:**
- Every resource metric degrades to `None` independently on read failure or
  missing hardware (no GPU, no pynvml, a single unsupported metric like
  power) — never a fabricated 0 or a whole-sample failure from one missing
  field.
- GPU metrics are explicitly device-wide, never process-attributed (same
  caveat as Day 6's pynvml memory note) — `ResourceSample`'s docstring and
  docs/profiling.md both call this out.
- Overhead measurement is the profiler's own per-sample collection cost
  (`sample_duration_ms` → `OverheadSummary`), not a profiled-vs-unprofiled
  inference-latency comparison — that would need a second run this project
  doesn't fabricate.
- Background sampling runs on a daemon thread with `start()` returning
  immediately — never blocks the asyncio event loop driving inference
  requests; verified in `test_profiler_background.py` with a stubbed slow
  sampler.
- Plots omit GPU traces entirely (not a flat zero line) when no GPU was
  detected in the samples, and `write_parquet` returns `None`/logs rather
  than raising when pyarrow isn't installed.

**Real end-to-end verification (measured, this session):** ran
`python -m inference_optimizer baseline --config configs/baseline.yaml`
with the profiler live against the real llama.cpp/Qwen2.5-0.5B-Instruct
backend (run_id `e97d386c-24bd-4d9b-a444-ea8ff5450cf9`). Produced 182 real
samples over ~91s at the default 0.5s interval; overhead mean 33.8ms/sample
(6.75% of the interval), max 376.8ms (first sample, pynvml init cost).
**Confirmed limitation found by actually running it:** `backends/
llama_cpp_backend.py` runs `llama_cpp.server` as a separate subprocess, so
the profiler's `process_cpu_percent`/`process_rss_mb` measure this CLI's own
orchestrator process, not the inference engine — no process-level
bottleneck claim about the model itself can be made from those fields for
this backend; only system-wide CPU/RAM and device-wide GPU fields reflect
activity outside the orchestrator. Documented in docs/profiling.md as
limitation #1, not glossed over. GPU utilization/memory were real and
nonzero throughout despite this being a CPU-only backend — confirms the
device-wide-not-process-attributed caveat with real data, not assumption.

**Test/CLI results (measured, this session):**
- New tests: `test_profiler_sampler.py` (7, mocked psutil/pynvml success,
  failure, and partial-failure-per-metric paths), `test_profiler_background.py`
  (6, non-blocking start, monotonic ordering, overhead summary, misuse
  guards), `test_profiler_storage.py` (3, CSV round-trip + both Parquet
  paths), `test_profiler_plot.py` (3, real HTML output, GPU-trace
  inclusion/omission, minimum-sample skip). 19/19 new tests passed.
- `pytest` (full suite): 160 passed, 1 skipped, same 3 pre-existing
  `test_hardware_detector.py` failures as every prior day (unrelated,
  untouched).
- `ruff check src tests`: all checks passed.
- `mypy src`: no issues found (61 source files).

**Unresolved / deferred:**
- Process-specific metrics don't reach inside the llama.cpp subprocess (see
  limitation above) — Week 2 profiling work should attach to that
  subprocess's own PID if per-process inference-engine CPU/RAM is needed.
- No optimizations attempted or implemented this day, per the brief.
- Benchmark client (`benchmark/client.py`, the Day 4 HTTP-based measurement
  path) was not wired to the profiler — only the Day 6 baseline runner was,
  to keep this day's scope to one clear integration point.
  comparison exists — all explicitly Week 2+ scope.

## Day 9 — Quantization benchmarking framework

**Built:**
- `src/inference_optimizer/quantization/` package: `models.py`
  (`QuantizationExperimentSpec`/`Result`/`ComparisonRow`/`MatrixReport`),
  `config.py` (`QuantizationMatrixConfig` + loader), `runner.py`
  (`run_quantization_matrix` — one Day 6 `run_baseline()` call per
  experiment, reusing it unmodified), `comparison.py` (builds comparison
  rows from completed experiments only, sets `confounded_by_backend`),
  `plots.py` (matplotlib bar charts), `findings.py` (Markdown findings
  document renderer).
- `configs/quantization_matrix.yaml`: 5 experiments — `llama_cpp_q4_k_m`,
  `llama_cpp_q8_0` (both llama.cpp, same model/tokenizer/revision, only the
  GGUF quant differs), and `vllm_fp16`/`vllm_int8`/`vllm_int4` (kept in the
  matrix to record *why* they can't run on this machine, not as three
  separate failed quantization attempts).
- `configs/models/qwen2.5-0.5b-instruct-q8_0.yaml` + downloaded
  `.cache/models/qwen2.5-0.5b-instruct-q8_0.gguf` (675 MB, same repo/revision
  as the existing Q4_K_M config) — needed for a genuinely isolated
  quantization comparison (same model family, only quant differs).
- `python -m inference_optimizer quantization-benchmark` CLI command.
- `docs/quantization.md`.
- Real artifacts: `reports/quantization/{comparison.csv, findings.md,
  comparison_latency_p95.png, comparison_throughput_p50.png,
  comparison_peak_process_rss.png, comparison_peak_gpu_memory.png}` and
  `results/quantization/{llama_cpp_q4_k_m,llama_cpp_q8_0}/` (full baseline
  artifacts per experiment).

**Design decisions:**
- The quantization runner is a thin orchestration layer over the unmodified
  Day 6 `run_baseline()` — no duplicated backend-start/warmup/repeat logic.
  An unavailable backend (vLLM on this machine) is caught by
  `run_baseline()`'s existing exception handling and surfaces as
  `status="unavailable"` with the real exception text; never fabricated.
- `format_family` ("gguf" vs. "vllm_native") is tracked on every experiment
  spec and comparison row specifically so the framework can never flatten
  "Q4_K_M" and "INT4" into "both 4-bit" — see docs/quantization.md's
  "Why formats aren't interchangeable" section.
- `confounded_by_backend` is computed once, over the set of *completed*
  results only (skipped/unavailable experiments don't count toward it), and
  is set on every comparison row plus the report as a whole, per the
  brief's explicit confounding requirement.
- Comparison metrics are the mean of each repeat's p50/p95 across all
  repeats in a run (not just the last repeat), matching
  `report/variability.py`'s repeat-averaging convention from Day 7.

**Real run on this machine:** `llama_cpp_q4_k_m` and `llama_cpp_q8_0` both
completed (6 sampled prompts x 3 repeats, 2 warmup). Q4_K_M: peak process RSS
122.37 MB, TTFT p50 616.0ms, TPOT p50 31.8ms/token, latency p95 6311.5ms,
throughput p50 17.6 tok/s. Q8_0: peak process RSS 187.72 MB, TTFT p50
676.8ms, TPOT p50 33.6ms/token, latency p95 8094.0ms, throughput p50
15.0 tok/s — Q8_0 is measurably slower and heavier on this CPU, a real,
not-confounded-by-backend finding (both ran on llama-cpp). GPU memory was
identical (364.92 MB) across both, reconfirming the Day 8
device-wide-not-process-attributed caveat. All three `vllm_*` experiments
came back `unavailable` with the same real `UnsupportedHardwareError`
message this project has seen since Day 3 (Windows, no confirmed Linux+CUDA
host) — recorded in `unsupported_notes`, not silently dropped.

**Test/CLI results (measured, this session):**
- New tests: `test_quantization_config.py` (4), `test_quantization_runner.py`
  (4, fake backends — mixed completed/unavailable, same-backend
  non-confound, cross-backend confound, startup crash recorded not raised),
  `test_quantization_findings.py` (3), `test_quantization_plots.py` (2).
  13/13 new tests passed.
- `pytest` (full suite): 173 passed, 1 skipped, same 3 pre-existing
  `test_hardware_detector.py` failures as every prior day (unrelated,
  untouched).
- `ruff check src tests`: all checks passed.
- `mypy src`: no issues found (68 source files).
- Real CLI run (`quantization-benchmark`): completed exactly as designed —
  2 completed experiments, 3 correctly-explained unavailable experiments,
  comparison CSV/plots/findings all written with real measured numbers.

**Unresolved / deferred:**
- Only one quantization format pair (Q4_K_M vs. Q8_0) actually ran on this
  machine; no FP16/INT8/INT4 numbers exist here because vLLM cannot start
  (same hardware limitation as every prior day).
- `VLLMModelSource.quantization` is not wired into `vllm_backend.py`'s
  launch command (no `--quantization` flag) — moot while vLLM can't start
  here, but real Week 2+ vLLM INT8/INT4 runs would need that wiring plus a
  verified AWQ/GPTQ/bitsandbytes checkpoint.
- Same Day 8 profiler limitation applies to every quantization experiment's
  process metrics (orchestrator process, not the llama_cpp.server
  subprocess).

## Day 10 — Concurrent load-testing engine

**Built:** `src/inference_optimizer/loadtest/` (`models.py`, `config.py`,
`hardware_limits.py`, `request.py`, `closed_loop.py`, `open_loop.py`,
`comparison.py`, `plots.py`, `findings.py`, `persistence.py`), a
`load-test` CLI command, `configs/load_test.yaml`, and
`docs/load_testing.md`. Closed-loop concurrency sweeps (fixed client count,
`asyncio.Barrier`-synchronized start) and open-loop arrival-rate sweeps
(Poisson-process scheduling) against the real Day 4 API over `httpx`, with
warmup/steady/cooldown phases, hardware-aware concurrency clamping, no
retries, and a throughput-vs-p95-latency saturation finding.

**Design decisions:**
- `loadtest/request.py::issue_request` reuses `benchmark/client.py`'s
  `_consume_sse_stream` SSE-parsing core — same three-clock-sample TTFT/
  latency measurement as Day 4, not duplicated.
- `hardware_limits.py` clamps configured concurrency levels to
  `2x logical_cores` (computed from a fresh `detect_hardware()` call, never
  cached) — anything skipped is recorded with its real reason, never
  silently dropped.
- `detect_saturation()` states its exact methodology (p95 latency growth
  >= 1.5x with throughput gain < 10%) rather than eyeballing a level, and
  reports "not observed" when the data doesn't show it.
- Tests use the real `api/app.py` FastAPI app over `httpx.ASGITransport`
  with a controllable fake `InferenceBackend` — the brief's "fake HTTP
  server" requirement, satisfied with the real app/router/concurrency-
  limiter stack rather than a bespoke mock.

**Real run on this machine (critical finding):** Against the live
llama.cpp-backed API (`max_tokens=16`, 2s/6s/1s warmup/steady/cooldown),
closed-loop concurrency 1/2/4 showed **0/26, 13/99, and 175/175 "successful"
requests with zero generated tokens respectively.** Confirmed by direct
reproduction outside the engine (`asyncio.gather` of 4 real concurrent
requests): one HTTP 500, three hung past timeout. **This is a backend
concurrency-safety bug, not a performance effect** — the single
`llama_cpp.server` instance is not safe under genuine parallel requests.
`empty_output_responses` was added to `RunSummary` (derived from the
existing `output_tokens_per_second == 0.0` field, no new raw data invented)
specifically to make this visible; without it, `achieved_throughput_
requests_per_second` (4.33 → 16.50 → 29.17 req/s) would read as a real 6.7x
scaling finding instead of mostly-empty responses. The saturation detector
correctly found "not observed" by its stated methodology, but that
conclusion is itself undermined by the bug — see docs/load_testing.md.
Open-loop runs (1.0, 2.0 req/s) showed 0 empty outputs, consistent with the
bug being about true parallelism, not raw rate.

**Test results (measured, this session):** 19/19 new
`test_loadtest_*.py` tests passed (hardware-limit clamping, closed/open-loop
against the real FastAPI app via ASGITransport + a fake backend, saturation
detection, findings rendering, config loading). Full suite: 189 passed, same
3 pre-existing unrelated `test_hardware_detector.py` failures. `ruff check`:
all checks passed. `mypy src`: no issues found (80 source files).

**Unresolved / deferred:**
- The llama.cpp backend concurrency-safety bug found above is not fixed —
  Day 10 is measurement/diagnosis only.
- `configs/load_test.yaml` uses a reduced concurrency matrix ([1,2,4], not
  the full [1,2,4,8,16,32]) for real-run feasibility; the engine itself
  supports the full range (exercised via fakes in tests).
- No vLLM comparison data — same Windows/no-CUDA-host gap as every prior
  day.
- A stale `llama_cpp.server` subprocess from this session's first real run
  was left bound to port 8731 (its parent `uvicorn` process was stopped,
  but the child survived) and could not be cleaned up because this
  session's permission mode denied killing it; the user may need to end
  that process manually before starting another real `serve` run on this
  machine.
- No optimizations attempted or implemented this day, per the brief.

## Day 10 follow-up — fixed all four unresolved items above

**1. Backend concurrency-safety bug — fixed.** `LlamaCppBackend.generate_stream`
(`backends/llama_cpp_backend.py`) now wraps its request in a per-instance
`asyncio.Lock` (`self._generation_lock`), serializing every call into the
single `llama_cpp.server` instance instead of letting them race. Not a fix
to llama.cpp itself (pinned third-party dep, 0.3.2) — trades real
backend-level parallelism for correctness, which is the right trade for a
single-instance CPU backend. Verified by a new unit test
(`test_concurrent_requests_are_serialized_not_raced` in
`tests/unit/test_llama_cpp_backend.py`) asserting max 1 in-flight request
against a mocked transport under 5-way concurrency, and by the real re-run
below.

**2. Full concurrency matrix — run for real.** `configs/load_test.yaml`
now uses `[1, 2, 4, 8, 16, 32]` (was `[1, 2, 4]`). Real re-run against the
fixed backend (server `concurrency_limit` raised to 40 via
`INFERENCE_OPTIMIZER_API_CONCURRENCY_LIMIT=40` so every level could reach
it): **zero empty-output responses at every level** (0/18, 0/18, 0/21,
0/24, 0/20, 0/22). Throughput flat (~4.5-6 req/s, serialized backend),
p95 latency grows roughly linearly with concurrency (FIFO queueing behind
the lock). `detect_saturation()` now reports a trustworthy verdict:
**saturation observed at concurrency 2** (p95 195.2ms -> 666.2ms, 3.41x,
while throughput held flat) — see docs/load_testing.md.

**3. vLLM comparison data — still blocked, confirmed again.** Same
Windows/no-confirmed-CUDA-host gap as every prior day; nothing changed
this session that could resolve it (would need a Linux+CUDA host). No new
attempt was made to install/run it, per CLAUDE.md's rule against installing
the `gpu` extra without confirmed CUDA.

**4. Stale port-8731 subprocess — already gone.** Checked at the start of
this follow-up (`Get-NetTCPConnection -LocalPort 8731`): nothing was
listening, so the subprocess from the prior session had already exited on
its own; no action was needed. The real re-run in item 2 started its own
fresh server on port 8750 and both the `uvicorn` parent and its
`llama_cpp.server` child were cleanly stopped afterward (two PIDs, both
confirmed via `Get-NetTCPConnection` to no longer be listening).

**Test results (measured, this session):** full suite 190 passed (189 +
1 new serialization test), same 3 pre-existing unrelated
`test_hardware_detector.py` failures. `ruff check`: all checks passed.
`mypy src`: no issues found (80 source files).

## Day 11 — inference batching investigation and framework

Added `batching/` (`config.py`, `models.py`, `validation.py`, `runner.py`,
`comparison.py`, `findings.py`, `plots.py`, `persistence.py`) and
`LlamaCppBatchingConfig`/`VLLMBatchingConfig` on `BackendConfig`
(`backends/models.py`), wired into each backend's launch command. New CLI
command `batching-benchmark`. See docs/batching.md for the full writeup;
summary of what was actually investigated/built, per the brief's 8
requirements:

1. **Backend-specific batching config interface** — done
   (`LlamaCppBatchingConfig`/`VLLMBatchingConfig`).
2. **vLLM scheduling experiments where available** — `max_num_seqs`/
   `max_num_batched_tokens`/`enable_chunked_prefill` wired into
   `vllm_backend.py`'s launch command; one matrix entry configured.
   Reports `unavailable` on this Windows/no-CUDA-host machine, same gate
   as every prior day — never fabricated.
3. **llama.cpp batch/parallel-slot settings** — `n_batch`/`n_ubatch`/
   `n_threads_batch` wired. **Found this session, by inspecting
   `llama_cpp.server.settings.ModelSettings`'s actual field signature
   (pinned 0.3.2):** this server build has no `n_parallel`/slots setting
   and no continuous-batching toggle at all. Not assumed/faked — the
   config interface simply doesn't expose a field for it, and
   docs/batching.md explains why (also moot: `LlamaCppBackend` already
   serializes every request via the Day 10 lock).
4. **Separate low-concurrency/saturated measurement** — done: phase 1
   drives `backend.generate_stream()` directly (no HTTP); phase 2 runs a
   real closed-loop concurrency sweep against the actual Day 4 API
   in-process over `httpx.ASGITransport` (reusing Day 10's
   `run_closed_loop` unmodified).
5. **Validation configs reach the server** — `batching/validation.py`
   greps the real `llama_cpp.server` startup log for `n_batch`/`n_ubatch`
   confirmation lines (verified by hand this session: this server version
   DOES log `n_batch`/`n_ubatch` at startup but does NOT log
   `n_threads_batch` at all) and reports per-field matched/not-matched/
   not-checkable, never assuming success. A real run confirmed all three
   llama.cpp experiments' `n_batch`/`n_ubatch` actually reached the
   server.
6. **Experiment summaries with throughput/p95/TTFT/peak memory** — done:
   `comparison.csv` (saturation phase, one row per concurrency level) +
   a separate low-concurrency table in `findings.md`, both backed by a
   full raw `results/batching/batching_matrix_report.json`.
7. **OOM/unsupported failure handling** — a backend that fails to start
   is recorded `"unavailable"` with the real exception message before
   either measurement phase runs (exercised for real by the vLLM entry);
   a backend that completes phase 1 but fails phase 2 keeps the
   low-concurrency result and records `saturation_unavailable_reason`
   separately rather than discarding it. No real OOM was triggered on
   this machine's 3-config CPU matrix to exercise that second path for
   real.
8. **Tradeoff visualization** — `throughput_vs_latency_by_config.png`
   (one line per config across its concurrency sweep).

**Real run on this machine** (`configs/batching_matrix.yaml`: llama.cpp
n_batch/n_ubatch at 128/64, 512/512 default, 1024/1024, plus one vLLM
entry): all three llama.cpp experiments completed both phases; vLLM
reported unavailable as expected. Low-concurrency TTFT p50 ranged
~910-1110ms across the three configs (no clear monotonic trend at this
sample size — 4 prompts x 2 repeats per config, CPU-only, 0.5B Q4_K_M
model).

**Significant finding, discovered while building this (not fabricated,
not assumed): the saturation phase's `ttft_ms`/`latency_ms` numbers are
systematically wrong — too small by roughly the full generation time.**
Traced by hand: `/generate/stream` is a Starlette `StreamingResponse`,
which withholds HTTP headers until its body generator's first chunk is
ready, so `httpx`'s `client.stream(...)` context-manager entry blocks for
the *entire* real TTFT -- but `_consume_sse_stream` (`benchmark/client.py`,
reused by `loadtest/request.py` for every saturation request, originally
written for Day 4/10) starts its own `start_perf` clock sample only
*after* that point, so the dominant real cost happens entirely before
either internal clock starts ticking. This is a **pre-existing gap in
Day 4/10's code**, not introduced by this day's work, and is out of this
day's scope to fix — documented prominently in every generated findings
document and in docs/batching.md rather than silently presented as
accurate. `achieved_throughput_requests_per_second` is unaffected (a
request count over wall-clock time, not these clock samples); the
low-concurrency phase's TTFT/latency are also unaffected (no HTTP/SSE
layer at all).

Added `tests/unit/test_batching_validation.py` and
`test_batching_findings.py` (pure-logic, no subprocess).

**Test results (measured, this session):** full suite 202 passed (193 +
9 new), same 3 pre-existing unrelated `test_hardware_detector.py`
failures (this machine has a real GPU; those tests assume none).
`ruff check src tests`: all checks passed. `mypy src`: no issues found
(89 source files).

**Unresolved / deferred:**
- The saturation-phase TTFT/latency measurement gap above is diagnosed,
  not fixed — fixing `_consume_sse_stream`/`loadtest/request.py` to
  measure from `issued_at_perf` (captured before `client.stream()` is
  entered) instead of its own internal clock would also change Day 10's
  historical numbers and is a cross-cutting change outside this day's
  scope.
- No real OOM/unsupported-after-startup case to exercise
  `saturation_unavailable_reason` for real on this machine.
- No vLLM comparison data — same Windows/no-CUDA-host gap as every prior
  day.
- `n_threads_batch`'s effect could not be validated against server
  output at all (this llama_cpp.server build never logs it), only that
  the flag was passed on the command line.

## Day 12 — context length and KV-cache benchmarking framework

Built `src/inference_optimizer/context_length/` (`config.py`, `models.py`,
`prompts.py`, `runner.py`, `comparison.py`, `findings.py`, `persistence.py`,
`plots.py`) and wired `python -m inference_optimizer context-benchmark
--config configs/context_length_matrix.yaml`. For each configured
input-length target (~128/512/1024/2048/4096 tokens) it measures sequential
(concurrency=1) TTFT/TPOT/latency/failure-rate directly against the backend
(reusing `baseline.runner.run_one_against_backend`), peak process RSS and
device-wide GPU memory (Day 8's `BackgroundProfiler` plus before/after
snapshots), and throughput/failure-rate at one fixed concurrency level via a
real HTTP sweep (Day 10's `run_closed_loop`, same ASGI-in-process pattern as
Day 11's batching module). A target that doesn't fit the model's
`context_limit` + output budget + safety margin is recorded `unavailable`
with the real reason, never silently clamped.

4096 input tokens needed a second model config
(`configs/models/qwen2.5-0.5b-instruct-ctx4096.yaml`, `context_limit: 4608`,
same GGUF file) since the default config's `context_limit` is 2048 —
documented as raising `--n_ctx` within Qwen2.5-0.5B-Instruct's published
32768-token native window, not a context-extension trick.

Added optional llama.cpp-only KV-cache experiments
(`backends/models.py`'s new `LlamaCppCacheConfig`: `enabled`/`cache_type`/
`cache_size_bytes`, wired into `LlamaCppBackend.start()`'s launch command as
`--cache`/`--cache_type`/`--cache_size`; verified this session against
`llama_cpp.server.settings.ModelSettings`'s real field signature, pinned
0.3.2). Confirmed via `llama_cpp/llama.py` that this cache
(`LlamaRAMCache`/`LlamaDiskCache`) does genuine longest-token-KV-prefix
reuse via `save_state`/`load_state`, not literal string matching — but is a
whole-backend launch setting here, since this server's
`/v1/chat/completions` has no per-request `cache_prompt` field.

**Distinguishing true KV-cache reuse from merely resending identical
text** was built mechanically, not just asserted in prose: three
`prompt_mode`s (`unique_per_request`, `repeated_identical`,
`shared_prefix_unique_suffix` — the last never sends byte-identical
prompts, only a shared long prefix with distinct suffixes) let the matrix
pair a cache-on experiment against a same-input-length cache-off/no-shared-
prefix baseline via `compare_against`, with per-request TTFT kept
(`SequentialRequestRecord`, not just aggregated) so a cache's first-hit vs.
later-hit pattern is directly visible.

**Ran the real 10-experiment matrix on this machine (not estimated)** —
all completed, zero failures in either phase. Key measured findings (see
`docs/context_length.md` for full interpretation,
`reports/context_length/{comparison.csv,findings.md,*.png}` and
`results/context_length/context_length_report.json` for raw data):
- **Decode dominated at every tested input length (91-94% of estimated
  sequential latency), including at 4096 input tokens** — TTFT grew from
  129 ms (128 tokens) to 282 ms (4096 tokens), a real ~2.2x increase, but
  stayed far below decode's ~1500-3000 ms (48 fixed output tokens), so
  decode's *share* of latency actually fell slightly as input length grew.
  Extrapolating this run's own TTFT-vs-length slope against its measured
  TPOT, prefill would need roughly 1300+ input tokens per output token to
  add as much time as one more output token on this CPU-only 0.5B-model
  setup — an extrapolation from this run, not independently verified at
  larger scales.
- Peak process RSS rose monotonically with input length (129 MB → 202 MB).
- KV-cache effect was genuinely measured, not uniform: cache-on gave a real
  1.21x TTFT speedup for identical repeated prompts, but was *slower* than
  no caching at all for the shared-prefix/distinct-suffix case (209.5 ms
  vs. 140.0 ms mean TTFT) — traced to this server's cache saving the
  *entire* post-generation KV state on every request, not just the shared
  prefix, so save overhead outweighed partial-prefix-reuse benefit at this
  model/output size. A too-small `cache_size_bytes` (1 MiB vs. 2 GiB
  default) made the shared-prefix case slower still. Reported as measured
  — not smoothed into a generic "caching helps" claim, and not generalized
  beyond this exact backend/model/scale.

**Test results (measured, this session):** added
`tests/unit/test_context_length_prompts.py`,
`test_context_length_comparison.py`, `test_context_length_findings.py`
(12 new pure-logic tests, no subprocess/network — offline
`WhitespaceApproxCounter` for prompt-padding tests, fixture
`ContextLengthExperimentResult`/`BenchmarkSummary` data for the
comparison/findings tests, same convention as
`test_batching_findings.py`). Full suite: 211 passed (199 + 12 new), same
3 pre-existing unrelated `test_hardware_detector.py` failures as every
prior day (this machine has a real GPU; those tests assume none).
`ruff check src tests`: all checks passed. `mypy src`: no issues found
(98 source files). The real end-to-end 10-experiment matrix run above is
itself the strongest verification of the module's behavior (real backend
starts, real generations, real HTTP sweeps, zero failures).

**Unresolved / deferred:**
- The prefill-dominates-at-~1300-input-tokens-per-output-token figure is
  extrapolated from two measured points, not confirmed with a real run at
  e.g. 16k+ input tokens (within this model's native 32768-token window,
  but out of this day's ~4096 scope).
- No vLLM KV-cache/context-length comparison data — same Windows/no-CUDA-
  host gap as every prior day.
- Only one cache-capacity value (1 MiB) was tested against the default (2
  GiB) — no sweep across capacity values to find where the effect
  reverses, if it does on this backend.
- Same pre-existing Day 4/10/11 saturation-phase SSE-timing underestimate
  applies to this day's throughput-phase TTFT/latency (documented, not
  re-fixed — see docs/batching.md/docs/context_length.md).

## Day 13 — automated bottleneck diagnostic engine

**Built:** `src/inference_optimizer/diagnostics/` — `models.py`
(`RunEvidence`/`ResourceStats`/`EvidenceRef`/`Diagnosis`/`DiagnosticReport`),
`evidence.py` (`discover_evidence`: reads real Day 6/9/10/11/12 report JSONs
under `results/` and flattens each into `RunEvidence`, aggregating
CPU/GPU usage directly from a run's Day 8 `*_resource_samples.csv` when one
exists — the report JSON itself only stores profiler sampling overhead, not
usage aggregates), `rules.py` (nine deterministic rule functions, one per
category, each threshold a named/commented constant), `engine.py`
(`run_diagnostics`: sequences the rules, no diagnostic logic of its own),
`persistence.py` (`write_report_json`). Wired a `diagnose` CLI command into
`cli/main.py`. Added `docs/diagnostics.md`.

**Design decisions:**
- Every diagnosis has a `status` of `detected`/`not_detected`/`inconclusive`
  — `not_detected` is a real conclusion (looked for, absent), `inconclusive`
  is reserved for missing evidence or an unmeasurable split, never used
  interchangeably.
- `confidence` is only set when `status == "detected"` and always requires
  at least a second corroborating signal to reach `moderate`/`strong` — a
  single utilization/magnitude number alone caps out at `weak`, per the
  task's explicit anti-fabrication requirement.
- `network_client_overhead` always reports `inconclusive` by design: this
  project's load tests run the client over an in-process ASGI transport
  (no real network hop), and Day 11's StreamingResponse header-withholding
  finding further muddies even that in-process signal — there genuinely is
  no evidence here that isolates network/client overhead, so the rule says
  so instead of inventing a split.
- Diagnosis is kept separate from configuration optimization: every rule's
  `recommended_experiments` names a follow-up *measurement* (which CLI
  command, what to vary), never a configuration change to apply.
- `evidence.py`'s CSV-based resource aggregation is the only new
  computation in this module; everything else reuses fields the prior
  days' own report schemas already define.

**Real analysis of runs collected so far:** ran `diagnose` against this
project's actual committed `results/` directory (35 evidence rows across
all five sources: baseline, load_test, batching, context_length,
quantization). It independently re-derived, from the raw artifacts alone,
findings this project had already written up in prose: `decode_heavy_workload`
detected/strong (all 10 context-length runs, matching Day 12's "decode
dominates 91-94% of latency" finding), `cpu_bound_processing`
detected/moderate (23 runs combine system CPU >= 60% with GPU utilization
< 40%, consistent with this CPU-only llama.cpp deployment), `excessive_queueing`
and `low_batching_efficiency` and `throughput_saturation` all
detected/strong (from the Day 10/11 concurrency sweeps — p95 latency grew
~30x from concurrency 1 to 32 while throughput grew only ~1.2x),
`memory_capacity_pressure` and `gpu_compute_saturation` both not_detected
(peak VRAM usage never exceeded ~18% of the 4096 MiB GPU; highest mean GPU
utilization observed was ~36.5%), `prefill_heavy_workload` not_detected
(lowest decode_fraction observed was 0.91), and `network_client_overhead`
inconclusive as designed. Full table in docs/diagnostics.md.

**Test results (measured, this session):** added
`tests/unit/test_diagnostics_rules.py` (26 deterministic tests against
fixture-labeled synthetic `RunEvidence`, covering a detected/not_detected/
inconclusive case for every rule) and
`tests/integration/test_diagnostics_real_runs.py` (9 tests against the real
committed `results/` directory, pinning the table above). Full suite:
249 passed, same 3 pre-existing unrelated `test_hardware_detector.py`
failures as every prior day (this machine has a real GPU; those tests
assume none — confirmed via `git log` that this test file is unmodified).
`ruff check` on all touched files: all checks passed. `mypy
src/inference_optimizer/diagnostics`: no issues found.

**Unresolved / deferred:**
- `network_client_overhead` cannot move past `inconclusive` without a real
  out-of-process network hop measurement (one of the rule's own recommended
  follow-up experiments) — out of this day's scope.
- `cpu_bound_processing`/`gpu_compute_saturation` only see resource-usage
  evidence from sources that had the Day 8 profiler wired in (baseline,
  batching, context-length); Day 10's load-test engine has none, so it
  contributes no CPU/GPU candidates — not a bug, just a real gap in what
  Day 10 measures.
- No evaluation-harness/dashboard wiring of the diagnostic report yet
  (e.g. surfacing it in the Day 7 report pipeline) — scoped to a later day
  per the 28-day plan.

## Day 14 — automated inference configuration optimizer

**Built:** `src/inference_optimizer/optimizer/` package
(`{models,config,compatibility,search_space,objective,runner,analysis,
engine,persistence,dry_run,__init__}.py`), the `optimize` CLI command
(with `--dry-run`), `configs/optimizer_search.yaml`, `docs/optimizer.md`,
`reports/week2/report.md`, two new test files (`tests/unit/
test_optimizer_{compatibility,search_space,objective,analysis}.py` — 21
tests total, `tests/integration/test_optimizer_engine.py` — 3 tests), and
this update plus matching updates to CLAUDE.md/ARCHITECTURE.md.

**Design decisions:**
- Search space: four independent choice dimensions (quantization/backend,
  batching, llama.cpp cache, workload context length) crossed with a list
  of concurrency levels. `search_space.py` builds the cartesian product,
  rejects structurally incompatible combinations (e.g. `llama_cpp_batching`
  paired with `backend_type=vllm`) before counting candidates, and raises
  `ConfigurationError` — never silently truncates — if the surviving count
  exceeds `max_combinations`.
- Measurement: candidates are grouped by `(quantization, batching, cache)`
  — the three dimensions that need a backend restart — so each distinct
  backend configuration starts exactly once and is reused across every
  `(context, concurrency)` candidate sharing it. Each candidate runs
  `config.repeats` independent Day 10 closed-loop measurements against the
  real Day 4 API (ASGI in-process), each wrapped in a fresh Day 8
  `BackgroundProfiler`.
- Primary objective: "successful output tokens/sec" is *derived*, not
  estimated — each successful `RequestOutcome` already carries
  `output_tokens_per_second = token_count / (latency_ms/1000)` (see
  `loadtest/request.py`), so `token_count` is recovered exactly, summed
  over the steady phase, and divided by `steady_seconds`.
- Constraints (`max_p95_latency_ms`/`max_peak_process_rss_mb`/
  `max_peak_gpu_memory_mb`/`max_failure_rate`) are evaluated per-candidate
  against the repeat-aggregated metrics; a candidate with zero satisfied
  constraints never ranks, and `evaluate_constraints` never treats
  utilization alone as a violation signal — only the configured limits.
- Ranking sorts feasible (constraint-satisfying) candidates by the
  objective; the Pareto frontier is computed over *every* completed
  candidate (feasible or not), so it shows real tradeoffs in the tested
  space; the recommendation always states "best observed ... within this
  tested search space only", never "optimal" in any absolute sense, per
  the Day 14 brief's explicit rule. When nothing is feasible, every
  violated constraint and its margin is named per candidate — never left
  blank.
- Dry-run mode builds the full grid (including rejections and the
  `max_combinations` check) and prints an estimated measured-time workload
  (`repeats * (warmup+steady+cooldown)` per candidate) without starting any
  backend.

**Real run against this machine (measured, this session):**
`python -m inference_optimizer optimize` against
`configs/optimizer_search.yaml` (2 quantization x 2 batching x 1 cache x 1
context x 2 concurrency = 8 candidates, 4 backend starts, `repeats=2`): all
8 candidates completed, all 8 satisfied the configured constraints, and the
optimizer recommended `q4_k_m__batch_default__cache_off__ctx_128__c2` at
32.0 successful output tokens/sec — the highest of the 8 measured. Pareto
frontier: 3 of the 8 candidates. Full report: `reports/optimizer/
optimizer_report.json`; narrative + the measured comparison table across
Days 8-14: `docs/optimizer.md` and `reports/week2/report.md`.

**Test results (measured, this session):** 24 new optimizer tests (21
unit — compatibility/search-space/objective/ranking-Pareto-recommendation
— + 3 integration against a fake backend, mirroring
`test_quantization_runner.py`'s convention) all passed. Full suite: 273
passed, same 3 pre-existing unrelated `test_hardware_detector.py` failures
as every prior day (this machine has a real GPU; those tests assume none),
1 skipped. `ruff check src tests`: all checks passed. `mypy src`: no
issues found.

**Unresolved / deferred:**
- `latency_ms`/`ttft_ms` under the optimizer's closed-loop measurement
  inherit the same Day 11 `StreamingResponse` header-withholding
  measurement gap as every prior day's load-testing/batching/
  context-length numbers — not a new bug, not fixed here.
- The optimizer's search space does not currently vary vLLM's own knobs in
  a way that can complete on this machine (vLLM stays hardware-gated); a
  Linux+CUDA host would let `quantization_choices`/`batching_choices`
  exercise the `vllm` branches for real.
- No dashboard/CI wiring of the optimizer report yet — scoped to a later
  day per the 28-day plan.

## Day 15 — realistic LLM serving workload simulator

**Task (verbatim):** "Create a realistic LLM serving workload simulator.
Implement: different request categories (short chat, summarization,
coding, long-context analysis); configurable mixtures of request
categories; Poisson-distributed request arrivals for open-loop testing;
bursty traffic patterns; short-duration and long-duration workload modes;
reproducible random seeds; configurable concurrency and arrival rates;
request IDs and complete per-request metric recording; a load-generation
summary showing offered RPS versus successful RPS; workload validation
and tests. Compare selected baseline and optimized inference
configurations under identical traffic traces. Measure TTFT, p95 and p99
latency, throughput, errors, and memory consumption. Explain where
synthetic workloads differ from real production traffic. Do not label the
workload as real user traffic unless it comes from an actual authorized
production trace."

**Built:**
- `src/inference_optimizer/simulator/` — `models.py` (`BurstConfig`,
  `ScheduledRequest`, `TrafficTrace`, `SimulatorRequestOutcome`,
  `ComparisonConfigSpec`, `SimulatorRunResult`, `ComparisonRow`,
  `SimulatorComparisonReport`), `config.py` (`SimulatorConfig` + duration
  presets + YAML loader), `validation.py`, `trace_builder.py`
  (`build_trace`), `runner.py` (`replay_open_loop`/`replay_closed_loop`/
  `summarize_steady`), `engine.py` (`run_simulator`), `persistence.py`,
  `__init__.py`.
- `cli/main.py` gained a `simulate` command
  (`--config`/`--output`, no `--dry-run` — every requirement here needs
  real measurement, unlike Day 14's grid search which has a genuinely
  cheap dry-run path).
- `configs/simulator.yaml` — real small comparison: `baseline` (plain
  Q4_K_M) vs. `optimized` (Q4_K_M + Day 14's recommended
  `n_batch=512,n_ubatch=512`), open-loop, short duration mode, 2.0 req/s
  base rate with a 4x burst every 8s for 2s, mixed category workload.
- `docs/simulator.md` — full writeup including the real run's root-cause
  investigation (see below).

**Design decisions:**
- Reused Day 5's existing `workload.Category` literal rather than
  inventing a parallel category enum (`short_qa`/`summarization`/
  `code_generation`/`long_context_qa` map 1:1 onto the brief's four named
  categories).
- Reused Day 10's exponential-inter-arrival technique
  (`rng.expovariate(rate)`) for Poisson arrivals, but built a new
  lower-level trace-then-replay design (`TrafficTrace` of precomputed
  `ScheduledRequest`s, replayed via `loadtest.request.issue_request`
  directly) instead of calling Day 10's `run_open_loop`/`run_closed_loop`
  wrappers, because those only support one fixed repeated prompt — this
  project needs per-request category/prompt variation and, critically,
  the *same* trace replayed byte-for-byte against every compared config,
  which only a precomputed, backend-independent trace object makes
  possible.
- `offered_requests_per_second` (steady-phase requests actually measured
  / steady_seconds) is computed separately from `RunSummary`'s existing
  `achieved_throughput_requests_per_second` (successful-only), since
  `RunSummary` itself doesn't distinguish offered from successful.
- `max_inflight` (client-side semaphore) carried over from Day 10's
  open-loop engine as an optional safety valve, and actually wired into
  `replay_open_loop` (not left as an inert config field).

**Real run against this machine (measured, this session):**
`python -m inference_optimizer simulate` against `configs/simulator.yaml`
— both `baseline` and `optimized` completed against the real
`llama_cpp.server` backend, replaying one identical 40-request trace
(seed 0) against each:

| Config | Offered req/s | Successful req/s | TTFT p50 (ms) | Latency p95 (ms) | Latency p99 (ms) | Failure rate | Peak RSS (MB) | Peak GPU (MB) |
|---|---|---|---|---|---|---|---|---|
| baseline | 2.200 | 1.000 | 0.139 | 1.067 | 1.354 | 0.545 | 133.17 | 628.35 |
| optimized | 2.200 | 0.800 | 0.162 | 0.914 | 1.065 | 0.636 | 104.71 | 643.15 |

Both configs showed a high measured failure rate (55-64%) under the
burst. Investigated rather than just reported: `queue_wait_ms` on the
failed requests ranged up to ~150 seconds — the client-side
`max_inflight` semaphore backs up waiting behind this machine's single,
Day-10-lock-serialized backend, so late-issued requests then fail almost
instantly with a bare, message-less `asyncio.wait_for TimeoutError` while
still queued on the backend's own generation lock inside
`api/app.py`'s `/generate/stream` handler. Each such failure's recorded
`latency_ms` looks near-zero only because of the already-documented
(Day 11) `StreamingResponse` header-withholding gap. Confirmed: this is a
genuine measured capacity/queueing finding consistent with Day 10's
original concurrency-safety findings, not a new bug this day's code
introduced — the inherited empty-error-message formatting gap and this
demo trace's aggressive burst multiplier are both left unfixed,
explicitly out of this day's scope. Full per-request detail:
`reports/simulator/simulator_report.json`; full chain of reasoning:
`docs/simulator.md`.

**Test results (measured, this session):** 20 new simulator tests (9 unit
validation + 8 unit trace-builder + 3 integration against a fake backend,
same `FakeBackend`/`backend_factory`-injection convention as
`test_optimizer_engine.py`) all passed. Full suite: 293 passed, same 3
pre-existing unrelated `test_hardware_detector.py` failures as every
prior day, 1 skipped. `ruff check src tests`: all checks passed. `mypy
src`: no issues found.

**Unresolved / deferred:**
- The empty-error-message gap in `api/app.py`'s `/generate/stream`
  `TimeoutError` handling (inherited from Day 4, not introduced this
  day) — fixing it is a cross-cutting change outside Day 15's scope.
- This demo run's burst multiplier (4x) is aggressive enough to produce a
  55-64% failure rate on this single-backend machine; a gentler demo
  config would show a cleaner comparison, but the current result is
  itself a valid, fully-explained measured finding and was kept rather
  than re-tuned to look nicer.
- `closed_loop` mode's trace-sizing heuristic (`max(int(total_seconds *
  concurrency * 10), concurrency)`) is a documented arbitrary safety
  factor, not derived from any real measurement — fine for this day's
  scope since `runner.py`'s worker pool just stops pulling once
  wall-clock duration elapses regardless of how many scheduled requests
  remain unused.
- No dashboard/CI wiring of the simulator report yet — scoped to a later
  day per the 28-day plan.

## Day 16 — output-quality evaluation

**Built:** `src/inference_optimizer/evaluation/` (`models.py`, `dataset.py`,
`metrics.py`, `confidence.py`, `config.py`, `runner.py`, `comparison.py`),
`data/eval/eval_v1.jsonl` + `.manifest.json` (20 hand-written, verified
examples: 4 each of qa/structured_extraction/math_reasoning/coding/
summarization), `configs/evaluation.yaml`, CLI `evaluate` command,
`docs/evaluation.md`, `tests/unit/test_evaluation_{metrics,confidence,
dataset,runner,comparison}.py` (45 new tests). Added optional `evaluation`
extra (`rouge-score`) to `pyproject.toml`, also duplicated into `dev` so the
summarization metric test doesn't need a separate install.

**Test/lint results (measured, this session):** `pytest -q`: 338 passed, 1
skipped, 3 failed (all in `test_hardware_detector.py::TestDetectGPU` —
confirmed pre-existing via `git stash`, caused by `pynvml` now actually
detecting this machine's real GPU where the mocked test expected
unavailable; unrelated to this day's work, not touched). `ruff check src
tests`: all checks passed. `mypy src`: no issues found (131 source files).

**Real evaluation run (measured, this session):** `python -m
inference_optimizer evaluate --config configs/evaluation.yaml` completed
both configured models (`q8_0` reference, `q4_k_m` candidate — the two GGUF
quantizations already downloaded from Day 2/9) against the real
`llama_cpp.server` backend, 20 examples each, deterministic
(`temperature=0, seed=42`). Accuracy was identical on 4/5 tasks (both
precisions gave the same wrong answer to one `qa` example — a real,
reproducible model error, not measurement noise); summarization's mean
ROUGE-L F1 differed (0.406 vs 0.488) with heavily overlapping confidence
intervals. Regression comparison verdict: `inconclusive` on every task — at
n=4 examples/task, below the reliability floor, by design never reported as
"no regression" or "quality preserved". Full numbers and artifacts:
docs/evaluation.md.

**Unresolved / deferred:**
- 4 examples/task is a smoke-test sample size, not a statistically powered
  benchmark — every comparison this day produced is explicitly
  `inconclusive` rather than a confident pass/fail; a larger dataset is
  future scope.
- `coding_score()`'s subprocess sandbox (`python -I`, isolated temp dir,
  hard timeout) is adequate for this project's own small locally-run model
  evaluated offline, but is documented as not a security sandbox for
  untrusted third-party code.
- vLLM evaluation path is wired (`EvalModelSpec.backend_type`) but untested
  here, same Windows/no-confirmed-CUDA-host gate as every prior day.
- The 3 pre-existing `test_hardware_detector.py` GPU-detection failures
  (see above) are unrelated to this day's scope and were left as found.

## Day 17 — quality-aware configuration optimizer

**Built:** extended Day 14's `src/inference_optimizer/optimizer/` with an
optional quality gate reusing Day 16's evaluation pipeline unchanged:
`QualityGateConfig`/`QualityConstraintCheck`/`QualityEvaluationOutcome`/
`QualityGateReport` (`models.py`), `quality.py` (`quality_cache_key`,
`run_quality_gate`, `evaluate_quality_constraints`), `plots.py`
(`generate_quality_vs_throughput_plot`). `config.py` gained an optional
`quality: QualityGateConfig | None = None` field (backward compatible —
existing configs/tests without it are unaffected). `engine.py` runs the
quality gate once per distinct `quantization_choices` entry (never once
per candidate — quality depends only on model/backend/dataset/generation
settings, not batching/cache/context/concurrency) and merges each
candidate's quality check into its existing performance `ConstraintCheck`,
so a quality-failing quantization choice automatically excludes every
candidate built from it. `analysis.py`'s `rank_candidates` is unchanged in
spirit (throughput-only sort among feasible candidates, quality is a gate
not a second sort key — heterogeneous per-task metrics are never combined
into one score); `compute_pareto_frontier` gained a fourth
`quality_violation_count` dominance axis (a count, not a weighted score).
CLI `optimize` command now prints the quality gate's per-quantization
pass/fail and writes the comparison chart. `configs/optimizer_search.yaml`
gained a real `quality:` section. `docs/optimizer.md` and `ARCHITECTURE.md`
updated with a Day 17 section each.

**Tests (new, this session):** `tests/unit/test_optimizer_quality.py` (12
tests: cache-key determinism/sensitivity, all three violation kinds,
reference-skip, missing-reference rejection, non-combinable note always
present), `tests/integration/test_optimizer_quality_gate.py` (4 tests:
caching across calls with zero extra backend starts, unknown-reference
`ConfigurationError`, disabled-gate returns `None`, a real below-minimum
violation end to end), plus one new test appended to
`tests/integration/test_optimizer_engine.py` (full `run_optimizer` run
where the quality gate excludes the only candidate, producing
`recommendation=None` and an explanation naming the violation).

**Test/lint results (measured, this session):** `pytest -q`: 355 passed, 1
skipped, 3 failed (same 3 pre-existing, unrelated
`test_hardware_detector.py::TestDetectGPU` failures documented in Day 16 —
untouched this day). `ruff check src tests`: all checks passed. `mypy src`:
no issues found (133 source files). All 24 pre-existing Day 14 optimizer
tests still pass unchanged.

**Real run (measured, this session):** `python -m inference_optimizer
optimize --config configs/optimizer_search.yaml` with the new `quality:`
section (dataset `data/eval/eval_v1.jsonl`, reference `q8_0`,
`min_quality_score` 0.5 on qa/math_reasoning/structured_extraction/coding,
`max_quality_degradation=0.10`) ran the quality gate exactly twice (once
per quantization choice: `q4_k_m`, `q8_0`), reproducing Day 16's real
measured scores exactly under identical deterministic settings
(`qa=0.75`, `math_reasoning=coding=structured_extraction=1.0`,
summarization mean ROUGE-L F1 `q4_k_m=0.488` vs. `q8_0=0.406`). Both
quantization choices' quality gates reported `satisfied=True` (every
minimum cleared; the summarization gap did not trigger a regression
verdict). All 8 performance candidates still completed and were feasible;
recommendation unchanged from Day 14 —
`q4_k_m__batch_default__cache_off__ctx_128__c2` at 32.0 successful output
tokens/sec — now with an explicit statement that quality was checked and
passed, not merely unexamined. Pareto frontier: 5 of 8 candidates this run
(all tied at `quality_violation_count=0`, so the new axis contributed
nothing to this particular frontier). Full report:
`reports/optimizer/optimizer_report.json`; chart:
`reports/optimizer/quality_vs_throughput.png`.

**Unresolved / deferred:**
- Same small-sample caveat as Day 16: a 4-example-per-task-type dataset is
  enough to catch a gross regression, not enough to statistically confirm
  equivalence; every regression-comparison verdict this day was still
  governed by Day 16's existing reliability floor.
- The quality gate only evaluates the `quantization_choices` dimension —
  by construction, batching/cache/context/concurrency do not change model
  output on this project's backends, so they are not separately
  re-evaluated; this is a design assumption, not independently verified
  for every possible backend knob.
- The 3 pre-existing `test_hardware_detector.py` GPU-detection failures
  (see Day 16) remain unrelated to this day's scope and were left as
  found.

## Day 18: reliability and fault-injection testing

**Task:** test the inference service under failure conditions and
sustained load (backend not responding, request timeout, worker crash,
excessive concurrency, invalid input, context-limit overflow, partial
streaming, client cancellation, memory pressure/OOM, controlled restart
and recovery); add configurable admission control and bounded request
queues; capture rejection rate/error types/recovery behavior/latency
degradation; build automated mocked-backend fault-injection tests; run
safe real-world stress tests where hardware allows; document limitations.

**Files touched:**
- `src/inference_optimizer/api/concurrency.py` — `ConcurrencyLimiter`
  gained a second `admission_mode` ("queue"), bounded by `max_queue_size`/
  `max_queue_wait_seconds`, via `asyncio.Condition`.
- `src/inference_optimizer/api/config.py` — `ApiSettings` gained
  `admission_mode`, `max_queue_size`, `max_queue_wait_seconds`,
  `min_available_memory_mb` (all backward-compatible defaults).
- `src/inference_optimizer/api/memory_guard.py` (new) — `MemoryGuard`,
  opt-in pre-admission memory-pressure check, injectable reading function.
- `src/inference_optimizer/api/app.py` — wired the memory guard and a new
  `_context_limit_violation` pre-admission check into both `/generate` and
  `/generate/stream`; added a `MemoryPressureRejected` exception handler
  (503); `create_app()` gained an optional `memory_guard` parameter.
- `src/inference_optimizer/exceptions.py` — new `ResourceExhaustedError`,
  added to `api/app.py`'s `_SERVICE_UNAVAILABLE_ERRORS` (503).
- `src/inference_optimizer/reliability/{__init__,config,fault_backend,
  models,runner,persistence,findings}.py` (new package).
- `src/inference_optimizer/cli/main.py` — new `reliability-test` command.
- `configs/reliability.yaml` (new).
- `tests/unit/test_concurrency_queue.py` (7 tests, new),
  `tests/unit/test_reliability_fault_backend.py` (9, new),
  `tests/unit/test_api_reliability.py` (19, new),
  `tests/unit/test_reliability_runner.py` (5, new).
- `tests/integration/test_reliability_real.py` (new, opt-in real-backend
  check, same `RUN_REAL_BACKEND_TESTS=1` convention as
  `test_llama_cpp_smoke.py`).
- `docs/reliability.md` (new), `ARCHITECTURE.md`, `CLAUDE.md` — Day 18
  sections added.

**Design decisions:**
- Bounded queueing was added as a genuinely new admission mode, not a
  replacement for Day 10's reject-immediately default — both are opt-in
  via `ApiSettings.admission_mode`, defaulting to "reject" so no existing
  behavior/test changes without an explicit config change.
- The context-limit guard uses an explicitly-labeled chars-per-token
  *estimate* (never claims an exact tokenizer count), consistent with the
  project's measured-vs-estimated-vs-unavailable rule — it is a cheap
  pre-admission guard, not a replacement for the backend's own accounting.
- The memory-pressure guard checks real `psutil` system memory but is
  disabled by default (`min_available_memory_mb=0`) and, in every test,
  is driven by an **injected fake reading** — never by actually degrading
  this host's real available memory, per the project's hard rule against
  intentionally exhausting the host machine.
- `FaultInjectingBackend` (mocked backend) is a new, more general double
  than Day 4's existing `FakeBackend` in `tests/unit/test_api.py` — kept
  separate rather than merged, since `FakeBackend` is already in active
  use by Day 4's own test suite and this day's scenarios needed
  `start()`/`stop()` lifecycle semantics `FakeBackend` has no reason to
  have.
- Every Day 18 scenario runs in-process over `httpx.ASGITransport`
  against the real `create_app()` — no new server, no new subprocess for
  the automated suite; only the opt-in real-backend integration test
  spawns a real `llama_cpp.server`.

**Test outcomes (measured, this session):** `pytest tests/unit -q`: 372
passed, 3 failed (same pre-existing, unrelated
`test_hardware_detector.py::TestDetectGPU` failures documented since
Day 16 — untouched this day), including all 40 new Day 18 tests across
the four new/changed unit test files. `ruff check src/inference_optimizer/
reliability src/inference_optimizer/api`: all checks passed (one line
length violation found and fixed in `findings.py` during this session).
The new `tests/integration/test_reliability_real.py` is skip-by-default
(`RUN_REAL_BACKEND_TESTS` unset in this session) — not executed against
the real backend this run; its logic was validated indirectly via the
in-process suite's own `backend_restart_recovery` scenario and via
`test_api_reliability.py::TestRestartRecovery`, both of which exercise
the identical `stop()`/during-fault/`start()`/recovery sequence against
`FaultInjectingBackend` instead of the real llama.cpp backend.

**Real run (measured, this session):** `python -m inference_optimizer
reliability-test` against `configs/reliability.yaml` ran all ten fault
scenarios plus a healthy baseline in-process. Every pure-fault scenario
failed exactly as designed with zero hangs and zero unexpected error
types (`backend_not_responding`/`request_timeout`/`partial_streaming`/
`memory_pressure` each 100% failure rate, matching their single expected
error type). `excessive_concurrency_queue` succeeded on 4/10 requests vs.
`excessive_concurrency_reject`'s 2/10 under an identical burst (2
admitted immediately, 2 more admitted after queueing, 6 rejected because
the bounded queue itself was already full) — found only after retuning
`queue_max_wait_seconds` from 0.3s to 0.5s in `configs/reliability.yaml`
during this session, since the original value was shorter than the
fixture's own service time and degenerated to reject-mode behavior (a
real, measured tuning dependency, documented in docs/reliability.md).
`backend_restart_recovery` saw 100% failure during the simulated fault
window and 100% success on every post-recovery request, with a measured
(not estimated) time-to-first-success-after-restart. Overall rejection
rate across all twelve scenarios: 23.8%. Full report:
`results/reliability/reliability_report.json`; findings doc:
`reports/reliability/findings.md`.

**Unresolved / deferred:**
- The automated suite validates the API layer's fault handling against a
  mocked backend, not a real backend's actual low-level failure behavior
  under the same fault conditions — the real-backend integration test is
  a small, intentionally bounded bridge, not a full real-backend
  fault-injection matrix (there is no mechanism here to actually
  SIGKILL/freeze a real `llama_cpp.server` subprocess on demand; `stop()`/
  `start()` are a controlled shutdown, not a crash).
- The context-limit guard's heuristic is approximate by construction and
  was not replaced with the project's existing optional real-tokenizer
  path (`benchmark/token_counter.py`'s `HFTokenizerCounter`) this day, to
  keep the hot-path guard dependency-free; wiring it in is listed as a
  possible improvement in docs/reliability.md.
- The memory-pressure guard is system-wide, not per-request — it reduces
  OOM exposure but cannot guarantee any specific request would or would
  not have exhausted memory.
- The 3 pre-existing `test_hardware_detector.py` GPU-detection failures
  remain unrelated to this day's scope and were left as found.

**Post-session security fix:** an automated review flagged
`docker-compose.yml:30` hardcoding `GF_SECURITY_ADMIN_PASSWORD=admin` and
publishing Prometheus/Grafana on `0.0.0.0`. Fixed: both port mappings are
now bound to `127.0.0.1` only, and the admin password is required from an
untracked `.env` (`GF_SECURITY_ADMIN_PASSWORD=${GRAFANA_ADMIN_PASSWORD:?...}`,
`.env.example` added, `.env` already gitignored) — `docker compose up`
fails fast instead of running with a guessable default.

## Day 19: production-style Prometheus monitoring

**Task:** Add production-style monitoring. Integrate Prometheus metrics
with the FastAPI service, instrumenting total/successful/failed inference
requests, request-duration and TTFT histograms, output token counts and
throughput, concurrent requests, queue depth, model/backend health, and
CPU/GPU metrics where supported, with bounded label cardinality (never a
request ID or raw prompt). Provide Prometheus config, Grafana provisioning
+ dashboard, a local Docker Compose setup where supported, tests for
metrics correctness, real histograms (not averaged percentiles), scrape
verification if containers are available, and documentation.

**Files touched:**
- `src/inference_optimizer/api/metrics.py` — full rewrite on
  `prometheus_client` (Counter/Histogram/Gauge, per-instance
  `CollectorRegistry`), replacing Day 4's hand-rolled text exposition.
- `src/inference_optimizer/api/app.py` — middleware updated to the new
  (now synchronous) `Metrics` API and to update `queue_depth`; `/generate`
  and `/generate/stream` record inference success/failure, TTFT, and
  approximate output tokens; `/health` updates the backend-health gauge;
  a new `RequestValidationError` handler records pydantic validation
  failures as a bounded `validation_error` error_type; `/metrics` now
  calls `Metrics.render()`.
- `pyproject.toml` — added `prometheus-client>=0.20,<0.22` to the
  `serving` extra.
- `tests/unit/test_metrics.py` (new, 12 tests).
- `monitoring/prometheus.yml`, `monitoring/grafana/provisioning/
  datasources/datasource.yml`, `monitoring/grafana/provisioning/
  dashboards/dashboard.yml`, `monitoring/grafana/dashboards/
  inference_optimizer.json` (new).
- `docker-compose.yml` (new, repo root) — Prometheus + Grafana only.
- `docs/monitoring.md` (new).
- `CLAUDE.md`, `ARCHITECTURE.md` — Day 19 sections added.

**Design decisions:**
- Each `Metrics()` owns its own `CollectorRegistry` rather than the global
  default one: `create_app()` is called many times per process throughout
  this project's existing test suite, and the default registry raises
  `ValueError: Duplicated timeseries` on a second registration of the
  same metric name.
- `output_tokens` is a single `Histogram`, not a `Histogram` + a separate
  `Counter`: a Histogram already exposes a cumulative `_sum` series, so
  `rate(inference_optimizer_output_tokens_sum[5m])` directly gives output
  token throughput (brief item 6) without a second, duplicate running
  total under a different name.
- Output token counts are an approximate whitespace-based count
  (`benchmark/token_counter.py`'s `WhitespaceApproxCounter`, reused, not
  duplicated), not a real tokenizer — same dependency-free-hot-path
  decision Day 18 made for the context-limit guard. Metric HELP text says
  "approximate" explicitly; never presented as exact.
- CPU/GPU metrics are sampled once per `/metrics` scrape (pull), reusing
  Day 8's `profiler/sampler.py::sample_resources()` unchanged, rather than
  a background sampling thread — matches Prometheus's own pull model and
  keeps the service itself free of a new background task. A field
  `sample_resources()` cannot read (no GPU, a psutil error) is left
  unset, never written as a fabricated 0; `gpu_available` is always set
  so "no GPU" stays visible rather than silent.
- Queue depth is read from Day 18's `ConcurrencyLimiter.queued` directly
  in the request middleware (before and after `call_next`), rather than
  adding a new callback/observer hook into `ConcurrencyLimiter` itself —
  no behavior change to that class was needed.
- Every label (method, path/endpoint, status, outcome, error_type,
  backend_type) is drawn from a small closed set fixed in code; verified
  directly by a test that posts a traceable request ID and a distinctive
  prompt string and asserts neither appears anywhere in the `/metrics`
  response text.
- The monitoring stack's `docker-compose.yml` runs only Prometheus +
  Grafana, scraping a host-run `serve` process via `host.docker.internal`
  — containerizing the service itself was judged out of scope given this
  project's already-fragile pinned `llama-cpp-python==0.3.2` CPU wheel and
  GGUF checkpoint setup on Windows.

**Test outcomes (measured, this session):**
- `pytest tests/unit/test_metrics.py -q` → **12 passed**.
- `pytest tests/unit -q` (full suite) → **384 passed, 3 failed** — the
  same pre-existing, unrelated `test_hardware_detector.py::TestDetectGPU`
  failures documented since Day 16/18 (this machine's working `pynvml`
  defeats those tests' nvidia-smi-fallback monkeypatches). Zero
  regressions from Day 19's changes.
- `ruff check` on every touched/new file → clean (one real issue found
  and fixed: an unsorted import block in `metrics.py` and an unused
  `pytest` import in `test_metrics.py`, both via `ruff check --fix`).
- `mypy src/inference_optimizer/api` → `Success: no issues found in 7
  source files`.
- `python -c "import json; json.load(open('monitoring/grafana/
  dashboards/inference_optimizer.json'))"` → parses without error.
- `docker compose version` → `v2.31.0-desktop.2` (installed).
- `docker version` → `error during connect: ...
  dockerDesktopLinuxEngine ...` — **Docker Desktop's engine was not
  running this session.** Live scrape verification against a running
  Prometheus container was therefore **not performed**; this is stated
  plainly in docs/monitoring.md along with the exact commands to run it
  once the engine is up, rather than assumed or fabricated.

**Bug found and fixed this session:** the first implementation named a
`Histogram` `inference_optimizer_output_tokens` and a separate `Counter`
`inference_optimizer_output_tokens_total`. `prometheus_client` strips a
Counter's trailing `_total` to get its base family name for duplicate
detection, which collided with the Histogram's own full name — every
`create_app()` call raised `ValueError: Duplicated timeseries in
CollectorRegistry: {'inference_optimizer_output_tokens', ...}`. Fixed by
removing the redundant Counter entirely (see design decision above);
caught immediately by `pytest tests/unit/test_api.py` failing on every
test that called `create_app()`.

**Unresolved / deferred:**
- No live container-based scrape verification was performed this session
  (Docker Desktop's engine wasn't running) — see docs/monitoring.md for
  the exact commands to verify it once it is.
- CPU/GPU gauges only update on a `/metrics` scrape, not continuously — a
  spike between two scrapes is invisible to Prometheus.
- Output token counts/throughput remain an approximate whitespace count,
  not a real tokenizer count; wiring in the project's existing
  `HFTokenizerCounter` is a possible future improvement, not built this
  day (same tradeoff Day 18 made for the context-limit guard).
- The Grafana dashboard's panels were not tuned against a real sustained
  load run; they are a reasonable starting point, not a validated
  baseline like Day 10/11/18's load-test-derived reports.
- The 3 pre-existing `test_hardware_detector.py` GPU-detection failures
  remain unrelated to this day's scope and were left as found.

## Day 20: reproducible inference performance regression detection

**Task** (verbatim): Build a reproducible inference performance regression
detection system — immutable benchmark run identifiers; a reference
baseline configuration; comparison of new runs against a compatible
baseline; compatibility checks for model, hardware, workload, backend
version, and sampling configuration; absolute and percentage changes for
throughput, TTFT, TPOT, and p95 latency; configurable performance
regression thresholds; variability-aware comparisons across repeated
benchmark runs; a Markdown and JSON regression report; a command that
returns a nonzero exit status for a confirmed regression; automated tests
for threshold logic and incompatible comparisons. Configure GitHub Actions
to run CPU-only unit tests and lightweight mock-server benchmark
validation; do not run expensive real GPU benchmarks on standard CI
runners; support manually triggered, self-hosted GPU benchmarking when
infrastructure is available; document the difference between a
statistically supported regression and ordinary benchmark noise.

**Files touched:**
- `src/inference_optimizer/regression/` (new): `models.py`,
  `compatibility.py`, `config.py`, `comparator.py`, `render.py`,
  `runner.py`, `__init__.py`.
- `src/inference_optimizer/cli/main.py`: new `regression-check` command.
- `configs/regression.yaml` (new): default thresholds.
- `tests/unit/test_regression.py` (new): 12 tests.
- `scripts/ci_regression_smoke.py` (new): mock-server CLI exit-code smoke
  validation for CI.
- `.github/workflows/ci.yml` (new): CPU-only CI (ruff, mypy, full mocked
  test suite, smoke script).
- `.github/workflows/gpu-benchmark.yml` (new): manual, self-hosted GPU
  benchmark workflow.
- `docs/regression.md` (new).
- `CLAUDE.md`, `ARCHITECTURE.md`, `PROGRESS.md`: Day 20 sections.

**Design decisions:**
- **Immutable run ID**: reused Day 6's `RunMetadata.run_id` (a `uuid4`
  minted once, never mutated) rather than inventing a second ID scheme —
  it already satisfies "immutable benchmark run identifiers."
- **Compatibility before comparison**: `check_compatibility` runs first;
  an incompatible pair short-circuits to `status="incompatible"` with zero
  metric comparisons computed, rather than computing (and potentially
  misreading) a percent change between two non-comparable runs.
- **p50 for throughput/TTFT/TPOT, p95 specifically for latency**, per
  brief item 5 — matches `report/variability.py`'s existing p50 convention
  for the first three and the brief's explicit callout for the fourth.
- **Variability-aware confirmation reuses Day 7's `compute_variability`
  unchanged** rather than building a second repeat-to-repeat spread
  calculation. `regression_confirmed` requires both a threshold crossing
  and the change to exceed a configurable multiple of the baseline's own
  coefficient of variation; a crossing that fails the CV check is
  `inconclusive`, never silently dropped or silently upgraded to
  "confirmed." This is the mechanism documented in docs/regression.md as
  distinguishing a statistically supported regression from ordinary
  benchmark noise — explicitly described there as a pragmatic noise
  filter, not a formal significance test (repeat counts here are too
  small, typically 2-4, for a reliable p-value).
- **CLI exit codes**: 0 (no regression), 1 (config/report load error), 2
  (confirmed regression — the brief's required nonzero exit), 3
  (incompatible runs). Three distinct nonzero codes so CI/scripts can tell
  "fix your inputs" apart from "real regression" apart from "can't compare
  these."
- **CI design**: `ci.yml` installs only the `dev` extra (already
  self-contained with fastapi/plotly/pyarrow/rouge-score duplicated in
  from the optional extras, per the project's existing pattern) — no
  `serving` extra, no real llama-cpp-python wheel, no GPU anywhere in this
  workflow. `gpu-benchmark.yml` is `workflow_dispatch`-only with
  `runs-on: [self-hosted, gpu]`; with no such runner registered in this
  repo, a trigger queues and nothing executes — satisfying "do not run
  expensive real GPU benchmarks on standard CI runners" structurally, not
  via a conditional that could be misconfigured.

**Test outcomes (measured, this session):**
- `pytest tests/unit/test_regression.py -q` → `12 passed`.
- `pytest tests/unit -q` → `396 passed, 3 failed` (the 3 are the same
  pre-existing `test_hardware_detector.py::TestDetectGPU` failures tracked
  since Day 16/18/19, unrelated to this day's scope).
- `ruff check` → clean on all new/edited files after one `--fix` pass
  (extracted two long lines in `comparator.py` and the test file into
  helper functions/calls instead of suppressing the line-length rule).
- `mypy src/inference_optimizer/regression`, `mypy src/inference_optimizer/cli`,
  `mypy scripts/ci_regression_smoke.py` → all "Success: no issues found."
- Manual CLI smoke test (`python -m inference_optimizer regression-check
  ...` against hand-built synthetic `BaselineReport` JSON files): exit 2
  for a confirmed 50%-throughput-drop candidate, exit 0 for a candidate
  within threshold, exit 3 for an incompatible (different model revision)
  candidate — all three verified directly this session, matching
  `scripts/ci_regression_smoke.py`'s own automated assertions (which also
  passed, exit 0).

**Unresolved / deferred:**
- No second real baseline run was executed on this machine with a
  deliberately introduced slowdown to exercise the full pipeline against
  genuine `baseline_*_report.json` files end-to-end — validation used
  hand-built synthetic fixtures (identical schema) instead, both in
  `tests/unit/test_regression.py` and the manual/CI smoke checks. Stated
  plainly in docs/regression.md rather than assumed equivalent.
- `backend_version` compatibility only checks `llama-cpp-python`'s
  installed version; `vllm`'s version is not checked (no confirmed-working
  CUDA host has ever produced a comparable `BaselineReport` on this
  project — same gap since Day 3/9).
- The CV-multiple noise filter is a heuristic, explicitly documented as
  not a formal statistical test (no p-value/confidence interval) given
  this project's small repeat counts.
- `.github/workflows/gpu-benchmark.yml` has never actually been run (no
  self-hosted GPU runner is registered for this repo) — its correctness
  is reviewed by inspection, not a real execution, and is stated as such.
- The 3 pre-existing `test_hardware_detector.py` GPU-detection failures
  remain unrelated to this day's scope and were left as found.

## Day 21: Week 3 validation campaign

**Task:** Execute the Week 3 validation campaign and produce a technical
report. Select reference and best eligible optimized configurations;
verify compatible comparison conditions; repeat benchmark workloads at
concurrency 1/4/8/16/32; execute mixed-workload and burst-load scenarios;
execute model-quality evaluations; record CPU/GPU utilization and memory;
calculate improvements and quality deltas using real data; analyze
p95/p99 latency behavior and errors under saturation; run unit,
integration, and relevant stress tests; generate WEEK3_REPORT.md with
evidence, limitations, reproducibility instructions, and unresolved
engineering risks, including a baseline-vs-optimized comparison table,
reporting only improvements actually demonstrated, and a readiness review
for the final dashboard and public release.

**Files touched:** `configs/week3/validation.yaml` (new), `WEEK3_REPORT.md`
(new), `reports/week3/validation_report.json`, `reports/week3/simulator_report.json`,
`reports/week3/reliability_findings_week3.md`, `reports/week3/validation_chart.png`
(new result artifacts, preserved copies -- see below), `ARCHITECTURE.md`,
`PROGRESS.md`. No `src/` changes this day -- Day 21 is a measurement
campaign, not a feature, reusing Day 14's optimizer, Day 15's simulator,
Day 16/17's eval results, and Day 18's reliability suite entirely
unchanged.

**Design decisions:**
- Reference = Day 6's `configs/baseline.yaml` (no batching override).
  "Best eligible optimized" = Day 14/17's real recommendation
  (`llama_cpp_batching: n_batch=512/n_ubatch=512` explicit). Chose these
  because Day 14/17 already ran the real optimizer search and quality
  gate on this hardware -- Day 21 validates that output, it doesn't
  re-select a configuration from scratch.
- Verified before measuring, not after: per `docs/batching.md` (Day 11),
  512/512 is llama.cpp's own compiled default, so this pair differs
  structurally only in whether the default is pinned explicitly. A new
  direct check (two backends started, 3 fixed `temperature=0.0` prompts)
  confirmed byte-identical output between them -- this fact shaped every
  later interpretation (why quality wasn't re-evaluated per batching arm,
  why the concurrency-sweep numbers were run through Day 20's noise logic
  before calling anything an improvement).
- Concurrency sweep run through Day 14's optimizer grid runner, not a new
  script and not `serve`+`load-test` -- `BaselineConfig`/`ApiSettings`/
  `EvalConfig` all take only a `ModelConfig` path, with no way to vary
  `BackendConfig` batching; the optimizer module is the only place in this
  codebase that constructs `BackendConfig` directly. Reusing it avoided
  writing new orchestration code for something already built and tested
  (Day 14/17).
- Applied Day 20's noise-vs-threshold reasoning to the concurrency sweep's
  raw numbers by hand (per-repeat coefficient of variation vs. the
  apparent percent change) rather than reporting the raw throughput table
  at face value, since several of the apparent "optimized wins" were
  within 1-2x the measured repeat-to-repeat noise.
- Reused Day 15's simulator config as-is (it already compared this exact
  reference/optimized pair under mixed-category + burst traffic) rather
  than writing a new mixed-workload harness.
- Reused Day 16/17's existing eval reports for quality rather than
  re-running the eval harness, justified by the byte-identity check above,
  not assumed.

**Test outcomes (measured, this session):**
- `python -m inference_optimizer optimize --config configs/week3/validation.yaml`
  -> 10/10 candidates completed, 0 rejections, 0% failure rate at every
  concurrency level including 32.
- `python -m inference_optimizer simulate --config configs/simulator.yaml`
  -> both baseline and optimized: offered 2.20 req/s, successful 1.20
  req/s, failure_rate 45.45% (15/40), all 30 failures HTTP 422 on
  `long_context_qa` category (context_limit exceeded), identical on both
  configs.
- `python -m inference_optimizer reliability-test --config configs/reliability.yaml`
  -> reproduced Day 18's documented behavior exactly across all 12
  scenarios; overall rejection rate 23.8%; zero hangs, zero unhandled
  crashes.
- `pytest tests/unit tests/integration -q` -> 419 passed, 3 failed
  (same pre-existing `test_hardware_detector.py::TestDetectGPU` failures
  tracked since Day 16), 2 skipped (`real_backend`, opt-in, unset).
- Direct output-identity check (new, one-off script, not in `tests/`):
  3/3 prompts byte-identical between reference and optimized backend
  configs at `temperature=0.0`.

**Unresolved/deferred:**
- No statistically confirmed performance improvement was found from Day
  14's optimizer recommendation over the plain reference configuration
  under this campaign's heavier/repeated load -- stated as the campaign's
  central finding in `WEEK3_REPORT.md`, not glossed over.
- `long_context_qa` prompts are unconditionally rejected by the deployed
  model's `context_limit: 2048` under Day 15's mixed-workload trace --
  config-independent, needs a fix (raise context limit or filter the
  category) before any public "handles mixed workloads" claim.
- Day 20's `regression-check` cannot be run directly on this campaign's
  reference/optimized pair -- `BaselineConfig` has no batching field, so
  there is no single CLI path producing two comparable `BaselineReport`s
  across a batching-only change. Not built this session (outside Day 21's
  stated scope).
- First attempt at the concurrency sweep overwrote Day 14's committed
  `reports/optimizer/optimizer_report.json` (the `optimize` CLI's
  `--output` default) before being caught and restored via `git checkout`
  with the Week 3 content preserved separately under `reports/week3/`;
  same overwrite happened once more for `reports/simulator/simulator_report.json`
  and `reports/reliability/findings.md`, both recovered the same way. No
  data was lost, but the CLI's default output path is a sharp edge worth
  revisiting in a future day.
- The Starlette `StreamingResponse` header-withholding measurement gap
  (documented since Day 11) remains unfixed and still affects this
  session's latency/TTFT numbers under concurrent streaming load.
- The 3 pre-existing `test_hardware_detector.py` GPU-detection failures
  remain unrelated to this day's scope and were left as found.

## Day 22: Streamlit dashboard

**Task:** Build a polished Streamlit dashboard with: system overview;
benchmark experiment selector; KPIs for throughput/TTFT/TPOT/p95 latency;
latency distribution plots; latency-vs-throughput plots; quantization
comparison charts; GPU/CPU resource utilization charts; quality-vs-
performance plots; Pareto frontier highlighting eligible configurations;
exportable results and technical reports. Use Plotly for interactive
charts. Read metrics from the existing experiment database and result
files. Keep dashboard code separate from benchmarking logic. Show N/A for
unavailable data, not invented values. Handle missing datasets, empty
experiments, and different hardware configurations gracefully. Create
smoke tests for dashboard data-loading functions and validate using real
saved benchmark results.

**Files touched:** `src/inference_optimizer/dashboard/{__init__,discovery,
models,loaders,app}.py` (new package), `src/inference_optimizer/cli/main.py`
(new `dashboard` command), `tests/unit/test_dashboard_loaders.py` (new,
22 tests), `docs/dashboard.md` (new), `ARCHITECTURE.md`, `CLAUDE.md`,
`PROGRESS.md`. `pyproject.toml`'s `dashboard` extra (streamlit+plotly) was
already declared pre-session and unused until now -- installed this
session, not added.

**Design decisions:**
- No experiment database exists in this project (checked: no SQLite file,
  no DB dependency anywhere) -- the brief's "existing experiment database
  and result files" is, here, the result/report files every earlier day's
  CLI already writes. Stated explicitly in `dashboard/__init__.py` and
  `docs/dashboard.md` rather than silently assumed or invented.
- Dashboard code kept separate from benchmarking logic structurally:
  `loaders.py` is the only file parsing benchmarking-domain schemas
  (`BaselineReport`, `OptimizerReport`, etc.) directly; `app.py` (the
  Streamlit script) imports only `dashboard.*` plus Day 2's read-only
  `detect_hardware()` -- never `benchmark/`/`baseline/`/`optimizer/`
  directly, and never starts a backend or runs a benchmark.
- `discovery.py` uses a fixed glob-pattern registry rather than a generic
  recursive scan, so each experiment kind's location is explicit and
  documented (mirrors Day 20's fixed-dimension-list design choice for
  compatibility checks).
- Every loader returns `None`/empty on missing or malformed input rather
  than raising, and every UI section checks for that and renders "N/A" --
  verified by dedicated `tmp_path`-based tests, not just by real-data
  tests.
- The Pareto frontier section reads Day 14/17's own `pareto_frontier`/
  `ranked_feasible` fields directly rather than recomputing them, to avoid
  the dashboard silently disagreeing with the optimizer's own answer.

**Test outcomes (measured, this session):**
- `pytest tests/unit/test_dashboard_loaders.py -v` -> 22 passed, 0 skipped
  (every real result file the tests target was present on this machine).
- `pytest tests/unit tests/integration -q` -> 441 passed, 3 failed (same
  pre-existing `test_hardware_detector.py::TestDetectGPU` failures), 2
  skipped (`real_backend`, opt-in, unset).
- `ruff check` -> clean after fixing 4 line-length violations and 2
  B023 loop-variable-closure warnings in `loaders.py` (fixed by binding
  `row` as a default argument rather than relying on closure capture).
- `mypy src/inference_optimizer/dashboard` and `mypy
  src/inference_optimizer/cli/main.py` -> both "Success: no issues found"
  after fixing 5 narrowing errors (switched `value not in (None, "")` to
  an explicit `value is None or value == ""` check mypy can narrow on, and
  replaced two ambiguous list comprehensions with an explicit typed
  accumulation loop in `RunView.kpis()`).
- Live app smoke test: `streamlit run ... --server.headless true` launched
  with no traceback in its log; `curl` against its root and
  `/_stcore/health` both returned HTTP 200 -- an actual rendered-page
  check, not only a loader-layer unit test.

**Unresolved/deferred:**
- No authentication/multi-user support (same local/dev-only scope as Day
  4's `serve`).
- The latency-vs-throughput plot mixes requests/s (simulator) and tok/s
  (load-test) on one axis without converting between them -- stated as a
  labeling choice (the conversion isn't always well-defined), not hidden.
- The Pareto frontier selector shows one optimizer report at a time, not
  a merged frontier across multiple optimizer runs -- out of this day's
  stated scope.
- `discovery.py`'s registry is a fixed pattern list; a future day's new
  result-file naming convention needs a new registry entry added by hand.
- The 3 pre-existing `test_hardware_detector.py` GPU-detection failures
  remain unrelated to this day's scope and were left as found.

## Day 23: Experiment management API

**Task (verbatim):**
```
DAY 23: Implement an experiment management API.

Add FastAPI endpoints for:
- Listing models and inference backends.
- Listing experiment configurations.
- Starting a benchmark experiment.
- Retrieving experiment status.
- Listing historical experiments.
- Retrieving benchmark metrics.
- Comparing compatible experiments.
- Retrieving recommended configurations.
- Cancelling a running experiment.

Use a single-host experiment runner initially.

Implement safe process management, bounded job concurrency, and persistent
experiment status.

Prevent simultaneous conflicting experiments on the same GPU unless
intentionally configured.

Do not use in-process FastAPI background tasks for heavy, long-lived GPU
benchmarking if a separate managed worker is more reliable.

Add schema validation and safeguards against arbitrary shell command
execution.

Connect the Streamlit dashboard to these endpoints.

Write API tests and verify experiment lifecycle behavior.
```

**Files touched:**
- New `src/inference_optimizer/experiment_api/` package: `__init__.py`,
  `schemas.py`, `security.py`, `store.py`, `registry.py`, `runner.py`,
  `metrics.py`, `compare.py`, `recommendation.py`, `app.py`.
- `src/inference_optimizer/cli/main.py`: new `experiment-api` command
  (launches via uvicorn, default port 8100, mirrors `serve`'s pattern).
- New `src/inference_optimizer/dashboard/experiment_client.py` (httpx
  wrapper, no direct imports of `experiment_api` or benchmarking modules).
- `src/inference_optimizer/dashboard/app.py`: new "Live experiments"
  section wired into `main()`.
- New `tests/unit/test_experiment_api.py` (16 tests) and
  `tests/unit/test_dashboard_experiment_client.py` (2 tests, real uvicorn
  server in a background thread).
- New `docs/experiment_api.md`.
- `CLAUDE.md`/`ARCHITECTURE.md`: Day 23 sections added.

**Design decisions:**
- `regression` is deliberately excluded from the startable `ExperimentType`
  set -- it compares two already-completed reports, not a config, so it
  doesn't fit the "start an experiment" shape. The compare endpoint covers
  comparing any two completed experiments generically instead.
- Every experiment is a real child OS process
  (`asyncio.create_subprocess_exec`, fixed argv, never `shell=True`)
  running one of the nine already-built CLI subcommands, never run
  in-process -- directly satisfies the brief's explicit "do not use
  in-process FastAPI background tasks for heavy GPU benchmarking" rule.
- `config_path` is restricted to a real `.yaml` file inside `configs/`
  via `Path.resolve()` + `is_relative_to` (blocks `../` traversal and
  absolute-path escapes) before any argv is built -- the brief's
  "safeguards against arbitrary shell command execution" requirement.
- GPU exclusivity is a single shared `asyncio.Lock`, not a second
  semaphore layered on top of `max_concurrent_jobs` -- simpler, and
  correctly serializes GPU-using experiments even when
  `max_concurrent_jobs > 1` for non-GPU types like `reliability`.
- No experiment database -- persistent status is one atomically-written
  JSON file per experiment, same no-DB decision as Day 22, extended to a
  write path (not just reads).
- Metrics retrieval reuses Day 22's `dashboard.loaders` rather than a
  second parser; comparison reuses Day 20's `check_compatibility`;
  recommended-config reads Day 14/17's stored recommendation unchanged --
  all three avoid a second code path that could silently disagree with an
  existing, already-tested one.
- The dashboard's new section talks to the experiment API only over HTTP
  (`experiment_client.py`), preserving Day 22's dashboard/benchmarking-
  logic separation -- the dashboard still never imports `experiment_api`
  or any benchmarking module directly.

**Test outcomes (measured, this session):**
- `pytest tests/unit/test_experiment_api.py -v` -> 16 passed, 0 skipped.
- `pytest tests/unit/test_dashboard_experiment_client.py -v` -> 2 passed
  (real uvicorn server on a free local port, real `httpx` calls over a
  real socket -- not an ASGI transport).
- `pytest tests/unit tests/integration -q` -> 459 passed, 3 failed (same
  pre-existing `test_hardware_detector.py::TestDetectGPU` failures), 2
  skipped (`real_backend`, opt-in, unset) -- net +18 over Day 22's 441.
- `ruff check` -> clean after fixing one E501 in `runner.py`.
- `mypy` on `experiment_api`, `cli/main.py`, and both new test files ->
  all "Success: no issues found" after fixing one `metrics.py` type
  error (two branches reused the same `points` variable name with
  different element types; renamed one).
- Live Streamlit smoke test: `streamlit run ... --server.headless true`
  with the new "Live experiments" section relaunched; `curl` against root
  and `/_stcore/health` both returned HTTP 200, no traceback in the log.

**Unresolved/deferred:**
- Fixed-filename reports (`load_test`/`batching`/`context_length`/
  `simulator`/`optimizer`/`reliability`) can be overwritten by a later
  same-type run; `ExperimentRunner`'s report lookup is correct under the
  default GPU-exclusive serialization but ambiguous if a caller
  deliberately disables it for two same-type experiments.
- No log-streaming endpoint; stderr is captured only on failure (last
  4000 chars) in the status record.
- `batching`/`context_length` experiment types have no dashboard loader,
  so `/metrics` reports them unavailable rather than guessing a parser.
- No authentication (same local/dev-only scope as `serve`/`dashboard`).
- The 3 pre-existing `test_hardware_detector.py` GPU-detection failures
  remain unrelated to this day's scope and were left as found.

## Day 24: Containerized deployment

**Task (verbatim):**
```
DAY 24: Containerize the LLM Inference Optimization Engine.

Implement:
1. A Dockerfile for the FastAPI control plane.
2. A Dockerfile or compatible setup for the dashboard.
3. Docker Compose services for API, dashboard, and optional monitoring.
4. Documented deployment of the model-serving backend.
5. Persistent volumes for experiment results.
6. Environment-based configuration.
7. Health checks.
8. Resource limits where supported.
9. Separate CPU and NVIDIA GPU deployment instructions.
10. A clean shutdown procedure for benchmark workers.

Use pinned or documented dependency versions.

Avoid embedding model download tokens or secrets into images.

Ensure the deployment reflects the actual backend architecture and does
not pretend GPU support exists on unsupported platforms.

Test image builds and service startup where Docker is available.

Provide complete setup and troubleshooting documentation.
```

**Files touched:**
- New `docker/api.Dockerfile`, `docker/api.gpu.Dockerfile`,
  `docker/dashboard.Dockerfile`.
- New `docker-compose.gpu.yml`; `docker-compose.yml` rewritten (Day 19's
  monitoring-only file -> full stack, monitoring moved behind a profile).
- `monitoring/prometheus.yml`: scrape target changed from
  `host.docker.internal:8000` to `api:8000` (the service now runs in the
  same compose network).
- New `.dockerignore`.
- `src/inference_optimizer/experiment_api/runner.py`: `stop_workers()`
  rewritten to actually terminate in-flight benchmark subprocesses (the
  brief's "clean shutdown procedure"), new `terminate_timeout_seconds`
  constructor param, `ProcessLookupError` race guards.
- `src/inference_optimizer/experiment_api/app.py`: new `GET /health`.
- `src/inference_optimizer/dashboard/app.py`: `_DEFAULT_EXPERIMENT_API_URL`
  now reads `EXPERIMENT_API_BASE_URL` from the environment.
- `tests/unit/test_experiment_api.py`: new
  `test_shutdown_terminates_running_subprocess`.
- New `docs/deployment.md`.
- `CLAUDE.md`/`ARCHITECTURE.md`: Day 24 sections added.

**Design decisions:**
- One image (`docker/api.Dockerfile`) serves both the `api` and
  `experiment-api` Compose services via different `command:` overrides,
  rather than two near-identical Dockerfiles -- both need the same
  `serving` extra and the same nine CLI subcommands available, so
  duplicating the image would duplicate the dependency set for no benefit.
- `docker/api.gpu.Dockerfile` is written to llama-cpp-python's own
  documented CUDA build procedure but marked UNTESTED in the file itself
  and in every doc referencing it -- there is no CUDA host anywhere in
  this project's development history (CLAUDE.md Day 3/9), so claiming it
  works without building and running it on one would violate the brief's
  explicit "does not pretend GPU support exists on unsupported platforms"
  rule. It deliberately does not attempt to make vLLM usable either.
- Monitoring moved behind a Compose `profile` rather than staying always-on
  -- the brief says "optional monitoring" explicitly, and Day 19's
  always-on prometheus/grafana predates that requirement.
- The actual "clean shutdown procedure for benchmark workers" required a
  real code fix, not just a Dockerfile convention: cancelling an asyncio
  worker task was already in place from Day 23 but never touched the real
  child OS process, which would have been orphaned under `docker stop`.
  Fixed in `runner.py`, not worked around with a shell wrapper script.
- Results/reports persist via named Docker volumes (survive container
  recreation); the model cache and configs stay as host bind-mounts since
  they are human-managed inputs the container should never silently
  vendor a stale copy of.
- No model file, HF token, or `.env` secret is ever `COPY`'d into an
  image layer -- checked directly in both Dockerfiles (only `pyproject.toml`,
  `README.md`, and `src/` are copied) and in `.dockerignore`.

**Test outcomes (measured, this session):**
- `pytest tests/unit tests/integration -q` -> 460 passed, 3 failed (same
  pre-existing `test_hardware_detector.py::TestDetectGPU` failures), 2
  skipped -- net +1 over Day 23's 459 (the new shutdown test).
- `ruff check src tests` / `mypy src` -> both clean.
- Docker Desktop's engine was not running at the start of this session;
  started and confirmed live via `docker version`/`docker info` before
  building anything.
- `docker build -f docker/api.Dockerfile -t inference-optimizer-api:test .`
  -> succeeded (exit 0, ~1.55 GB image).
- `docker build -f docker/dashboard.Dockerfile -t
  inference-optimizer-dashboard:test .` -> succeeded (exit 0).
- `docker compose up --build` (api + experiment-api + dashboard) -> all
  three containers reached Compose `healthy` status. Verified with real
  HTTP calls against the running containers, not just container status:
  `GET http://localhost:8000/health` -> `{"healthy": true, ...,
  "model_loaded": true}` (the real GGUF checkpoint actually loaded inside
  the container); `GET http://localhost:8100/health` -> `{"healthy":
  true}`; `GET http://localhost:8501/_stcore/health` -> HTTP 200; `POST
  http://localhost:8000/generate` with a real prompt -> a real generated
  response from the containerized llama.cpp backend; `GET
  http://localhost:8100/experiment-configs` -> the real nine-entry
  registry read from inside the container.
- `docker compose down` -> completed in ~2 seconds, no orphaned
  containers or processes.
- **Found and fixed during this testing** (not assumed to work from
  reading the compose file alone): the original
  `GRAFANA_ADMIN_PASSWORD:?required` default broke plain `docker compose
  up` even when the `monitoring` profile wasn't requested, because
  Compose interpolates every service's environment block at parse time
  regardless of profile activation. Switched to a labeled placeholder
  default (`changeme-set-GRAFANA_ADMIN_PASSWORD`) and documented the real
  requirement in docs/deployment.md instead of relying on Compose to
  enforce it.
- The GPU Dockerfile/compose override was **not** built or run this
  session -- no CUDA host is available here, stated explicitly rather
  than assumed to work from the Dockerfile's text alone.

**Unresolved/deferred:**
- GPU deployment path is unverified by construction (no CUDA host
  available anywhere in this project's history).
- No container-to-container TLS or authentication -- same local/dev-only
  scope every earlier day's API/dashboard already carries.
- A crashed (not gracefully stopped) `experiment-api` container still
  leaves a `running` status record with a stale PID after restart --
  persistent status doesn't re-verify a PID across a container restart;
  a pre-existing Day 23 limitation, not addressed by containerizing it.
- The 3 pre-existing `test_hardware_detector.py` GPU-detection failures
  remain unrelated to this day's scope and were left as found.

## Day 25: end-to-end automated benchmark experiment suite

**Task (verbatim):**
```
DAY 25: Create an end-to-end automated benchmark experiment suite.

Implement a command resembling:

python -m inference_optimizer experiment run --config configs/full_experiment.yaml

The suite should:
1. Validate system readiness and experiment configuration.
2. Select supported models and quantization formats.
3. Apply the requested inference-server configuration.
4. Start or connect to the appropriate model server.
5. Execute warmups.
6. Run controlled workload and concurrency experiments.
7. Record profiling data.
8. Run model quality evaluation.
9. Persist all raw and aggregate results.
10. Generate optimization recommendations and reports.
11. Cleanly stop processes it launched.
12. Support failure recovery and partial experiment resumption.

Add configuration validation, execution logs, and a dry-run mode.

Create a small smoke-test configuration that completes with limited compute.

Run the smoke test, examine errors, and fix detected integration problems.

Do not perform the full expensive benchmark suite automatically unless resources permit.
```

**Files touched:**
- New `src/inference_optimizer/experiment_suite/` package: `config.py`,
  `readiness.py`, `state.py`, `sweep.py`, `runner.py`, `report.py`,
  `dry_run.py`, `__init__.py`.
- `src/inference_optimizer/cli/main.py`: new `experiment` Typer sub-app
  with an `experiment run` command (`--config`/`--dry-run`/`--resume`).
- New `configs/full_experiment_smoke.yaml` (actually run) and
  `configs/full_experiment.yaml` (validated via `--dry-run` only).
- New `tests/unit/test_experiment_suite.py` (10 tests).
- New `docs/experiment_suite.md`.
- `CLAUDE.md`/`ARCHITECTURE.md`: Day 25 sections added.

**Design decisions:**
- No new measurement logic anywhere in this package -- every number comes
  from an already-built, already-tested day's own function
  (`baseline.run_baseline`, a Day-14-pattern closed-loop sweep built on
  `loadtest.run_closed_loop`, `evaluation.run_evaluation`,
  `evaluation.compare_runs`). This day's own code is orchestration,
  validation, persistence, and reporting around those calls.
- Per-choice isolation: each quantization choice's stages run inside one
  `try`/`except` in `runner.py::_run_choice`. A real exception marks only
  that choice `"failed"` with the real message and the suite continues --
  verified by a unit test, not just claimed.
- `backend_factory`/`token_counter` were threaded through
  `run_concurrency_sweep`/`_run_choice`/`run_suite` specifically so the
  suite's own orchestration could be exercised against a fake backend in
  under 4 seconds of test time, rather than requiring a real
  subprocess/model/network call for every test -- the same convention
  every earlier day already established for `run_baseline`.
- `SuiteState` persistence copies Day 23's atomic write-then-rename
  pattern (`tempfile.mkstemp` + `os.replace`) rather than inventing a new
  one, so a crash mid-write can't leave an unparseable state file that
  would break `--resume`.
- Recommendation ranking reuses Day 14's exact framing ("best observed
  ... within this tested search space," every violated constraint named
  when nothing is feasible) rather than inventing new language for the
  same kind of claim.

**Test outcomes (measured, this session):**
- `ruff check src tests` / `mypy src` -> both clean (after fixing E501/
  import-sort issues in the new package and `cli/main.py` during
  development).
- `pytest tests/unit/test_experiment_suite.py -q` -> 10 passed.
- `pytest tests/unit tests/integration -q` -> 470 passed, 3 failed (same
  pre-existing `test_hardware_detector.py::TestDetectGPU` failures), 2
  skipped -- net +10 over Day 24's 460.
- `python -m inference_optimizer experiment run --config
  configs/full_experiment_smoke.yaml --dry-run` -> readiness OK, printed
  the one-choice stage plan, no backend started.
- `python -m inference_optimizer experiment run --config
  configs/full_experiment_smoke.yaml` (real run, real GGUF checkpoint) ->
  readiness OK, baseline completed, concurrency sweep completed (levels
  1 and 2), recommended its only choice at a real measured throughput
  (~5.5-6.0 req/s across repeated runs -- varies run to run, never a
  fixed/fabricated number), `suite_report.json`/`.md` written under
  `results/experiment_suite/<run_id>/`.
- A `--resume` rerun against the same fixed `run_id` completed in ~2.5
  seconds and logged `suite_choice_skipped_already_completed` -- the
  already-completed choice's `backend_factory` was not called again.
- A deliberate two-choice run (`good` + a `backend_type: vllm` choice)
  confirmed the vLLM choice fails with this project's own real,
  pre-existing error message (no official Windows build) while `good`
  still completes and is still recommended -- failure recovery verified
  against a real failure mode, not only a synthetic one.
- `python -m inference_optimizer experiment run --config
  configs/full_experiment.yaml --dry-run` -> readiness OK, printed both
  choices' stage plans plus the regression-comparison reference. **Not
  run for real this session** -- per the brief's "Do not perform the full
  expensive benchmark suite automatically unless resources permit."

**Integration problem found and fixed while running the smoke test:**
- A unit test building the recommendation stage with
  `run_concurrency_sweep=False` (to isolate `backend_factory` call
  counting for the failure-recovery test) found every completed choice
  stayed unranked with `recommendation=None`, because
  `build_suite_report` only ever read concurrency-sweep throughput data.
  Fixed by adding `_baseline_metrics` as a fallback in `report.py`
  (mean/worst-p95/worst-failure-rate from the baseline's own repeats) and
  recording which source was actually used (`metrics_source`) in both the
  JSON and Markdown report, so a reader is never left guessing whether a
  number came from real concurrent load or just the single-stream
  baseline.

**Unresolved/deferred:**
- The concurrency sweep's `worst_p95_latency_ms` inherits Day 11's
  already-documented `StreamingResponse` header-withholding measurement
  gap (near-instant post-TTFT relay through the in-process ASGI client,
  not real generation time) -- stated in docs/experiment_suite.md, not
  silently trusted.
- `configs/full_experiment.yaml`'s real cost (2 backend starts, a
  6-level sweep each, a 20-example quality eval) was deliberately not
  spent this session, per the brief; running it for real is a separate,
  explicit decision for the user to make.
- No experiment database (same as every day since 22/23) -- state is one
  JSON file per run under `results/experiment_suite/<run_id>/`.
- The 3 pre-existing `test_hardware_detector.py` GPU-detection failures
  remain unrelated to this day's scope and were left as found.

## Day 26: final baseline-vs-optimized benchmark report

No new source module -- the brief asked to run and analyze final
comparison experiments, not build new measurement code. Re-running Day
21/`WEEK3_REPORT.md`'s batching comparison was skipped on purpose: that
campaign already found the optimizer's recommended batching config is
byte-identical to llama.cpp's own compiled default, so a repeat would
reproduce the same null result, not a new finding. Instead, "baseline"
vs. "optimized" is framed as Q8_0 (higher-fidelity reference) vs. Q4_K_M
(this project's actually-deployed quantized config) -- the one axis Day
9 already showed moves real numbers on this CPU-only hardware. **A real
fresh run** (`python -m inference_optimizer quantization-benchmark
--config configs/quantization_matrix.yaml`, 3 repeats, 2 warmups, 6
sampled prompts/repeat, identical workload sample both sides, 0 failures
across all 36 requests) measured Q4_K_M vs. Q8_0: TTFT p50 39.2% lower,
TPOT p50 13.8% lower, latency p95 34.1% lower, throughput p50 25.9%
higher, peak process RSS 26.1% lower; peak GPU memory identical (482.80
MB both -- this backend never touches the GPU, so that reading is the
idle device-wide value, not a per-config measurement, per the Day
6/8 GPU-memory-is-whole-device caveat). Applying this project's own Day
20 noise-aware confirmation rule (threshold **and** 2x the baseline's own
repeat-to-repeat CV) to these 3-repeat numbers, only the p95 latency
improvement clears both bars and counts as **confirmed**; TTFT, TPOT,
and throughput all moved favorably but are **not** statistically
distinguishable from this machine's repeat-to-repeat noise at n=3 --
reported as inconclusive rather than rounded up. Output quality reused
Day 16/17's existing Q8_0-vs-Q4_K_M evaluation unchanged (deterministic,
temperature=0, so re-running would reproduce it exactly): every one of
the 5 task types came back `inconclusive`, not "no regression," because
n=4 examples/task is below this project's own reliability floor of 5 --
no task showed a confirmed degradation either. Wrote
`FINAL_BENCHMARK_REPORT.md` at the repo root with the full comparison
table, the correct-direction speedup/latency/memory formulas, the
CV/confirmation table, the quality table, links to the freshly
regenerated charts (`reports/quantization/comparison_*.png`,
regenerated this session, not reused from the Day 9 run), and an
explicit limitations section (3 repeats insufficient to confirm every
metric, GPU memory not a real signal on this backend, quality n=4/task
below the reliability floor, no vLLM/cross-backend data on this
Windows/no-CUDA-host machine, no cherry-picking -- all 3 repeats per
config included in every mean/CV).

**Unresolved/deferred:**
- Confirming TTFT/TPOT/throughput beyond noise would need more than 3
  repeats per config -- not run this session, stated as a limitation
  rather than silently left out.
- Peak process RSS has no per-repeat breakdown in this project's
  profiler output (one peak per run, not per repeat), so its 26.1%
  reduction has no CV to judge against noise; reported as a single
  measured reading, not a confirmed one.

## Day 27: public GitHub release prep

No new source module -- this day is docs/release hygiene only. Checked the
repo for accidentally committed secrets/large artifacts first: `.gitignore`
already excludes `*.gguf`/`*.safetensors`/`*.bin`/`*.pt`/`results/*`/`.env`;
`git ls-files` shows nothing over ~516 KB tracked (the largest tracked files
are a few report JSON/PNGs, all well under 1 MB); a grep for API-key/secret/
password patterns across tracked non-Markdown files and for tracked `.env`-
style files found nothing except the existing `.env.example` placeholder
(`GRAFANA_ADMIN_PASSWORD=change-me`) -- confirmed clean, not assumed.
Asked the user to confirm the license before adding one (per the brief's
"after confirming licensing choices") -- MIT confirmed, matching the
README's pre-existing placeholder. Added `LICENSE` (MIT, with a note that
Qwen2.5 model weights are Apache-2.0 and not redistributed here) and
`CONTRIBUTING.md` (setup, required checks before a PR, the project's own
no-fabricated-numbers rule applied to contributions, and a note on the
hardware-gated vLLM/GPU paths being real contribution opportunities, not
dead code). Rewrote `README.md` from its stale Day-10 snapshot to a full
release-ready document: a first-screen value proposition built around the
project's actual measurement-rigor finding (not a generic pitch), a Mermaid
architecture diagram, a feature table linking every `docs/*.md`, hardware/
software requirements, separate CPU and GPU quick-starts (GPU quick-start
explicitly states the exact GPU-offload path has not been run end-to-end
and measured on this session's machine, and that vLLM has never run here
at all -- no claim beyond what's verified), baseline/quantization/
concurrency reproduction commands, a dashboard section stating plainly that
**no screenshots exist in this repo** (none were captured) with the exact
command to generate your own rather than fabricating a description of one,
a performance table pulling only Day 26's real measured numbers (with the
same statistically-confirmed-vs-inconclusive distinction preserved, not
smoothed over for marketing), an explicit limitations/tradeoffs/
reproducibility section, a test-strategy/CI section citing the real Day 25
`470 passed, 3 pre-existing failures, 2 skipped` suite result and explaining
why `gpu-benchmark.yml` queues harmlessly with no runner attached, and no
claim anywhere that this system is production-deployed (containerization
is described as "built and health-checked locally," never as a deployment).
Wrote `docs/technical_article.md`, a day-by-day engineering rationale
article citing the real incidents this project surfaced (the Day 10
concurrency bug, the Day 11 streaming-header measurement gap, the Day 16/17
small-sample quality-inconclusiveness finding, Day 26's own noise-gated
self-assessment) rather than a generic architecture overview.

**Unresolved/deferred:**
- No dashboard screenshots were captured or added -- stated as missing
  rather than faked; capturing and committing real ones under
  `docs/images/` is a reasonable follow-up once someone runs the dashboard.
- The GPU quick-start's `n_gpu_layers` offload path and vLLM were not
  actually executed this session (no change from prior days' hardware
  gap) -- the README says so explicitly rather than implying otherwise.
- LICENSE/CONTRIBUTING are new this session and have not yet been reviewed
  by anyone but the one licensing question asked of the user (MIT).
