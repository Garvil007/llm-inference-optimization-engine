# LLM Inference Optimization Engine

**A measurement-first benchmarking, profiling, and configuration-selection
toolkit for local LLM inference — built and validated end-to-end on a
4 GB-VRAM laptop GPU, with every number in this repo backed by a real run,
not an estimate.**

If you've ever asked "is Q4 actually faster than Q8 on my hardware, and by
how much, confirmed beyond noise or just a nicer-looking number from one
lucky run?" — this project answers that question for itself, on real
hardware, and shows its work: raw observations, repeat-to-repeat
variability, statistically-gated conclusions, and an explicit list of what
it couldn't measure here.

**Real, current result from this repo** (full details: [FINAL_BENCHMARK_REPORT.md](FINAL_BENCHMARK_REPORT.md)):
quantizing Qwen2.5-0.5B-Instruct from GGUF Q8_0 to Q4_K_M on this machine
measured a **34.1% reduction in p95 latency — confirmed beyond this
machine's own repeat-to-repeat measurement noise**, plus a 26.1% drop in
peak process RSS, at 0% failure rate across 36 requests. TTFT/TPOT/
throughput moved the same favorable direction but were *not* confirmed past
noise at 3 repeats — reported as inconclusive rather than rounded up. That
distinction, applied consistently everywhere, is the point of this project.

## The problem

Benchmarking LLM inference configurations is easy to do badly: run it once,
report the number, move on. Noise gets mistaken for improvement, quality
tradeoffs go unmeasured, and "GPU memory" readings on a CPU-only backend get
reported as if they meant something. This project is a toolkit for doing it
*rigorously* on a single, real, resource-constrained machine — the kind of
hardware most people actually have, not a multi-GPU research cluster.

## The solution

An end-to-end pipeline: hardware detection → backend abstraction
(llama.cpp today, vLLM scaffolded) → a config-driven baseline runner with
full provenance → quantization/batching/context-length/concurrency
experiment matrices → a rule-based diagnostic engine → a configuration
optimizer → output-quality evaluation with statistically-gated regression
detection → a reliability/fault-injection suite → a Streamlit dashboard and
an experiment-management API → containerized deployment. Every stage writes
real measured artifacts (JSONL/CSV/JSON/HTML), and every comparison states
its own variability and confirms-or-doesn't-confirm against noise before
calling anything an improvement.

## Architecture

```mermaid
flowchart TB
    subgraph Client["Entry points"]
        CLI["CLI (python -m inference_optimizer ...)"]
        DASH["Streamlit dashboard"]
        EXPAPI["Experiment management API :8100"]
    end

    subgraph Core["Core engine (src/inference_optimizer)"]
        HW["hardware: detect CPU/RAM/GPU/disk"]
        CFG["config: typed model/backend YAML"]
        BACK["backends: llama.cpp (working) / vLLM (hardware-gated scaffold)"]
        API["api: FastAPI serving layer (/health /generate /generate/stream /metrics)"]
    end

    subgraph Measurement["Measurement layer"]
        BASE["baseline: config-driven runner, full provenance"]
        PROF["profiler: CPU/RAM/GPU background sampler"]
        BENCH["benchmark: TTFT/TPOT/latency/throughput client"]
        QUANT["quantization: Q4_K_M vs Q8_0 matrix"]
        BATCH["batching: n_batch/n_ubatch matrix"]
        CTX["context_length: KV-cache / input-length matrix"]
        LOAD["loadtest: closed/open-loop concurrency sweeps"]
        SIM["simulator: realistic traffic-trace replay"]
        EVAL["evaluation: quality scoring + regression CIs"]
        REL["reliability: fault injection"]
    end

    subgraph Decision["Diagnosis & decision layer"]
        DIAG["diagnostics: 9 rule-based bottleneck checks"]
        OPT["optimizer: grid search + Pareto frontier + quality gate"]
        REG["regression: noise-aware confirm/inconclusive"]
        SUITE["experiment_suite: orchestrates baseline+sweep+eval per config"]
    end

    subgraph Ops["Ops"]
        MON["Prometheus + Grafana"]
        DOCKER["Docker Compose (api / dashboard / monitoring)"]
    end

    CLI --> BASE & QUANT & BATCH & CTX & LOAD & SIM & EVAL & REL & DIAG & OPT & SUITE
    DASH --> BASE
    DASH --> EXPAPI
    EXPAPI -- "spawns CLI subprocess per job" --> SUITE
    BASE --> BACK
    BASE --> PROF
    BENCH --> API --> BACK
    QUANT --> BASE
    BATCH --> BASE
    CTX --> BASE
    LOAD --> API
    SIM --> API
    SUITE --> BASE & LOAD & EVAL
    DIAG -. "reads past results/, never writes config" .-> BASE & QUANT & LOAD & CTX
    OPT -. "runs fresh measurements, never reuses diagnostics" .-> LOAD
    OPT --> EVAL
    REG --> BASE
    API --> MON
    DOCKER --> API & DASH & MON
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full module map and the
rationale behind each boundary (e.g. why diagnosis and optimization are
separate modules that never read each other's output).

## Features

| Area | What it does | Docs |
|---|---|---|
| Hardware detection | CPU/RAM/GPU/disk snapshot, re-checked live, never assumed stale | — (`hardware-info` CLI) |
| Serving API | FastAPI wrapper (`/health`, `/generate`, `/generate/stream`, `/metrics`), SSE streaming, no auth (dev-only, documented) | — |
| Baseline runner | Config-driven, warmup + repeats, full provenance (git commit, package versions, hardware) | [docs/baseline.md](docs/baseline.md) |
| Resource profiler | Background CPU/RAM/process/GPU sampling, never blocks requests | [docs/profiling.md](docs/profiling.md) |
| Quantization matrix | Isolated Q4_K_M vs Q8_0 comparison with explicit backend-confound detection | [docs/quantization.md](docs/quantization.md) |
| Batching / context-length matrices | Same isolated-comparison pattern for llama.cpp batching params and KV-cache/context length | [docs/batching.md](docs/batching.md), [docs/context_length.md](docs/context_length.md) |
| Load testing | Closed/open-loop concurrency sweeps; found and fixed a real backend concurrency-safety bug | [docs/load_testing.md](docs/load_testing.md) |
| Traffic simulator | Realistic mixed-category trace with bursts, replayed against multiple configs | [docs/simulator.md](docs/simulator.md) |
| Diagnostics | 9 deterministic bottleneck rules, confidence only with a second corroborating signal | [docs/diagnostics.md](docs/diagnostics.md) |
| Configuration optimizer | Grid search + Pareto frontier + optional quality gate, ranks only *measured* candidates | [docs/optimizer.md](docs/optimizer.md) |
| Quality evaluation | 20-example dataset, deterministic scoring, Wilson/normal CIs, explicit reliability-floor handling | [docs/evaluation.md](docs/evaluation.md) |
| Regression detection | Noise-aware confirm/inconclusive using repeat-to-repeat CV, not just a threshold | [docs/regression.md](docs/regression.md) |
| Reliability / fault injection | 10 fault scenarios against the real app in-process, bounded-queue admission mode | [docs/reliability.md](docs/reliability.md) |
| Monitoring | Real `prometheus_client` metrics, isolated registry per app instance, Grafana dashboard | [docs/monitoring.md](docs/monitoring.md) |
| Experiment management API | Nine endpoints, real child-process jobs, path-traversal-safe config loading | [docs/experiment_api.md](docs/experiment_api.md) |
| End-to-end experiment suite | Orchestrates baseline + sweep + eval per quantization choice, resumable | [docs/experiment_suite.md](docs/experiment_suite.md) |
| Dashboard | Streamlit UI over existing result files, no fabricated values, shows "N/A" for missing data | [docs/dashboard.md](docs/dashboard.md) |
| Containerization | Docker Compose for CPU control plane + dashboard + monitoring; GPU variant marked untested | [docs/deployment.md](docs/deployment.md) |

## Requirements

**Hardware** (the baseline this was built and verified against):

- Any x86_64 CPU with a handful of cores; the reference machine is 8
  physical / 16 logical cores. CPU-only inference works, just slower.
- Optional GPU: an NVIDIA GPU with CUDA for the `gpu` extra (vLLM/torch).
  Verified on this project only on an RTX 3050 Laptop (4096 MiB VRAM) — see
  limitations below for what that does and doesn't prove.
- ~1-2 GB free disk per GGUF checkpoint you download; more if you keep
  several precisions side by side (this repo's own `.cache/models/` is
  gitignored, never committed).

**Software**:

- Python 3.11+ (developed/tested on 3.12.0)
- A C/C++ toolchain is *not* required if you use the prebuilt
  `llama-cpp-python` wheel index below
- Optional: Docker 24+ for containerized serving/monitoring
- Optional: NVIDIA driver + CUDA for GPU paths (vLLM additionally requires
  Linux — native or WSL2 — it has no official Windows build)

## Quick start — CPU (works everywhere)

```bash
python -m venv .venv
.venv\Scripts\activate       # Windows
source .venv/bin/activate    # Linux/macOS

pip install -e ".[dev,serving]"
pip install llama-cpp-python --prefer-binary \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

# Download the model (Apache-2.0, ~491 MB)
mkdir -p .cache/models
curl -L -o .cache/models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf

python -m inference_optimizer hardware-info
python -m inference_optimizer generate "What is the capital of France?"
```

## Quick start — GPU

This project's only CUDA GPU path that actually runs is llama.cpp's own
GPU offload via `llama-cpp-python`'s CUDA wheel (not vLLM — see
limitations). Swap the CPU wheel above for the CUDA one:

```bash
pip install -e ".[dev,serving]"
pip install llama-cpp-python --prefer-binary \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121
```

Then set `n_gpu_layers` in the model config
(`configs/models/qwen2.5-0.5b-instruct.yaml`) to offload layers to VRAM.
**This exact path has not been run end-to-end and measured on this
project's dev machine this session** — the dev machine's own GPU has been
used only for device-wide memory/utilization *profiling* (Day 8), never
confirmed as the thing actually running generation; state your own
hardware/driver when reporting numbers from it. The vLLM backend
(`backend_type: vllm` in a model config) is a real scaffold but has never
run successfully in this environment at all (Windows, no confirmed CUDA
host) — see `backends/vllm_backend.py`'s hardware gate.

## Reproducing the baseline benchmark

```bash
python -m inference_optimizer baseline --config configs/baseline.yaml
```

Verifies backend readiness, warms up (2 runs), executes a fixed seeded
workload sample sequentially across 3 repeats, and writes raw observations
(JSONL) + aggregate metrics (JSON/CSV) with full provenance to
`results/baseline/`. See [docs/baseline.md](docs/baseline.md).

## Running quantization and concurrency experiments

**Quantization** (Q4_K_M vs Q8_0, same model/tokenizer/backend, isolated):

```bash
pip install -e ".[report]"   # matplotlib, for comparison plots
python -m inference_optimizer quantization-benchmark \
  --config configs/quantization_matrix.yaml --reports-dir reports/quantization
```

Writes `reports/quantization/comparison.csv`, bar-chart PNGs, and
`findings.md`. See [docs/quantization.md](docs/quantization.md).

**Concurrency / load testing** (against a running server):

```bash
python -m inference_optimizer serve --port 8742   # separate terminal

pip install -e ".[report]"
python -m inference_optimizer load-test \
  --config configs/load_test.yaml --base-url http://127.0.0.1:8742 \
  --reports-dir reports/load_test
```

Closed-loop concurrency sweeps + open-loop arrival-rate sweeps, with a
throughput-vs-p95-latency saturation finding. See
[docs/load_testing.md](docs/load_testing.md) — including the real
backend concurrency bug this exact command found and that this project
fixed (see the engineering article below).

**Full configuration search** (grid over quantization × batching × cache ×
context × concurrency, with an optional quality gate):

```bash
python -m inference_optimizer optimize --dry-run   # preview the grid first
python -m inference_optimizer optimize              # real run: starts a backend per candidate group
```

See [docs/optimizer.md](docs/optimizer.md).

## Dashboard

```bash
pip install -e ".[dashboard]"
python -m inference_optimizer dashboard
```

A Streamlit app reading only the result/report files every CLI command
above already writes — no separate experiment database. Sections: system
overview, experiment selector, KPIs, latency distribution, latency-vs-
throughput, quantization comparison, resource utilization, quality-vs-
performance, Pareto frontier, live experiments (via the experiment API),
and file exports. **No screenshots are included in this repo** — none were
captured as part of this write-up; run the command above and open
`http://localhost:8501` to see it live, or capture your own with
`streamlit run` and drop the PNGs into `docs/images/` if you want to extend
this README. Missing data renders as `N/A`, never a guessed value — see
[docs/dashboard.md](docs/dashboard.md).

## Performance results (measured values only)

All numbers below are from a real run on this machine
(2026-12-18; see [FINAL_BENCHMARK_REPORT.md](FINAL_BENCHMARK_REPORT.md) for
full methodology, raw artifacts, and the noise-confirmation analysis).
**Baseline** = GGUF Q8_0; **Optimized** = GGUF Q4_K_M. Same model
(Qwen2.5-0.5B-Instruct), tokenizer, backend (`llama-cpp-python==0.3.2`),
workload (6 sampled prompts, seed=0), 3 repeats, 2 warmups each, 0 failures
in 36/36 requests both sides.

| Metric | Q8_0 (baseline) | Q4_K_M (optimized) | Change | Statistically confirmed? |
|---|---|---|---|---|
| TTFT p50 | 1465.27 ms | 890.30 ms | -39.2% | No — within repeat-to-repeat noise at n=3 |
| TPOT p50 | 34.46 ms | 29.69 ms | -13.8% | No — below confirmation threshold |
| **Latency p95** | **9564.03 ms** | **6300.60 ms** | **-34.1%** | **Yes** |
| Throughput p50 | 12.57 tok/s | 15.83 tok/s | +25.9% | No — within noise at n=3 |
| Peak process RSS | 212.22 MB | 156.79 MB | -26.1% | Single-run reading, no repeat variance to test |
| Peak GPU memory | 482.80 MB | 482.80 MB | 0% | Not a real signal — this backend never uses the GPU; reading is device-wide/idle on both sides |
| Failure rate | 0.0% | 0.0% | — | — |

Output quality (Day 16/17 evaluation, 20 examples, deterministic): every
one of 5 task types came back `inconclusive`, not "no regression" — n=4
examples/task is below this project's own reliability floor of 5. No task
showed a confirmed quality degradation either.

**This is not cherry-picked.** All 3 repeats per config are included in
every number above; see `results/quantization/llama_cpp_q4_k_m/` and
`.../llama_cpp_q8_0/` for the raw per-repeat CSVs.

## Limitations, configuration tradeoffs, and reproducibility

- **Single-machine evidence.** Every number in this repo was measured on
  one specific laptop (AMD64, 8c/16t, RTX 3050 Laptop 4 GB, Windows 11).
  Nothing here is claimed to generalize to other hardware without
  re-running the same commands there.
- **GPU memory readings are device-wide, not per-process** (confirmed
  since Day 6/8) — on this CPU-only `llama-cpp` backend they're always the
  idle baseline, never a real signal. Don't read the "Peak GPU memory"
  column above as evidence either config uses the GPU.
- **vLLM has never run successfully in this environment.** It's a real,
  tested-as-far-as-it-can-go scaffold (hardware gate, config fields, a GPU
  Dockerfile) — not vaporware, but also not verified end-to-end here. If
  you have a Linux+CUDA host, that's the single highest-value thing to
  validate and report back on.
- **Quality evaluation is based on 20 examples (4/task)** — below this
  project's own stated reliability floor of 5/task. Every quality
  comparison in this repo is reported `inconclusive` for that reason, by
  design, not smoothed into a false "no regression."
- **3 repeats per benchmark config** is enough to flag noise but not
  always enough to confirm every metric past it — see the performance
  table above, where only p95 latency clears the 2×CV confirmation bar.
  More repeats, run and reported the same way, would strengthen the other
  three metrics' claims or disconfirm them.
- **A known streaming-header measurement gap** (Day 11): Starlette's
  `StreamingResponse` withholds headers until the first body chunk, so
  TTFT/latency measured during the API-level concurrency sweeps capture
  only the post-TTFT relay, not real generation time. Documented in
  [docs/batching.md](docs/batching.md) and
  [docs/experiment_suite.md](docs/experiment_suite.md) rather than silently
  patched (a retroactive fix would have changed multiple days' historical
  numbers without re-running them).
- **No experiment database** — state is one JSON file per run under
  `results/.../<run_id>/`. Fine for solo/small-team use on one machine;
  would need a real datastore for multi-user production use.
- **This project has not been deployed to production and makes no claim
  otherwise.** Containerization (Day 24) was built and the local Compose
  stack was health-checked on this machine; that is evidence it runs in
  Docker here, not evidence of a production deployment anywhere.

Full reproduction commands for every number in this README are given
inline above and in each linked `docs/*.md` file; `FINAL_BENCHMARK_REPORT.md`
gives the exact command, config file, and git commit used for the
headline comparison.

## Test strategy and CI

- **Unit tests** mock the backend/subprocess layer entirely (no GPU, no
  real model weights, no real llama.cpp/vLLM process) — `tests/unit/`.
- **Integration tests** exercise real CLI subcommands and, for a few
  opt-in cases (gated behind an environment variable), a real backend
  subprocess against the real downloaded GGUF file — `tests/integration/`.
- As of Day 25: `pytest tests/unit tests/integration -q` → 470 passed, 3
  pre-existing unrelated failures (`test_hardware_detector.py`'s
  GPU-detection assumptions), 2 skipped.
- **CI** (`.github/workflows/ci.yml`): runs on every push/PR to `main`, on
  GitHub-hosted `ubuntu-latest` — ruff, mypy, the full mocked test suite,
  and a mock-server CLI exit-code smoke check
  (`scripts/ci_regression_smoke.py`). No GPU, no real model download.
- **GPU benchmark workflow** (`.github/workflows/gpu-benchmark.yml`):
  `workflow_dispatch`-only, targets `runs-on: [self-hosted, gpu]`. No such
  runner is registered anywhere this project has run — it queues
  harmlessly and never executes on standard CI. It exists so a real
  self-hosted GPU runner could be wired in later without a workflow
  rewrite, not because one currently runs it.

```bash
python tasks.py lint     # ruff + mypy
python tasks.py test     # pytest with coverage
```

## Engineering write-up

For the reasoning behind the non-obvious decisions above (why diagnosis
and optimization are separate modules, why GGUF and vLLM quantizations are
never compared as equivalent, why a measurement gap was documented instead
of silently patched, and more), see
[docs/technical_article.md](docs/technical_article.md).

## Project layout

```
src/inference_optimizer/   application code (hardware, config, logging, backends, api,
                            benchmark, workload, baseline, report, profiler, quantization,
                            batching, context_length, diagnostics, optimizer, simulator,
                            evaluation, reliability, regression, dashboard, experiment_api,
                            experiment_suite, cli)
tests/unit/                 fast, mocked unit tests
tests/integration/           real-CLI tests, incl. opt-in model smoke tests
configs/                     YAML configs for every experiment matrix (models/ for model configs)
data/workloads/              versioned prompt dataset (JSONL) + manifest, version-controlled
docs/                        one design doc per module/day, plus this technical article
monitoring/                  Prometheus + Grafana provisioning
docker/                      Dockerfiles (CPU control plane, dashboard, untested GPU variant)
scripts/                     one-off operational scripts (CI smoke check, etc.)
results/                     persisted experiment output (gitignored — regenerate via the commands above)
reports/                     generated Markdown/HTML/plot reports (versioned, e.g. reports/week1/)
```

See [PROGRESS.md](PROGRESS.md) for the full day-by-day build log and
[ARCHITECTURE.md](ARCHITECTURE.md) for the module map and design rationale.

## License

MIT — see [LICENSE](LICENSE). Model weights (Qwen2.5-0.5B-Instruct,
Apache-2.0) are not redistributed in this repo; they're downloaded
separately per the quick-start commands above, under their own license.

Contributions welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).
