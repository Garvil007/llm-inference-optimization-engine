# Day 8: hardware-level resource profiling

A background sampling thread (`inference_optimizer.profiler`) that ticks CPU,
RAM, process memory, and (when an NVIDIA GPU is present) GPU utilization/
VRAM/power at a configurable interval, without blocking the inference
requests it runs alongside. Wired into the Day 6 baseline runner: every
`python -m inference_optimizer baseline` run now also writes a resource
profile tied to that run's `run_id`.

## What each piece does

- **Sampler** (`profiler/sampler.py`): one-tick read of every metric via
  psutil (system + process CPU/RAM) and pynvml (GPU). Every metric degrades
  to `None` **independently** on any read failure or missing
  driver/hardware -- a missing power reading never blanks out utilization or
  memory, and a missing GPU never blanks out CPU/RAM. `prime_cpu_percent()`
  must be called once before the first real sample; psutil's
  `cpu_percent(interval=None)` reports the delta since the *previous* call,
  so an unprimed first call is meaningless.
- **Background profiler** (`profiler/background.py`): `BackgroundProfiler`
  runs the sampler on a daemon thread at `interval_seconds` (configurable,
  default 0.5s) using `time.monotonic()` timestamps -- never wall-clock, so a
  system clock adjustment mid-run can't corrupt interval math. `start()`
  returns immediately; sampling happens entirely off the caller's thread, so
  it never blocks the asyncio event loop driving inference requests.
- **Overhead measurement** (`profiler/background.py::_summarize_overhead`):
  each sample's own collection time (`sample_duration_ms`) is tracked, and
  `OverheadSummary` reports the mean/max per-sample duration and the ratio of
  that duration to the configured interval. **This measures the profiler's
  own per-sample cost, not the slowdown it inflicts on inference latency** --
  isolating that would need a second, un-profiled run to compare against,
  which this project does not fabricate.
- **Storage** (`profiler/storage.py`): `write_csv()` always works (stdlib
  only). `write_parquet()` needs pyarrow (the `profiling` extra); it returns
  `None` and logs rather than raising when pyarrow isn't installed.
- **Plot** (`profiler/plot.py`): `build_resource_plot()` writes a standalone
  interactive Plotly HTML file (CPU%, memory, and GPU traces). GPU traces are
  omitted entirely -- not drawn as a flat zero line -- when no GPU was
  detected in the samples. Needs the `profiling` extra (plotly); the baseline
  runner catches `ImportError` and skips the plot rather than failing the run
  when it's missing.
- **Integration** (`baseline/runner.py`): `BaselineConfig.enable_profiling`
  (default `True`) and `.profiling_interval_seconds` (default `0.5`) control
  it. The profiler starts right after the backend's health check passes and
  stops after the last repeat, so it covers warmup + all repeats. Its
  artifacts (`baseline_<timestamp>_resource_samples.csv`/`.parquet`,
  `baseline_<timestamp>_resource_profile.html`) are written alongside the
  existing baseline outputs, and `BaselineReport.resource_profile` records
  their paths plus the overhead summary -- tying the profile to the same
  `run_metadata.run_id` as the rest of that run's data.

## Running it

Profiling is automatic with every baseline run:

```bash
pip install -e ".[profiling]"   # plotly + pyarrow; CSV works without this
python -m inference_optimizer baseline --config configs/baseline.yaml
```

Set `enable_profiling: false` in the baseline YAML config to disable it, or
`profiling_interval_seconds: <float>` to change the sampling rate.

## Real run on this machine

A real baseline run (`run_id e97d386c-24bd-4d9b-a444-ea8ff5450cf9`, 3 repeats,
6 prompts each, llama.cpp/Qwen2.5-0.5B-Instruct) produced 182 real samples
over ~91 seconds at the default 0.5s interval:

- **Overhead**: mean sample duration 33.8ms (6.75% of the 500ms interval),
  max 376.8ms (the first sample, which pays pynvml's one-time `nvmlInit()`
  cost).
- **Process CPU%**: 0.0-70.6% (this project's own Python process -- see the
  limitation below).
- **Process RSS**: 79.3-120.2 MB.
- **GPU (device-wide)**: detected and sampled throughout (RTX 3050 Laptop,
  4096 MB VRAM); utilization and ~500 MB used were observed even though this
  backend is CPU-only, confirming the same "device-wide, not
  process-attributed" caveat already documented in docs/baseline.md -- this
  GPU activity is not attributable to this CPU-only inference run.

## Measurement limitations (read before trusting a number)

1. **Process-specific metrics measure the orchestrator process, not the
   llama.cpp inference engine.** `backends/llama_cpp_backend.py` starts
   `llama_cpp.server` as a **separate subprocess**
   (`llama_cpp_backend_starting command=... -m llama_cpp.server`). The
   profiler's `process_cpu_percent`/`process_rss_mb` sample
   `psutil.Process()` -- i.e. this CLI's own Python process -- not that
   subprocess. **No CPU or process-memory bottleneck claim about the model
   itself can be made from `process_*` fields for the llama.cpp backend; only
   `system_cpu_percent`/`system_ram_used_mb` (whole-machine) and the GPU
   fields (whole-device) reflect activity outside the orchestrator.** This is
   a real, confirmed limitation of this day's implementation, not a
   hypothetical one -- Week 2 profiling work should attach to the backend's
   actual subprocess PID (llama.cpp exposes its PID via the subprocess
   handle) if per-process inference-engine metrics are needed.
2. **GPU metrics are device-wide, never process-attributed** (same caveat as
   docs/baseline.md's pynvml note) -- any GPU utilization/memory/power seen
   during a CPU-only backend run reflects whatever else is using the GPU on
   this machine, not this run.
3. **Overhead measures the profiler's own per-sample cost, not inference
   slowdown.** No side-by-side profiled-vs-unprofiled comparison exists; see
   the overhead note above.
4. **A single machine, single run.** As with Day 6/7, these numbers describe
   this dev laptop at one point in time, nothing more general.
5. **No optimizations were implemented or attempted this day** -- Day 8 is
   observation-only, per the brief ("Do not implement optimizations yet").
