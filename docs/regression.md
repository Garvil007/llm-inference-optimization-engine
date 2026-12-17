# Day 20: Performance regression detection

`python -m inference_optimizer regression-check --baseline-report <path> --candidate-report <path>`
compares two already-completed Day 6 baseline runs
(`baseline_*_report.json`, as written by `python -m inference_optimizer
baseline`) for compatibility and performance regressions.

## Immutable run identifiers

`RunMetadata.run_id` (`baseline/metadata.py`) is a `uuid4` minted once, at
the start of a baseline run, and never mutated afterward -- it is already
the immutable identifier this system needs. No new ID scheme was built;
every regression report simply cites `baseline_run_id`/`candidate_run_id`
from the two input reports' own `run_metadata.run_id`.

## Compatibility checks

A regression check refuses to compare two incompatible runs
(`RegressionReport.status = "incompatible"`, no metric comparisons
computed, CLI exits 3). Five dimensions are checked
(`regression/compatibility.py`):

| Dimension | What's compared |
|---|---|
| model | name, revision, quantization |
| hardware | OS, CPU architecture, GPU presence/model |
| workload | the exact set of `workload_record_ids` benchmarked |
| backend_version | `backend_type` + installed `llama-cpp-python` version |
| sampling_config | temperature, top_p, max_tokens |

A throughput drop between two runs on different models, or with a GPU vs.
CPU-only, is not a regression -- it's an apples-to-oranges comparison, and
reporting a percent change for it would claim meaning the numbers don't
have.

## Metric comparison

Four metrics (`regression/comparator.py`), per brief item 5:

| Metric | Central tendency | Improvement direction |
|---|---|---|
| `throughput_tokens_per_second` | p50 across repeats | higher |
| `ttft_ms` | p50 across repeats | lower |
| `tpot_ms` | p50 across repeats | lower |
| `latency_ms_p95` | **p95** across repeats | lower |

Throughput/TTFT/TPOT compare each run's p50 (matching `report/
variability.py`'s existing convention); latency specifically compares p95,
per the brief. Each report both the absolute change (candidate - baseline,
native unit) and the percent change.

## Statistically supported regression vs. ordinary benchmark noise

This is the part of the brief worth spelling out carefully, because it's
easy to get backwards.

A single baseline run and a single candidate run, each one number, can
differ for two reasons that look identical in the data: the code actually
got slower, or this machine's CPU scheduler/thermal state/background load
happened to vary between the two runs. **A percent-change threshold alone
cannot tell these apart.** That's why `BaselineConfig.repeats` already
exists (Day 6) and why `report/variability.py` already computes a
repeat-to-repeat coefficient of variation (CV = stddev / mean across a
run's own repeats) -- this system reuses both unchanged.

The verdict logic (`regression/comparator.py::_compare_metric`):

1. `exceeds_threshold`: does the percent change cross the configured
   threshold (`configs/regression.yaml`) in the worsening direction? This
   alone proves nothing about noise.
2. `regression_confirmed`: **only** true when `exceeds_threshold` is true
   **and** the baseline has at least `min_baseline_repeats_for_confirmation`
   repeats (default 2 -- variability needs >= 2 points by definition)
   **and** the percent change exceeds `noise_multiplier` (default 2.0)
   times the baseline's own measured CV, expressed as a percent. In other
   words: the observed change has to be meaningfully bigger than the
   baseline's own run-to-run wobble, not just bigger than an arbitrary
   threshold.
3. `inconclusive`: true when `exceeds_threshold` is true but
   `regression_confirmed` is false -- a candidate that looks worse, but
   that this baseline's own repeat data can't rule in or rule out as real.
   This happens either because the baseline has too few repeats to compute
   a CV at all, or because the change, while past the threshold, is still
   within (or close to) the baseline's own measured noise band.

`RegressionReport.status` rolls these up: `incompatible` (can't compare),
`regression_confirmed` (at least one metric confirmed), `inconclusive` (no
confirmed regression, but at least one inconclusive metric), or
`no_regression` (every metric within its threshold).

**What this does not do**: it is not a formal statistical hypothesis test
(no p-value, no confidence interval on the difference of two run means --
the project's own repeat counts, typically 2-4, are too small for that to
be reliable). The CV-multiple check is a pragmatic noise filter, not a
significance test. A `regression_confirmed` verdict means "this change is
several times bigger than what this baseline's own repeats wobbled by,"
not "p < 0.05."

## Configurable thresholds

`configs/regression.yaml` (`regression/config.py::RegressionThresholds`):
`throughput_decrease_pct`, `ttft_increase_pct`, `tpot_increase_pct`,
`latency_p95_increase_pct` (all default percentages), plus
`noise_multiplier` and `min_baseline_repeats_for_confirmation` controlling
the noise filter above.

## Reports and exit codes

`regression-check` writes `regression_report.json` (the full
`RegressionReport` model, unmodified) and `regression_report.md`
(human-readable table + an "Inconclusive metrics" section when applicable)
to `--output-dir` (default `reports/regression`). Exit codes:

- `0`: compatible, `no_regression` or every metric within threshold.
- `1`: config/report file error (can't load either input).
- `2`: `regression_confirmed` -- at least one metric is a confirmed
  regression. This is the brief's required "nonzero exit for a confirmed
  regression."
- `3`: `incompatible` -- the two runs can't be meaningfully compared.

## CI

`.github/workflows/ci.yml` runs on every push/PR to `main`, on
GitHub-hosted `ubuntu-latest` runners: `ruff`, `mypy`, the full
`tests/unit`+`tests/integration` suite (every test uses a mocked backend --
`FakeBackend`/`FaultInjectingBackend`/`httpx.ASGITransport`, never a real
model or GPU), and `scripts/ci_regression_smoke.py` -- a lightweight
mock-server validation that hand-builds two synthetic `BaselineReport` JSON
files (no inference run) and drives the actual packaged
`regression-check` CLI as a subprocess, asserting its exit code for both a
no-regression and a confirmed-regression candidate. This exercises the real
entrypoint/argument-parsing/exit-code contract, not just the library
functions `tests/unit/test_regression.py` already covers.

No GPU-dependent or real-model step runs in this workflow, per the brief's
"do not run expensive real GPU benchmarks on standard CI runners."

`.github/workflows/gpu-benchmark.yml` is `workflow_dispatch`-only (manual
trigger, never on push/PR/schedule) and targets `runs-on: [self-hosted,
gpu]`. This repository has no such runner registered right now -- if
triggered, the job will queue indefinitely rather than silently falling
back to a hosted runner, so it costs nothing today. When a real
CUDA-confirmed self-hosted GPU runner exists, triggering it runs a real
`python -m inference_optimizer baseline` (installing the `serving`
extra -- real llama.cpp/vLLM backend, no mocks) and an optional
`regression-check` against a supplied reference report, uploading both as
build artifacts.

## Known limitations

- The CV-multiple noise filter is a heuristic, not a formal significance
  test -- see the caveat above. It was designed to be honest about what it
  can and can't rule out, not to approximate a t-test.
- Compatibility checks on `backend_version` only check `llama-cpp-python`'s
  installed version -- `vllm` is not checked because no confirmed-working
  CUDA host has ever produced a comparable `BaselineReport` on this project
  (see CLAUDE.md Day 3/9); add it to `_BACKEND_VERSION_PACKAGES` in
  `compatibility.py` if that changes.
- `min_baseline_repeats_for_confirmation` only looks at the *baseline*'s
  repeat count/variability, never the candidate's -- a candidate run with
  wildly varying repeats and only 1 of them actually "regressed" would
  still report based on its own median, same as every other Day 6-20
  module's central-tendency convention.
- This module was validated against hand-built synthetic `BaselineReport`
  fixtures (`tests/unit/test_regression.py`,
  `scripts/ci_regression_smoke.py`) this session, not against two real
  baseline runs on this machine -- no second real baseline run with a
  deliberately-introduced slowdown was executed to confirm the end-to-end
  CLI against genuine data. The underlying data format and comparison math
  are identical either way (same `BaselineReport` schema the CLI already
  reads/writes), but this is stated plainly rather than assumed.
