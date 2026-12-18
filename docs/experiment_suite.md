# Day 25: end-to-end automated benchmark experiment suite

```
python -m inference_optimizer experiment run --config configs/full_experiment.yaml
python -m inference_optimizer experiment run --config configs/full_experiment_smoke.yaml
python -m inference_optimizer experiment run --config <path> --dry-run
python -m inference_optimizer experiment run --config <path> --resume
```

## What it is

A thin orchestrator over already-built, already-tested day modules -- it
adds no new benchmarking logic of its own. Per `quantization_choices`
entry it runs:

1. **Readiness + config validation** (`experiment_suite/readiness.py`):
   real `detect_hardware()`, and a real attempt to load every referenced
   model config / workload / eval dataset path and (for llama.cpp) confirm
   the GGUF checkpoint file actually exists on disk. A blocking issue stops
   the whole run before anything starts; `backend_type=vllm` is flagged as
   a warning (this project's vLLM path has never run successfully here --
   CLAUDE.md Day 3/9 -- expect "unavailable", not a crash).
2. **Baseline** (Day 6's `baseline.runner.run_baseline`, unchanged): drives
   the backend directly, warmup, fixed-workload repeats, Day 8 profiling,
   raw JSONL + aggregate JSON/CSV persisted under
   `results/experiment_suite/<run_id>/baseline/<choice_id>/`.
3. **Concurrency sweep** (`experiment_suite/sweep.py`, new this day but
   reusing Day 14's own backend-start -> in-process ASGI app -> Day 10
   `run_closed_loop` pattern verbatim): one closed-loop run per configured
   concurrency level, through the real Day 4 FastAPI app over
   `httpx.ASGITransport` -- no real network hop, no separately-running
   `serve` process needed, same reasoning Day 14/15 already documented.
   Written to `.../sweep/<choice_id>_sweep.json`.
4. **Quality eval** (Day 16's `evaluation.runner.run_evaluation`,
   unchanged, optional via `run_quality_eval`): scores this choice against
   `eval_dataset_path`; when `eval_reference_choice_id` is set, also runs
   Day 16's reference-vs-candidate regression comparison against every
   other completed choice.
5. **Recommendation + report** (`experiment_suite/report.py`): ranks
   completed choices by mean successful throughput from the concurrency
   sweep (falling back to the baseline's own throughput when
   `run_concurrency_sweep` is disabled or a sweep was unavailable --
   `metrics_source` in the report says which), among those satisfying
   `max_p95_latency_ms`/`max_failure_rate`. "Best observed ... within this
   tested search space," never a claim of global optimality, same framing
   Day 14's optimizer established. When nothing is feasible, every
   violated constraint is named. Writes `suite_report.json` and
   `suite_report.md` under `results/experiment_suite/<run_id>/`.

A choice's `worst_p95_latency_ms` measured through the in-process ASGI
sweep inherits the same header-withholding gap Day 11 documented for
`StreamingResponse`-based measurement (near-instant, not real generation
time) -- treat it as a lower bound, not a true end-to-end figure; the
baseline stage's own TTFT/latency figures (driving the backend directly,
no HTTP relay) are not affected.

## Failure recovery and resumption (brief item 12)

Each quantization choice runs inside its own `try`/`except`. A real
exception (backend startup failure, unhealthy backend, a workload/dataset
problem) marks only that choice `"failed"` with the real error message and
the suite moves on to the next choice -- one bad config never aborts the
whole run. `--resume` reloads the run's `state.json` (keyed by
`run_id`, which must be set explicitly in the config to survive a
restart -- an unset `run_id` mints a fresh uuid4 every invocation, by
design, so an accidental re-run never silently merges into an unrelated
prior one) and skips any choice already `"completed"`. A `"failed"` choice
is retried on `--resume` (not skipped), so fixing the underlying problem
and resuming picks it back up.

## Clean shutdown (brief item 11)

Every stage function (`run_baseline`, `run_concurrency_sweep`,
`run_evaluation`) starts and stops its own backend in its own
`try`/`finally` -- this orchestrator launches no process of its own
outside those calls. There is nothing left running once a choice's stages
return, success or failure; verified by this day's own test suite
(`tests/unit/test_experiment_suite.py`), not just asserted.

## Dry-run mode (brief item: "dry-run mode")

`--dry-run` runs the real readiness check and prints the per-choice stage
plan -- no backend started, no benchmark executed. Exits non-zero if
readiness fails, so a config can be validated in CI before spending any
real compute.

## The smoke test (brief: "small smoke-test configuration")

`configs/full_experiment_smoke.yaml`: one quantization choice, 2 workload
samples, 1 warmup, 1 baseline repeat, a 2-level concurrency sweep with
1-2 second windows, no quality eval. Actually run this session on this
machine -- completed in a few seconds, recommended its only choice. See
"Integration problems found and fixed" below.

`configs/full_experiment.yaml` is the "full" campaign config (both real
quantization choices, a 6-level sweep, quality eval with a regression
comparison) referenced verbatim by the brief's example command. **Not run
automatically this session** -- validated via `--dry-run` only, per the
brief's "Do not perform the full expensive benchmark suite automatically
unless resources permit." Running it for real is a deliberate, separate
decision (2 backend starts, a 6-level sweep each, a 20-example quality
eval, on this CPU-only 4GB-VRAM laptop).

## Integration problems found and fixed while running the smoke test

- **`ExperimentSuiteConfig` E501/unused-import lint issues** across the new
  package and `cli/main.py` -- fixed before the first real run (see ruff
  output in PROGRESS.md's Day 25 entry).
- **No recommendation possible when `run_concurrency_sweep=False`**: the
  recommendation stage originally only looked at concurrency-sweep
  throughput, so a config that disabled the sweep (or whose sweep failed)
  left every completed choice unranked even though it had real baseline
  measurements. Found by a unit test
  (`test_one_choice_failure_does_not_abort_the_suite`, run with the sweep
  disabled to isolate one `backend_factory` call per choice) before it
  could surface in a real run. Fixed in `report.py`: falls back to the
  baseline's own mean throughput/worst p95/worst failure rate when sweep
  metrics are unavailable, and records which source (`metrics_source`) was
  actually used in both the JSON and Markdown report -- never silently
  conflating the two.
- **`backend_factory`/`token_counter` were not injectable into the suite's
  own stages** (only `run_baseline`/`run_evaluation` supported it
  natively): added `backend_factory`/`token_counter` parameters to
  `run_concurrency_sweep`, `_run_choice`, and `run_suite`, threaded through
  to every stage call, so the suite's own orchestration, resume, and
  failure-recovery logic can be unit-tested against a fake backend with no
  real subprocess, model file, or network call -- same convention every
  other day's `backend_factory` already established.
- The real smoke-test run against the actual GGUF checkpoint completed
  cleanly on the first attempt once the above were fixed: readiness OK,
  baseline completed (2 samples, 1 warmup, 1 repeat), concurrency sweep
  completed (levels 1 and 2), recommendation
  `q4_k_m_smoke` at ~5.5-6.0 req/s (varies slightly run to run -- a real
  measurement, not a fixed number), report written. A `--resume` rerun
  against the same `run_id` confirmed in ~2.5 seconds that the completed
  choice was skipped (no new backend start) rather than re-measured.

## Config schema

See `ExperimentSuiteConfig` (`src/inference_optimizer/experiment_suite/config.py`)
for every field; `configs/full_experiment_smoke.yaml` and
`configs/full_experiment.yaml` are worked examples.
