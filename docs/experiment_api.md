# Day 23: Experiment Management API

## Running it

```
python -m inference_optimizer experiment-api --port 8100
```

Separate service from `python -m inference_optimizer serve` (which serves
inference requests). This one manages benchmark experiments as subprocess
jobs; it never calls a model itself.

## Endpoints

| Method | Path | Brief item |
|---|---|---|
| GET | `/models` | Listing models |
| GET | `/backends` | Listing inference backends |
| GET | `/experiment-configs` | Listing experiment configurations |
| POST | `/experiments` | Starting a benchmark experiment |
| GET | `/experiments/{id}` | Retrieving experiment status |
| GET | `/experiments` | Listing historical experiments |
| GET | `/experiments/{id}/metrics` | Retrieving benchmark metrics |
| POST | `/experiments/compare` | Comparing compatible experiments |
| GET | `/recommended-config` | Retrieving recommended configurations |
| DELETE | `/experiments/{id}` | Cancelling a running experiment |

`regression` is not a startable `experiment_type` -- it compares two
already-completed baseline reports, not a config, so it doesn't fit the
"start an experiment" shape. The compare endpoint covers comparing any two
completed experiments instead.

## Process management

Every experiment is a real child OS process: `asyncio.create_subprocess_exec
(sys.executable, "-m", "inference_optimizer", <one of the nine existing
CLI subcommands>, "--config", <validated path>)`. No shell string is ever
built (`security.build_command` returns a fixed argv list), and
`config_path` is restricted to a real `.yaml` file inside this repo's
`configs/` directory (`security.resolve_config_path`, blocks `../`
traversal and absolute-path escapes). The brief explicitly rules out
running heavy GPU benchmarking as an in-process FastAPI background task;
this API's own process only awaits the child's exit, it never runs
benchmark/backend code itself.

## Bounded concurrency and GPU exclusivity

`ExperimentRunner` runs `max_concurrent_jobs` worker tasks (default 1,
matching this machine's single GPU) pulling from a bounded
`asyncio.Queue(maxsize=max_queue_size)`. Submission past that bound is
rejected with 429, never silently dropped.

Every experiment type that starts a backend defaults to `gpu_exclusive=
true` (see `security.py`'s per-type table; `reliability` is the one
exception -- it runs entirely in-process against a fault double, no real
backend). A shared `asyncio.Lock` serializes every `gpu_exclusive=true`
experiment regardless of `max_concurrent_jobs`, so two GPU-using
experiments can never run at the same instant unless a caller explicitly
passes `gpu_exclusive: false` on the request (the brief's "unless
intentionally configured" clause). `TestGpuExclusivity` in
`tests/unit/test_experiment_api.py` verifies this directly: two
`gpu_exclusive` jobs submitted together never both report `running`.

## Persistent experiment status

No experiment database exists in this project (Day 22 confirmed it). Status
persists the same way: one JSON file per experiment at
`results/experiments/<experiment_id>/status.json`, written atomically (tmp
file + `os.replace`). Readable across API process restarts without
re-deriving anything from a running subprocess.

## Metrics and comparison -- reuse, not reimplementation

`/experiments/{id}/metrics` reuses Day 22's `dashboard.loaders` (the one
module that already parses every benchmarking report schema) instead of
re-parsing JSON here. `/experiments/compare` reuses Day 20's real
`regression.compatibility.check_compatibility` (model/hardware/workload/
backend-version/sampling-config) for baseline/quantization-shaped reports;
other experiment types fall back to a weaker "same experiment_type" check,
stated explicitly in the response's `reason` field so a caller never
mistakes it for the stronger Day 20 check. `/recommended-config` reads Day
14/17's own `OptimizationRecommendation` from the latest optimizer report
unchanged -- never recomputed, for the same reason Day 22's Pareto section
never recomputes the frontier.

## Connecting the Streamlit dashboard

`dashboard/experiment_client.py` is a thin `httpx` wrapper the dashboard
uses -- it never imports `experiment_api`/benchmarking modules directly,
same HTTP-only boundary the brief asks for. `app.py`'s new "Live
experiments" section (after the Pareto section) lists configs, starts an
experiment, polls status, shows metrics, and cancels a running job, all
through that client. If the experiment API isn't running, the section
shows a warning instead of crashing the dashboard.

## Known limitations

- **Fixed-filename reports can be overwritten by a later run of the same
  type.** `load_test`/`batching`/`context_length`/`simulator`/`optimizer`/
  `reliability` each write to one fixed path per their own CLI design (no
  run-id in the filename -- that's a limitation of nine already-built CLI
  commands, not solved by this one day's task). `ExperimentRunner`'s report
  lookup picks the newest file matching that type's glob modified at or
  after the experiment started, which is correct under this scheduler's
  own GPU-exclusivity serialization of same-type experiments (the default
  configuration), but would be ambiguous if a caller deliberately disabled
  `gpu_exclusive` and ran two same-type experiments concurrently.
- **No log retrieval endpoint.** stderr is captured and stored (truncated
  to 4000 chars) only on failure, in `ExperimentRecord.error`. Full stdout/
  stderr streaming was out of this day's nine-endpoint scope.
- **Dashboard integration is read/write over plain HTTP, no auth** -- same
  scope boundary as `serve` and `dashboard` (local/dev use only).
- **`batching`/`context_length` metrics unavailable**: Day 22's dashboard
  loaders don't cover those report shapes, so `/metrics` reports them
  unavailable with that reason rather than guessing a parser.
