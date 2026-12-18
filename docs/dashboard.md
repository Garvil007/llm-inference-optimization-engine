# Day 22: Streamlit dashboard

## Running it

```
pip install -e ".[dashboard]"   # streamlit, plotly
python -m inference_optimizer dashboard [--port 8501]
```

This subprocess-launches `streamlit run src/inference_optimizer/dashboard/app.py`.
You can also run that `streamlit run` command directly.

## No experiment database

The brief says "read metrics from the existing experiment database and
result files." This project has no database -- checked: no SQLite file,
no DB client dependency anywhere in `pyproject.toml` or `src/`. The
dashboard reads only the result/report files each earlier day's CLI
command already writes under `results/` and `reports/`. That is stated
here explicitly, not assumed, and repeated in
`dashboard/__init__.py`'s docstring.

## Architecture: dashboard code kept separate from benchmarking logic

- `dashboard/discovery.py` -- scans a fixed registry of glob patterns
  against `results/`/`reports/` and returns `ExperimentRef` objects. No
  benchmarking logic.
- `dashboard/loaders.py` -- the only file that parses benchmarking-domain
  JSON/CSV shapes (`BaselineReport`, Day 14's `OptimizerReport`, Day 9's
  quantization CSV, etc.) directly, and returns typed dashboard view
  models (`dashboard/models.py`). Every loader is defensive: a missing
  file, missing field, or malformed JSON returns `None`/an empty
  list/`None` fields -- never raises, never fabricates a number.
- `dashboard/app.py` -- the Streamlit UI. Imports **only**
  `inference_optimizer.dashboard.*` and `inference_optimizer.hardware`
  (Day 2's read-only detector, for the system-overview panel) from this
  project's own code. It never imports `benchmark/`, `baseline/`,
  `optimizer/`, `backends/`, etc. directly, and never starts a backend or
  runs a benchmark -- it only renders what `loaders.py` already parsed.

## The 10 sections, and what data backs each

1. **System overview** -- `inference_optimizer.hardware.detect_hardware()`,
   called live (same function `hardware-info` uses). Re-run it, don't
   trust a stale page -- same caveat as CLAUDE.md's hardware section.
2. **Experiment selector** -- `discover_experiments()`'s registry:
   `results/baseline/*_report.json`, `reports/optimizer/optimizer_report.json`
   (+ `reports/week3/*validation_report*.json`),
   `reports/quantization/comparison.csv`, `results/load_test/*_report.json`,
   `reports/simulator/*_report.json` (+ `reports/week3/*simulator_report*.json`),
   `results/eval/eval_*_report.json`, `results/reliability/*_report.json`.
3. **KPIs** -- `RunView.kpis()`: mean across repeats of each
   `BenchmarkSummary`'s `throughput_tokens_per_second`/`ttft_ms`/`tpot_ms`
   p50 and `latency_ms` p95, for `baseline`/`quantization`-kind
   experiments only.
4. **Latency distribution** -- `RunView.latency_distribution()`: raw
   per-request `ttft_ms`/`latency_ms`/`tpot_ms` from the run's companion
   `*_observations.jsonl` (warmup/failed requests excluded). If that file
   is missing, shows "N/A -- no per-request observations file found" --
   never an empty, unexplained chart.
5. **Latency vs. throughput** -- combines Day 10's `load_test_report.json`
   (`closed_loop_results`/`open_loop_results`) and Day 15's
   `simulator_report.json` (`results[].summary`). Units are mixed
   (requests/s for the simulator's offered rate, tok/s for load-test) --
   deliberately labeled per-point rather than forced onto one fabricated
   common axis.
6. **Quantization comparison** -- Day 9's `reports/quantization/comparison.csv`
   verbatim (`format_family`/`confounded_by_backend` columns included, so
   a GGUF-vs-vLLM comparison is never shown as apples-to-apples).
7. **Resource utilization** -- `RunView.resource_samples()`: reads the CSV
   at the report's own `resource_profile.csv_path` (Day 8's profiler
   output) -- never a separately-guessed path. GPU series are device-wide
   (not process-level), labeled as such.
8. **Quality vs. performance** -- pairs each Day 16/17 eval report's
   `task_summaries[].mean_score` with a throughput number from the
   quantization comparison CSV for the matching label. A label with no
   quantization-CSV match plots at `x=None` (shown as a gap, not a
   fabricated x-value).
9. **Pareto frontier** -- Day 14/17's `optimizer_report.json`'s own
   `pareto_frontier` and `ranked_feasible` fields, read directly. The
   frontier is never recomputed in the dashboard -- recomputing it here
   with different code would risk silently disagreeing with the
   optimizer's own answer.
10. **Exports** -- direct `read_bytes()` downloads of already-existing
    files (`WEEK3_REPORT.md`, the optimizer/quantization/reliability
    reports, and the currently-selected experiment's raw file). Nothing is
    generated on the fly.

## Missing data and different hardware

- Empty `results/`/`reports/` trees: `discover_experiments()` returns `[]`;
  the selector shows a message naming the command to run first, not a
  traceback (verified in `tests/unit/test_dashboard_loaders.py`'s
  `test_empty_results_tree_returns_empty_list_not_error`).
- No GPU on the host: `HardwareReport.gpu.available=False` is already an
  existing, handled case in Day 2's model; the overview panel shows "not
  available" rather than a fabricated GPU name.
- A run with 0 repeats, a missing observations file, or a missing resource
  profile: each loader returns empty/`None` fields, rendered as "N/A" by
  `app.py`, never a 0 or a guessed number (see `tests/unit/test_dashboard_loaders.py`'s
  `TestLoadRun` missing-data cases).

## Testing

`tests/unit/test_dashboard_loaders.py`: 22 smoke tests, split into
real-data cases (validated against this machine's actual
`results/baseline/baseline_20261129T200130Z_report.json`,
`results/load_test/load_test_report.json`,
`reports/week3/simulator_report.json`,
`reports/quantization/comparison.csv`, a real eval report,
`reports/optimizer/optimizer_report.json`, and
`results/reliability/reliability_report.json` -- every one present and
exercised this session, zero skips) and missing/malformed-input cases
(`tmp_path`-based, confirming graceful `None`/`[]` returns). The Streamlit
app itself was smoke-tested by actually launching it
(`streamlit run ... --server.headless true`) and confirming an HTTP 200
from its root and `/_stcore/health` with no traceback in its log --
not just unit-tested at the loader layer.

## Known limitations

- `dashboard/discovery.py`'s registry is a fixed list of glob patterns,
  not a general-purpose index -- a future day's new result-file naming
  convention would need a new registry entry, same as `regression-check`'s
  (Day 20) compatibility dimensions are a fixed, not extensible-at-runtime,
  list.
- The latency-vs-throughput plot (section 5) mixes requests/s and tok/s
  across its two data sources rather than converting one to the other,
  because that conversion is not always well-defined (tok/s needs an
  output-token count the simulator's offered-rate metric doesn't carry).
  Stated as a labeling choice, not hidden.
- No authentication or multi-user support -- same "local/dev only" scope
  as Day 4's `serve` command.
