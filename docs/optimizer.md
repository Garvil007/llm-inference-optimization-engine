# Day 14: automated inference configuration optimizer

`python -m inference_optimizer optimize [--config PATH] [--output PATH] [--dry-run]`

A rule-based grid-search optimizer that selects an inference configuration
from **real measurements**, not estimates. It does not diagnose *why* a
configuration is slow (that is Day 13's `diagnose` command, see
[diagnostics.md](diagnostics.md)) -- it only measures candidates and picks
among the ones actually tested.

## Search space

Four independent choice dimensions, crossed with a list of concurrency
levels (`src/inference_optimizer/optimizer/models.py`):

| Dimension | What it varies | Backed by |
|---|---|---|
| `quantization_choices` | model config path + backend_type + precision label | Day 9's quantization matrix idea, reused as a choice list |
| `batching_choices` | `llama_cpp_batching`/`vllm_batching` knobs | Day 11's batching config |
| `cache_choices` | `llama_cpp_cache` knobs | Day 12's KV-cache config |
| `context_choices` | `input_length_target` (sampled from the Day 5 workload dataset) + `output_target_tokens` | Day 12's context-length targets |
| `concurrency_levels` | concurrency for the closed-loop measurement | Day 10's closed-loop engine |

`search_space.py` builds the cartesian product, applies compatibility
rejection (below), and raises `ConfigurationError` if the surviving candidate
count exceeds `max_combinations` (default 24) -- the grid is never silently
truncated to fit; it must be narrowed explicitly or the cap raised.

## Automatic rejection of incompatible configurations

`compatibility.py` rejects, before any backend is started:
- `llama_cpp_batching`/`llama_cpp_cache` paired with `backend_type=vllm`
- `vllm_batching` paired with `backend_type=llama-cpp`
- `concurrency < 1`

Each rejection is recorded with its reason in `OptimizerReport.rejections`
and shown by `--dry-run` and the real run alike.

## Measurement

`runner.py` groups candidates by `(quantization, batching, cache)` -- the
three dimensions that require a backend restart -- and starts each backend
group exactly once, reusing it across every `(context, concurrency)`
candidate in that group. For each candidate, `config.repeats` independent
Day 10 closed-loop runs are executed against the real Day 4 API (ASGI
in-process, same pattern as Day 11/12), each wrapped in a fresh
`BackgroundProfiler` (Day 8) for peak process RSS / GPU memory.

A backend that fails to start marks every candidate in its group
`unavailable` with the real exception message. A candidate whose
`input_length_target` has no matching workload record is marked
`unavailable` individually, without affecting its group-mates.

## Primary objective: successful output tokens/sec

Each successful `RequestOutcome` already carries
`output_tokens_per_second = token_count / (latency_ms / 1000)` (see
`loadtest/request.py`), so `token_count` is recovered exactly as
`output_tokens_per_second * latency_ms / 1000` -- never estimated.
`objective.py::successful_output_tokens_per_second` sums recovered token
counts over the steady phase and divides by `steady_seconds`, giving a
real system-wide throughput number per run. `aggregate_repeats` takes the
mean across a candidate's repeats (and the max of each repeat's peak
memory, the mean of p95 latency and failure rate).

## Constraints

`OptimizerConstraints`: `max_p95_latency_ms`, `max_peak_process_rss_mb`,
`max_peak_gpu_memory_mb`, `max_failure_rate`. Any limit left `null` is not
enforced. `objective.py::evaluate_constraints` never treats high
utilization alone as a pass/fail signal -- it only compares the measured
aggregate against the configured limits.

## Ranking, Pareto frontier, recommendation

`analysis.py`:
- `rank_candidates`: among candidates that satisfied every constraint,
  sorts descending by mean successful output tokens/sec.
- `compute_pareto_frontier`: the non-dominated set over (maximize
  throughput, minimize p95 latency, minimize peak memory) across **every**
  completed candidate, feasible or not -- shows the tradeoffs actually
  observed in the tested space.
- `build_recommendation`: the top-ranked feasible candidate's exact config
  + its repeats' `run_id`s, with a rationale that explicitly says "best
  observed ... within this tested search space only -- never claimed
  optimal beyond it" (Day 14's "do not call a configuration optimal unless
  it is optimal within the tested search space" rule). When nothing is
  feasible, `no_feasible_explanation` names every violated constraint and
  by how much, per candidate -- never left blank.

## Dry-run mode

`--dry-run` builds the search space (including rejections and the
`max_combinations` check) and prints the candidate matrix with an
**estimated measured-time workload** (`repeats * (warmup + steady +
cooldown)` per candidate) -- it starts no backend and claims no benchmark
result. Example (`configs/optimizer_search.yaml`'s real search space):

```
DRY RUN: no backend started, no benchmark executed.
8 candidate(s), 0 rejected, 2 repeat(s) each.
  q4_k_m__batch_default__cache_off__ctx_128__c1: ... (~10.0s measured, excludes backend startup time)
  ...
Estimated total measured time: 80.0s (excludes backend startup).
```

## Real run on this machine

`python -m inference_optimizer optimize` against
`configs/optimizer_search.yaml` (2 quantization x 2 batching x 1 cache x 1
context x 2 concurrency = 8 candidates, grouped into 4 backend starts,
`repeats=2`) completed all 8 candidates on this CPU-only 0.5B deployment:

- All 8 candidates completed (no backend-start failures, no
  workload-sampling misses).
- All 8 satisfied the configured constraints (`max_p95_latency_ms=8000`,
  `max_failure_rate=0.1`) -- unsurprising given this tiny,
  `output_target_tokens=16` workload on a healthy backend.
- Recommended: `q4_k_m__batch_default__cache_off__ctx_128__c2`
  (Q4_K_M, default batching, cache off, concurrency 2) at **32.0 successful
  output tokens/sec**, the highest among the 8 measured candidates.
- Pareto frontier: 3 of the 8 candidates (the rest were dominated on every
  axis by one of those 3).
- Full report: `reports/optimizer/optimizer_report.json`.

**Scope caveat** (also embedded in every `OptimizerReport` as
`search_scope_caveat`): this result is specific to this hardware, this
0.5B model family, and the 8 configurations actually tested -- it is not a
claim that Q4_K_M/default-batching/concurrency-2 is optimal in any general
sense, only that it was the best of what was measured here.

**Known limitation carried over from Day 10/11/12's measurement layer**:
`latency_ms` (and therefore the p95 figures above) is measured by
`loadtest/request.py` around the SSE body, same pattern as every prior
day's load-testing/batching/context-length numbers -- on this fast, tiny
(`max_tokens<=16`) workload the per-request latencies observed were a
fraction of a millisecond, consistent with (not contradicting) the
already-documented Day 11 finding that `StreamingResponse` withholds
headers until the first body chunk, so these numbers measure mostly
post-TTFT relay time, not full generation latency. This is not a new bug
introduced here; the optimizer reuses Day 10's closed-loop engine
unmodified and reports whatever it measures.

## Tests

- `tests/unit/test_optimizer_compatibility.py` (5 tests): every
  compatibility rule and its compatible counterpart.
- `tests/unit/test_optimizer_search_space.py` (4 tests): grid size,
  concurrency rejection, incompatible-combo rejection,
  `max_combinations` overflow raising `ConfigurationError`.
- `tests/unit/test_optimizer_objective.py` (7 tests): exact token-count
  recovery, steady-phase/failure exclusion, zero-duration guard,
  repeat aggregation (mean/max), constraint satisfaction/violation/
  no-limits cases.
- `tests/unit/test_optimizer_analysis.py` (5 tests): ranking order,
  Pareto-dominance exclusion, recommendation with run IDs, and both
  no-feasible-candidate explanation paths.
- `tests/integration/test_optimizer_engine.py` (3 tests): full
  `run_optimizer` path against a fake backend -- satisfiable constraints
  produce a recommendation with the right run IDs; an unsatisfiable
  latency constraint produces an explanation naming it; a backend startup
  crash marks the group `unavailable` with the real exception message,
  never fabricated.

All 24 optimizer tests pass; `ruff check` and `mypy src` are clean.

## Day 17: quality-aware optimization

`python -m inference_optimizer optimize` now also runs an optional output-
quality gate, layered onto everything above without changing it: the same
grid search, the same measurement, the same throughput objective. Enable it
with a `quality:` section in the search config (see
`configs/optimizer_search.yaml`).

### Why quality is evaluated once per quantization choice, not once per candidate

Quality -- correctness of the model's output -- depends only on the model
weights, the backend, the evaluation dataset version, and the generation
settings (temperature/top_p/seed/max_tokens). It does not depend on
batching, KV-cache, context-length target, or concurrency: those change
*how fast* a request completes, never *what* the model would have said for
a fixed prompt and fixed sampling settings. So `quality.py::run_quality_gate`
runs Day 16's evaluation exactly once per distinct `quantization_choices`
entry and reuses the result for every `OptimizerCandidateSpec` built from
that choice -- 8 candidates in the real search below shared just 2 quality
evaluations, not 8.

### Caching by immutable identifier

`quality_cache_key()` hashes exactly the inputs quality depends on --
`model_config_path`, `backend_type`, `dataset_version`, `temperature`,
`top_p`, `seed`, `max_tokens`, `coding_timeout_seconds` -- into a sha256
hex key, and the resulting `EvalRunReport` is cached at
`<cache_dir>/<key>.json`. A later optimizer run (or a second quantization
choice that happens to reuse the same model/dataset/settings) reads the
cached report and skips starting a backend entirely. A corrupted or
unreadable cache file is logged and recomputed, never allowed to crash the
run or silently substitute a stale result for a different configuration.

### Constraints: minimum score and maximum degradation

Two independent checks, both run per quantization choice
(`quality.py::evaluate_quality_constraints`):

1. **`min_quality_score`** (dict, task_type -> minimum accuracy/mean_score):
   a task_type configured here but absent from the evaluation report (no
   scorable examples, or its metric dependency missing, e.g. `rouge-score`
   not installed) is a `missing_quality_data` violation -- **never** treated
   as passing by default.
2. **`max_quality_degradation`**: for every non-reference quantization
   choice, reuses Day 16's `comparison.py::compare_runs` against the
   reference quantization's `EvalRunReport`, passing this value as
   `compare_runs`'s `threshold`. Any task whose verdict comes back
   `"regression"` is a `regression_vs_reference` violation. An
   `"inconclusive"` verdict (not enough samples to tell) does **not** count
   as a violation, but it also does not count as proof of equivalence --
   see the caveats `compare_runs` already attaches, unchanged.

If the **reference** quantization itself has no completed quality
evaluation (backend failed to start, etc.), every *other* quantization
choice is rejected too, with a `missing_quality_data` violation naming the
reference -- there is no basis to rule out a regression without a working
reference, so nothing downstream of a broken reference is ever silently
passed.

### Automatic exclusion

`engine.py::run_optimizer` merges each candidate's quantization choice's
`QualityConstraintCheck` into its existing performance `ConstraintCheck`:
`satisfied = performance_satisfied and quality_satisfied`. A quality-failing
quantization choice therefore excludes every candidate built from it from
`ranked_feasible` and the recommendation automatically, through the exact
same mechanism Day 14 already used for latency/memory/failure-rate limits
-- no separate "quality pass" step a candidate could slip through unchecked.

### Why quality metrics are not combined into one score

Exact-match accuracy (qa, math_reasoning), JSON-match accuracy
(structured_extraction), test-pass rate (coding), and ROUGE-L F1
(summarization) are different scales measuring different things. Averaging
or weighting them into one "quality score" would let a strong ROUGE-L
number mask a broken JSON extractor, or vice versa -- a fabricated
precision this project's CLAUDE.md explicitly forbids. So:

- `min_quality_score` and the regression check are evaluated **per
  task_type**, independently.
- Ranking (`rank_candidates`) uses quality only as a pass/fail gate on
  membership in the feasible set -- there is no single quality number to
  sort by, so quality does not become a second sort key layered on top of
  throughput.
- The Pareto frontier (`compute_pareto_frontier`) adds a fourth dominance
  axis, `quality_violation_count` -- a plain integer *count* of violated
  quality constraints, which is a legitimate number to minimize (unlike a
  weighted score), defaulting to 0 for every candidate when no quality gate
  is configured so the frontier reproduces Day 14's three-axis version
  exactly.
- `QualityConstraintCheck.non_combinable_note` states this explicitly in
  every report, CLI output, and chart annotation -- it is never left
  implicit.

### Comparison chart

`plots.py::generate_quality_vs_throughput_plot` renders one bar per
quantization choice (its best observed throughput across all candidates
built from it), colored green/pass or red/fail by that quantization's
quality-gate outcome, annotated with its violation count --
`reports/optimizer/quality_vs_throughput.png`.

### Real run on this machine

`configs/optimizer_search.yaml`'s existing 8-candidate search (q4_k_m vs.
q8_0, 2 batching x 1 cache x 1 context x 2 concurrency) with `quality:`
added (dataset `data/eval/eval_v1.jsonl`, reference `q8_0`,
`min_quality_score` 0.5 on qa/math_reasoning/structured_extraction/coding,
`max_quality_degradation=0.10`):

- The quality gate ran exactly **2** real evaluations (one per quantization
  choice, not one per candidate), reproducing Day 16's measured scores
  exactly (same deterministic settings, same dataset): both precisions
  scored `qa=0.75`, `math_reasoning=coding=structured_extraction=1.0`;
  summarization mean ROUGE-L F1 was `q4_k_m=0.488` vs. `q8_0=0.406`.
- Both quantization choices' quality gates reported `satisfied=True`: every
  `min_quality_score` threshold was cleared, and the summarization
  difference did not trigger `compare_runs`'s regression rule (point-
  estimate drop below threshold, confidence intervals overlapping).
- All 8 performance candidates still completed and were feasible. The
  recommendation remained **`q4_k_m__batch_default__cache_off__ctx_128__c2`**
  at **32.0 successful output tokens/sec** -- unchanged from the Day 14
  result, now with an explicit statement that this configuration's quality
  was checked (not merely unexamined) and found not to violate any
  configured constraint.
- Pareto frontier: 5 of the 8 candidates on this run (run-to-run timing
  variance changes which points are non-dominated; the quality axis itself
  contributed nothing here since every candidate had `quality_violation_count
  = 0`).
- Full report: `reports/optimizer/optimizer_report.json`. Chart:
  `reports/optimizer/quality_vs_throughput.png`.

**Tradeoffs that remain, stated explicitly (never implied as resolved)**:
this quality check used a 4-example-per-task-type dataset -- enough to
catch a gross regression, not enough to statistically confirm equivalence
(same caveat Day 16's `compare_runs` already attaches); the quality gate
only evaluates the `quantization_choices` dimension, so a batching/cache/
context change that somehow altered output quality (it should not, by
construction of this project's backends) would not be separately
re-checked; and the recommendation is, as always, the best **observed**
configuration in this tested search space only, never claimed optimal
beyond it.

### Tests

- `tests/unit/test_optimizer_quality.py` (12 tests): cache-key determinism
  and sensitivity to each immutable input; `evaluate_quality_constraints`'s
  three violation kinds (`missing_quality_data`, `below_minimum`,
  `regression_vs_reference`); the reference quantization skipping its own
  degradation check; a missing reference rejecting every other candidate;
  the non-combinable note always being present.
- `tests/integration/test_optimizer_quality_gate.py` (4 tests):
  `run_quality_gate` against a fake backend -- caching across two calls
  (second call makes zero additional backend starts), rejecting an unknown
  `reference_quantization_id`, returning `None` when disabled, and flagging
  a real below-minimum violation end to end.
- `tests/integration/test_optimizer_engine.py` gained one test: a full
  `run_optimizer` run where the quality gate excludes the only candidate,
  producing `recommendation=None` and an explanation naming the quality
  violation -- proving the exclusion is wired into the real engine path,
  not just the standalone quality module.

All 24 pre-existing optimizer tests still pass unchanged (quality is
opt-in via the new `quality:` config field, defaulting to `None`); 16 new
Day 17 tests pass; `ruff check` and `mypy src` are clean across the whole
`optimizer/` package.
