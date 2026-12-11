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
