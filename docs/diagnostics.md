# Day 13: Bottleneck Diagnostic Engine

## What this is

A rule-based diagnostic engine (`src/inference_optimizer/diagnostics/`) that
reads every completed run artifact this project has already produced
(Day 6 baseline, Day 9 quantization, Day 10 load-test, Day 11 batching,
Day 12 context-length) and emits one diagnosis per bottleneck category:

- `memory_capacity_pressure`
- `gpu_compute_saturation`
- `cpu_bound_processing`
- `prefill_heavy_workload`
- `decode_heavy_workload`
- `excessive_queueing`
- `low_batching_efficiency`
- `throughput_saturation`
- `network_client_overhead`

Run it with:

```
python -m inference_optimizer diagnose [--results-dir results] [--output reports/diagnostics/diagnostic_report.json]
```

It never launches a new benchmark itself -- it is a read-only analysis layer
over artifacts other commands already wrote to `results/`.

## Architecture

- `evidence.py`: builds a flat `RunEvidence` record per run/row from each
  source's real report schema (`BaselineReport`, `LoadTestReport`,
  `BatchingMatrixReport`, `ContextLengthMatrixReport`). Where a run has a
  Day 8 resource profile, it also aggregates mean/max CPU and GPU numbers
  directly from that run's `*_resource_samples.csv` -- the report JSON
  itself only stores the profiler's own sampling overhead
  (`profiler/models.py`'s `OverheadSummary`), not usage aggregates, so this
  is the one place this module computes something the earlier days didn't
  already compute, and it recomputes it from the same raw samples, nothing
  else.
- `rules.py`: nine pure, deterministic functions, one per category. Every
  threshold is a named module-level constant with a comment explaining its
  choice.
- `engine.py`: runs every rule over the loaded evidence and assembles a
  `DiagnosticReport`. Has no diagnostic logic of its own.
- `persistence.py`: writes the report as JSON.

## Evidence-strength policy

Per this project's hard rule against fabricating what can't be measured, and
the Day 13 requirement not to treat utilization alone as proof of a
bottleneck:

- `status` is one of `detected`, `not_detected`, or `inconclusive`.
  `not_detected` is a real conclusion (the signal was looked for and is
  absent); `inconclusive` means the required evidence was never collected,
  or the measurement method itself can't distinguish the candidate causes.
- `confidence` (`strong`/`moderate`/`weak`) is only set when `status ==
  "detected"`, and reflects how many independent signals corroborated the
  diagnosis -- never a bare utilization number by itself. A rule with only
  one corroborating signal caps out at `weak`.
- Every `detected` or `not_detected` diagnosis carries `evidence` (typed
  `EvidenceRef`s: run id, source file, metric, value) and
  `supporting_run_ids`, so a diagnosis is always traceable back to the exact
  artifact it came from.
- Every diagnosis carries `recommended_experiments`: concrete follow-up runs
  (which CLI command, what to change), never a configuration recommendation
  itself -- diagnosis and configuration optimization are kept separate, per
  the Day 13 brief.

## What a real run on this machine actually finds

Running `diagnose` against this project's committed `results/` directory
(35 evidence rows across all five sources) gives:

| Category | Status | Confidence | Basis |
|---|---|---|---|
| memory_capacity_pressure | not_detected | -- | peak VRAM usage never exceeded ~18% of this 4096 MiB GPU's total across any run |
| gpu_compute_saturation | not_detected | -- | highest mean GPU utilization observed was ~36.5% (ctx_128), below the 75% threshold |
| cpu_bound_processing | detected | moderate | 23 runs combine system CPU >= 60% with GPU utilization < 40% -- this project's CPU-only llama.cpp deployment doing real work on CPU cores |
| prefill_heavy_workload | not_detected | -- | lowest observed decode_fraction was 0.91, nowhere near the <=0.40 prefill-heavy threshold |
| decode_heavy_workload | detected | strong | all 10 context-length runs had decode_fraction >= 0.70 (matches the Day 12 finding: decode dominates 91-94% of latency at every tested input length) |
| excessive_queueing | detected | strong | Day 10's closed-loop sweep: p95 latency grew ~30x (195ms -> 5955ms) from concurrency 1 to 32 while throughput grew only ~1.2x -- the signature of requests queueing behind the Day 10 concurrency-safety lock |
| low_batching_efficiency | detected | strong | all 3 batching configurations showed throughput essentially flat across their concurrency sweeps, consistent with `llama_cpp.server` 0.3.2 having no real continuous-batching support |
| throughput_saturation | detected | strong | directly reuses Day 10's own saturation-point detection (observed at concurrency 2) |
| network_client_overhead | inconclusive | -- | this project's load tests run over an in-process ASGI transport with no real network hop, and Day 11's header-withholding finding further muddies even that signal -- there is no evidence here that isolates network/client overhead, so the rule reports inconclusive rather than inventing a split |

These line up with, and are derived independently from, the narrative
findings already written up in `CLAUDE.md` and `docs/batching.md`/
`docs/context_length.md`/`docs/load_testing.md` -- the diagnostic engine did
not need to be told any of these conclusions; it re-derived them from the
raw artifacts.

## Tests

- `tests/unit/test_diagnostics_rules.py`: deterministic unit tests against
  fixture-labeled synthetic `RunEvidence`, covering a detected, a
  not_detected, and (where applicable) an inconclusive case for every rule.
- `tests/integration/test_diagnostics_real_runs.py`: runs the engine against
  the real, committed `results/` directory and asserts the table above.

## Known limitations

- `network_client_overhead` always reports `inconclusive` on this project's
  current evidence -- that is by design (see above), not a bug to fix by
  relaxing the rule.
- CPU/GPU utilization aggregates are only available for runs that had the
  Day 8 resource profiler wired in (baseline, batching, context-length).
  Day 10's load-test engine has none, so its `RunEvidence` rows never carry
  `resource_stats` -- `cpu_bound_processing`/`gpu_compute_saturation` simply
  see fewer candidates from that source, not a fabricated absence.
- `low_batching_efficiency`/`excessive_queueing` compare concurrency points
  within one experiment's own sweep; a sweep with only one concurrency level
  can never trigger either rule (reported `inconclusive` for that case).
