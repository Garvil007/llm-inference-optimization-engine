# Day 16: Output-Quality Evaluation

Detects accuracy regressions caused by inference optimization (here:
quantization) by scoring deterministic model outputs against a versioned,
hand-written dataset, then comparing two runs with explicit statistical rules
-- never by eyeballing whether outputs "look similar".

## Dataset (`data/eval/eval_v1.jsonl` + `eval_v1.manifest.json`)

20 examples, 4 per task type, hand-written and verified (not sourced from a
published benchmark, not model-generated):

| task_type | metric | scoring |
|---|---|---|
| `qa` | `exact_match` | normalized (lowercase, no punctuation, no articles) string match |
| `structured_extraction` | `structured_exact_match` | JSON validity, then exact match on expected keys/values (score 1.0 exact, 0.5 valid-but-wrong, 0.0 invalid) |
| `math_reasoning` | `math_exact_match` | last number in output vs. expected, `math.isclose` |
| `coding` | `test_pass_rate` | fraction of `assert` tests passing, run in an isolated (`python -I`) subprocess sandbox with a wall-clock timeout |
| `summarization` | `rouge_l_f1` | ROUGE-L F1 against a reference summary (optional `rouge-score` dependency; `metric_available=False` with no score if missing -- never approximated) |

`dataset.py` cross-validates the manifest's `example_count`/`task_type_counts`
against the file's actual contents and rejects duplicate ids or
missing-required-field examples, the same way `workload/validator.py` does
for Day 5's workload dataset.

## Generation settings

`EvalConfig` defaults to `temperature=0.0`, `top_p=1.0`, `seed=42` --
deterministic where the backend supports it (both llama.cpp and vLLM accept
a `seed` on `/v1/chat/completions`; see `backends/llama_cpp_backend.py`).
Coding examples get a larger per-example `max_tokens_override` since a short
function needs more tokens than a one-line answer.

## Running it

```
python -m inference_optimizer evaluate --config configs/evaluation.yaml
```

For each model in `models:`, this generates a prediction for every example,
scores it, aggregates per-task `accuracy` (binary-correctness tasks) or
`mean_score` (summarization) with a confidence interval, and writes
`results/eval/eval_<label>_<timestamp>_report.json`. When `reference_label`/
`candidate_label` are both set, it then runs `compare_runs()` and writes
`results/eval/regression_<ref>_vs_<cand>.json`.

## Confidence intervals (`confidence.py`)

- Binary-correctness tasks (qa/structured_extraction/math_reasoning/coding):
  **Wilson score interval** on the correct/n_scored proportion -- more
  reliable than a normal approximation at n=4 and at 0%/100% accuracy, both
  routine with this dataset's 4-examples-per-task size.
- Summarization (no binary correctness, only a continuous ROUGE-L score):
  **normal-approximation interval** on the mean. With n=1 this collapses to
  the point estimate (no uncertainty estimate at all), by design.

Every `ConfidenceInterval` carries its own `n`; callers must not read a
tight-looking n=4 interval as strong evidence either way.

## Regression comparison (`comparison.py`)

Per shared task, a candidate run is flagged `regression` if **either**:
1. the point-estimate accuracy/mean_score drop is `>= regression_threshold`
   (default 0.10), or
2. the candidate's confidence interval falls entirely below the reference's.

If neither rule fires but `min(n_scored)` is below a reliability floor of 5
(true for every task in this 4-examples-per-task dataset), the verdict is
`inconclusive`, not `no_regression_detected` -- there genuinely isn't enough
data per task to claim equivalence. `RegressionReport.caveats` states this
explicitly, and that similar-looking outputs are never themselves evidence
of preserved quality.

## Real run on this machine (2026-12-13)

`configs/evaluation.yaml` compares `q8_0` (reference, higher-precision GGUF)
against `q4_k_m` (candidate, this project's actually-deployed quantized
model) -- same model/tokenizer/revision/backend, differing only in GGUF
quantization, the same comparability reasoning Day 9 used for its
quantization matrix (not confounded by backend/model family).

Measured accuracy (n=4 per task, both runs):

| task | q8_0 | q4_k_m |
|---|---|---|
| coding | 1.00 | 1.00 |
| math_reasoning | 1.00 | 1.00 |
| qa | 0.75 | 0.75 |
| structured_extraction | 1.00 | 1.00 |
| summarization (mean ROUGE-L F1) | 0.406 | 0.488 |

Both runs missed the same `qa` example ("How many continents are there on
Earth?" -- both answered 6, expected 7) -- a real, reproducible model error
at either precision, not noise. `summarization`'s mean_score differs (0.406
vs 0.488) but both have wide, heavily overlapping normal-approximation
intervals at n=4.

**Overall verdict: `inconclusive`** on every task. No task's point-estimate
drop reached the 0.10 threshold and no candidate CI fell below the
reference's, but `n_scored=4` is below the reliability floor of 5 for all
five tasks -- this is a smoke test confirming the pipeline runs correctly on
this hardware, not a statistically powered claim that Q4_K_M preserves
output quality relative to Q8_0. Full artifacts:
`results/eval/eval_q8_0_*_report.json`, `eval_q4_k_m_*_report.json`,
`regression_q8_0_vs_q4_k_m.json`.

## Known limitations

- 4 examples/task is enough to catch a gross regression (e.g. a quantization
  bug that breaks JSON output entirely) but not to detect a small true
  accuracy difference -- see the `inconclusive` verdicts above.
- `coding_score()` executes model-generated Python in a subprocess. Isolated
  (`python -I`, dedicated temp dir, hard timeout) but not a security
  sandbox; acceptable only because the model evaluated here is a small,
  locally-run checkpoint evaluated offline, never untrusted third-party
  input.
- `summarization_score()` needs the optional `rouge-score` package (the
  `evaluation` extra); without it, summarization examples report
  `metric_available=False` and are excluded from `n_scored`/aggregates, not
  approximated.
- vLLM evaluation is wired (same `EvalModelSpec.backend_type` field as every
  other Day-N module) but untested here for the same Windows/no-confirmed-
  CUDA-host reason vLLM has been unavailable since Day 3.
