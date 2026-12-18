# Engineering an LLM inference benchmarking stack under a 4 GB VRAM budget

This is a technical write-up of the design decisions behind this project,
aimed at an engineer evaluating whether the approach — not just the numbers
— is sound. Every claim below cites the day/module/doc that backs it; see
`PROGRESS.md` for the full day-by-day log.

## The constraint that shaped everything

The dev machine has a 4096 MiB NVIDIA RTX 3050 Laptop GPU and a CPU with 16
logical cores. That rules out most "real" inference benchmarking setups —
no multi-GPU, no 7B+ models at useful batch sizes, and vLLM (which this
project also scaffolds) has no official Windows build and was never
confirmed running on a CUDA host here at all. Rather than pretend otherwise,
the project is built around what *is* measurable on this hardware
(Qwen2.5-0.5B-Instruct, GGUF-quantized, served via `llama-cpp-python`) and
is explicit everywhere else about what's a scaffold versus what's verified.

This produced the project's central engineering principle, stated in
`CLAUDE.md` and enforced day by day: **never fabricate a number.** Every
metric in every report is either measured on this machine, clearly marked
estimated, or reported as unavailable with the reason why. That constraint
drove several concrete design choices below.

## Why a config-driven baseline runner, not just a benchmark client (Day 4 → Day 6)

The first working piece was a FastAPI service wrapping the backend
(`/generate`, `/generate/stream`) and a benchmark client measuring
TTFT/TPOT/latency/throughput against it over HTTP. That's the natural
"benchmark a server" shape, but it conflates two different things: network/
serialization overhead and the backend's own generation behavior. Day 6
added a second, separate path — `baseline/` — that drives the backend
directly, no HTTP involved, with full provenance (git commit, package
versions, hardware snapshot, model config) attached to every run. Keeping
these as two different commands (`benchmark` vs `baseline`) rather than
merging them was a deliberate naming/scope decision (see `docs/baseline.md`)
once it became clear they answer different questions.

## Why quantization and batching comparisons are *isolated* experiments, not one grid

Day 9 compares llama.cpp GGUF quantizations (Q4_K_M vs. Q8_0); Day 11
compares batching parameters; Day 12 compares context length. Each holds
every other variable fixed and explicitly checks whether more than one
`backend_type` appears in a comparison, flagging it `confounded_by_backend`
if so (`quantization/comparison.py`). This matters because the two GGUF
quantizations are *not* the same algorithm as vLLM's AWQ/GPTQ/bitsandbytes
INT4/INT8 — both are casually called "4-bit," but they are different
numerics on different file formats, and the project explicitly documents
why they're never compared as if interchangeable (`docs/quantization.md`).

## A concurrency bug the benchmarking code itself surfaced (Day 10)

A real finding, not a contrived one: running Day 10's closed-loop
concurrency sweep against the serving API at concurrency 4 returned 175/175
*empty* completions, and a direct reproduction crashed with an HTTP 500.
`llama_cpp.server`'s single backend instance was not safe for concurrent
requests on this build. The fix was a same-day follow-up: wrap backend
calls in `LlamaCppBackend.generate_stream` with an `asyncio.Lock`, trading
away backend-level parallelism for correctness. A full concurrency re-sweep
`[1,2,4,8,16,32]` against the fixed backend showed zero empty-output
responses at every level afterward (`docs/load_testing.md`). The lesson
generalized into `RunSummary.empty_output_responses` being a field that
every later report surfaces — throughput numbers are never presented
without also showing whether any of those "successful" responses were
silently empty.

## A measurement gap the project chose to document rather than silently fix (Day 11)

Starlette's `StreamingResponse` withholds HTTP headers until the first body
chunk is ready. That means TTFT/latency measured over the streaming API
during a concurrency sweep capture only the near-instant post-TTFT relay
through the client, not real generation time — a gap that also affects
every earlier day's load-test numbers that used the same code path. Fixing
it retroactively would have silently changed historical numbers across
multiple days' reports. The project instead documented the gap explicitly
everywhere it applies (`docs/batching.md`, `docs/experiment_suite.md`) and
left the historical numbers alone, rather than quietly rewriting past
findings.

## Diagnosis and configuration selection are kept as separate modules on purpose (Day 13 → Day 14)

`diagnostics/` reads completed run artifacts and applies nine deterministic
rules (memory pressure, CPU-bound, decode-heavy, queueing, etc.), each
requiring a second corroborating signal before reporting non-trivial
confidence — never from utilization alone. `optimizer/` then grid-searches
real configuration candidates and measures each with fresh Day 10-style
runs. These two modules never read each other's output: diagnosis describes
what a past run showed; the optimizer only trusts freshly measured
candidates. Running the diagnostic engine against this project's own
`results/` directory was itself a validation step — it independently
re-derived the project's own documented findings (decode-heavy, CPU-bound,
no GPU pressure) without being told them in advance.

## Quality gating treats small-sample inconclusiveness as the answer, not a gap to paper over (Day 16 → Day 17)

The eval harness scores a 20-example dataset (4 per task type) with
deterministic generation (`temperature=0, seed=42`) and Wilson/
normal-approximation confidence intervals. Its regression comparator only
ever concludes `regression` / `inconclusive` / `no_regression_detected`
from explicit threshold/CI rules — never from outputs "looking similar."
Every comparison this project ran between Q4_K_M and Q8_0 came back
`inconclusive` on every task, because n=4/task sits below a stated
reliability floor of 5. That's reported as the honest finding, not
smoothed into "no regression" — a model this small evaluated this lightly
simply hasn't produced enough evidence either way.

## Reusing the noise-aware regression framework for the final report (Day 20 → Day 26)

Day 20 built a rule that a measured change counts as a confirmed
regression/improvement only if it clears both a fixed percentage threshold
*and* 2x the baseline's own repeat-to-repeat coefficient of variation —
otherwise it's `inconclusive`. The Day 26 final report applies that same
rule to the project's own headline quantization comparison: of four
latency/throughput metrics that all moved favorably for Q4_K_M, only p95
end-to-end latency (-34.1%) cleared both bars at 3 repeats; TTFT, TPOT, and
throughput are reported as directionally favorable but not statistically
confirmed at that sample size. See `FINAL_BENCHMARK_REPORT.md` for the full
numbers — this is the project's load-bearing proof that the
measured-not-estimated principle holds even for its own closing report.

## What's intentionally left unfinished

- vLLM support is a real scaffold (`backends/vllm_backend.py`, a GPU
  Dockerfile, batching config fields) that has never actually run on this
  machine — there is no Linux+CUDA host available in this environment. It's
  kept rather than removed because the abstraction is useful once such a
  host exists, and every place that depends on it says so explicitly
  instead of silently no-op'ing.
- No experiment database exists (Days 22/23/25) — status persists as
  one JSON file per run under `results/.../<run_id>/`, which was a
  deliberate choice to avoid adding a database dependency for a project
  of this scope; a real multi-user deployment would need one.
- The GPU-memory-is-whole-device limitation (Day 6/8) means every GPU
  memory number in this repo's reports is a device-wide reading, not an
  attribution to a specific process — stated plainly rather than implied
  to be more precise than it is.
