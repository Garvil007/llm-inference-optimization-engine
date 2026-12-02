# Day 9: Quantization benchmarking framework

A configuration-matrix benchmark (`inference_optimizer.quantization`) that
runs one Day 6 baseline per precision/quantization/backend combination
against an identical sampled workload, sampling settings, and target output
length, then builds a comparison table, bar-chart plots, and a Markdown
findings document. See reports/quantization/findings.md for this machine's
real results.

## What each piece does

- **Experiment spec** (`quantization/models.py::QuantizationExperimentSpec`):
  one matrix entry -- a model config + backend_type pairing with a
  `precision_label` (e.g. "Q4_K_M", "Q8_0", "FP16", "INT8", "INT4") and a
  `format_family` ("gguf" for llama.cpp's block quantization formats,
  "vllm_native" for vLLM's own FP16/BF16 or AWQ/GPTQ/bitsandbytes path).
  format_family exists specifically so the framework never treats a GGUF
  result and a vLLM result as the same kind of measurement just because
  both are labeled "4-bit" -- see "Why formats aren't interchangeable" below.
- **Matrix config** (`quantization/config.py`, `configs/quantization_matrix.yaml`):
  shared workload/sampling/repeat/output-length settings applied to every
  experiment, plus the list of experiments. Mirrors baseline/config.py's
  load pattern.
- **Runner** (`quantization/runner.py::run_quantization_matrix`): builds one
  `BaselineConfig` per experiment and calls the unmodified Day 6
  `run_baseline()` for each. Reuses its existing exception handling: a
  backend that can't start (missing GGUF file, `UnsupportedHardwareError`
  for vLLM on this machine) comes back as `status="unavailable"` with the
  real exception text, never a fabricated result.
- **Comparison** (`quantization/comparison.py::build_comparison_rows`):
  builds one row per *completed* experiment only. Sets
  `confounded_by_backend=True` on every row the moment more than one
  `backend_type` appears among the completed experiments -- per the brief,
  "if running FP16 and INT4 requires different backends, explicitly mark
  the comparison as confounded by backend differences."
- **Plots** (`quantization/plots.py::generate_comparison_plots`): bar charts
  (p95 latency, p50 throughput, peak process RSS, peak GPU memory) across
  completed experiments only, via matplotlib's Agg backend (needs the
  `report` extra). A metric with no data in any row is skipped, not
  plotted as zero.
- **Findings** (`quantization/findings.py::render_findings_markdown`): the
  technical findings document -- comparison table, an explicit confounding
  disclosure (or confirmation that none exists), every unsupported
  experiment's real reason, and why GGUF and vLLM quantization formats
  aren't interchangeable.

## Running it

```bash
pip install -e ".[report]"   # matplotlib, for the comparison plots
python -m inference_optimizer quantization-benchmark \
  --config configs/quantization_matrix.yaml --reports-dir reports/quantization
```

Writes per-experiment baseline artifacts to `results/quantization/<experiment_id>/`
(same JSONL/JSON/CSV/resource-profile shape as a Day 6/8 baseline run) and
`comparison.csv`, `findings.md`, and 4 `comparison_*.png` plots to
`reports/quantization/`.

## The configured matrix on this machine

`configs/quantization_matrix.yaml` has 5 experiments:

| id | precision | backend | format | status here |
|---|---|---|---|---|
| llama_cpp_q4_k_m | Q4_K_M | llama-cpp | gguf | completed |
| llama_cpp_q8_0 | Q8_0 | llama-cpp | gguf | completed |
| vllm_fp16 | FP16 | vllm | vllm_native | unavailable (no Linux+CUDA host) |
| vllm_int8 | INT8 | vllm | vllm_native | unavailable (same reason) |
| vllm_int4 | INT4 | vllm | vllm_native | unavailable (same reason) |

Both GGUF entries use the **same** base model/tokenizer/revision
(`configs/models/qwen2.5-0.5b-instruct.yaml` and
`configs/models/qwen2.5-0.5b-instruct-q8_0.yaml`, both Qwen2.5-0.5B-Instruct
@ commit `9217f5d...`) -- only the quantization differs, so that pair is a
genuinely isolated quantization comparison, per the brief's "do not compare
different model families as though only quantization changed" rule.

The three vLLM entries all fail at the same `UnsupportedHardwareError` this
project has hit since Day 3 (Windows, no confirmed Linux+CUDA host) --
they're kept in the matrix so the framework records *why* they didn't run
rather than omitting them, not because this day attempted and failed three
different quantization techniques.

## Real run on this machine

A real run (`llama_cpp_q4_k_m` and `llama_cpp_q8_0`, 6 sampled prompts x 3
repeats each, 2 warmup) produced (see `reports/quantization/comparison.csv`
for the exact numbers):

- **Q4_K_M**: peak process RSS 122.37 MB, TTFT p50 616.0ms, TPOT p50
  31.8ms/token, latency p95 6311.5ms, throughput p50 17.6 tok/s.
- **Q8_0**: peak process RSS 187.72 MB (larger file, as expected), TTFT p50
  676.8ms, TPOT p50 33.6ms/token, latency p95 8094.0ms, throughput p50
  15.0 tok/s.
- **Not confounded by backend** -- both ran on llama-cpp, so the measured
  difference (Q8_0 is slower and uses more process memory) is attributable
  to the quantization format change alone.
- **GPU memory identical (364.92 MB) across both** -- confirms the Day 8
  device-wide-not-process-attributed caveat again: this CPU-only backend
  isn't using the GPU at all; that figure reflects whatever else was using
  this machine's GPU during the run, not either experiment.

## Why GGUF and vLLM quantization formats are not interchangeable

GGUF formats (Q4_K_M, Q8_0, ...) are llama.cpp-specific block quantization
schemes baked into a `.gguf` checkpoint file that only llama.cpp consumes.
vLLM has no GGUF loader at all -- its precision path is either full
precision (FP16/BF16) on an HF safetensors checkpoint, or one of its own
quantization backends (AWQ, GPTQ, bitsandbytes INT8/INT4), each a different
algorithm with different numerics operating on a different file format.
"Q4_K_M" and "INT4" are not two measurements of the same underlying
technique merely because both use roughly 4 bits per weight -- this
framework's `format_family` field exists to keep that distinction explicit
in every report, never silently flattened into "4-bit vs 4-bit".

## Measurement limitations (read before trusting a number)

1. **Only one genuinely isolated quantization comparison ran on this
   machine** (Q4_K_M vs. Q8_0, both llama.cpp). No FP16/INT8/INT4 numbers
   exist here -- vLLM cannot start on this Windows/no-confirmed-CUDA-host
   machine (same limitation as every prior day). These are config-matrix
   *placeholders*, not three different quantization attempts that failed.
2. **`VLLMModelSource.quantization` is not wired into vllm_backend.py's
   launch command** (no `--quantization` flag passed) -- this is moot while
   vLLM cannot start here at all, but a genuine Week 2+ vLLM run would need
   that wiring plus a verified AWQ/GPTQ/bitsandbytes checkpoint repo_id
   before INT8/INT4 could run for real.
3. **Process-specific metrics measure the llama.cpp orchestrator process,
   not the llama_cpp.server subprocess** -- same confirmed limitation as
   Day 8's profiler; see docs/profiling.md.
4. **GPU metrics are device-wide, never process-attributed** -- the
   identical 364.92 MB figure across both completed experiments is real
   evidence of this, not a coincidence.
5. **A single machine, single run, one model family (Qwen2.5-0.5B-Instruct).**
   These numbers describe this dev laptop at one point in time; they say
   nothing about how Q4_K_M vs. Q8_0 would compare on a different model size
   or a different CPU.
6. **No optimizations were implemented or attempted this day** -- Day 9 is
   benchmarking/comparison only.
