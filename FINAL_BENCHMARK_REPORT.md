# Final Benchmark Report — Day 26

Baseline vs. optimized configuration, measured on this machine, 2026-12-18.

## 1. What is compared

This project's own history (Day 11, Day 21/`WEEK3_REPORT.md`) already established that
the Day 14/17 optimizer's recommended *batching* config
(`n_batch=512`/`n_ubatch=512`) is identical to llama.cpp's own compiled
default, and a real Week 3 concurrency sweep found no throughput difference
from it beyond measurement noise. Re-running that exact comparison again
would not produce a new finding.

The one axis on this hardware that *does* change measured performance is
**quantization**, already instrumented since Day 9 (`quantization/`) and
evaluated for quality since Day 16/17 (`evaluation/`). This report treats:

- **Baseline** = `configs/models/qwen2.5-0.5b-instruct-q8_0.yaml` (GGUF Q8_0, near-lossless, the higher-fidelity reference)
- **Optimized** = `configs/models/qwen2.5-0.5b-instruct.yaml` (GGUF Q4_K_M, the quantized config this project has deployed since Day 3)

Same base model, same tokenizer/revision, same backend (`llama-cpp`,
`llama-cpp-python==0.3.2`), same workload, same hardware — only the
quantization format differs. This is a real, previously-measured-as-different
comparison, not a re-confirmation of a known null result.

## 2. Setup (exact, reproducible)

| | |
|---|---|
| Model family | Qwen2.5-0.5B-Instruct, GGUF, `tokenizer=Qwen/Qwen2.5-0.5B-Instruct` |
| Backend | `llama-cpp`, `llama-cpp-python==0.3.2` |
| Workload | `data/workloads/prompts_v1.jsonl`, `sample_count=6`, `sample_seed=0` (fixed, identical sample both configs) |
| Warmups | 2 per run (excluded from measurement) |
| Repeats | 3 independent repeats per config |
| Config file | `configs/quantization_matrix.yaml` |
| Command | `python -m inference_optimizer quantization-benchmark --config configs/quantization_matrix.yaml` |
| Git commit | `fe5ee24` |
| OS / Python | Windows-11-10.0.26300-SP0 / Python 3.12.0 |
| CPU | AMD64, 8 physical / 16 logical cores |
| RAM | 16.54 GB total |
| GPU | NVIDIA RTX 3050 Laptop, 4096 MiB VRAM, driver 566.36 (**not used** — `llama-cpp` backend here runs on CPU; GPU readings below are device-wide/idle, not attributable to either config) |
| Run IDs | Q4_K_M `5514019d-8c76-4879-85d0-b1017e41dd17`; Q8_0 (same run, `results/quantization/llama_cpp_q8_0/baseline_20261218T030750Z_report.json`) |
| Raw artifacts | `results/quantization/llama_cpp_q4_k_m/baseline_20261218T030622Z_*`, `results/quantization/llama_cpp_q8_0/baseline_20261218T030750Z_*` |
| Charts (regenerated same run) | `reports/quantization/comparison_{latency_p95,peak_gpu_memory,peak_process_rss,throughput_p50}.png` |

All 18 requests (3 repeats × 6 prompts) per config succeeded. **Error rate: 0% for both configs.**

## 3. Measured results (mean ± population std across 3 repeats)

| Metric | Q8_0 (baseline) | Q4_K_M (optimized) | CV baseline | CV optimized |
|---|---|---|---|---|
| TTFT p50 (ms) | 1465.27 ± 502.54 | 890.30 ± 46.92 | 34.30% | 5.27% |
| TPOT p50 (ms) | 34.46 ± 2.54 | 29.69 ± 1.04 | 7.38% | 3.49% |
| Latency p95 (ms) | 9564.03 ± 548.12 | 6300.60 ± 929.46 | 5.73% | 14.75% |
| Throughput p50 (tok/s) | 12.57 ± 1.96 | 15.83 ± 2.89 | 15.56% | 18.28% |
| Peak process RSS (MB) | 212.22 (single run, no repeat-level breakdown) | 156.79 | n/a | n/a |
| Peak GPU memory (MB) | 482.80 | 482.80 | n/a — identical, CPU-only backend; not a real signal | |
| Failure rate | 0.0% (18/18 ok) | 0.0% (18/18 ok) | — | — |

Full per-repeat data: `results/quantization/llama_cpp_q4_k_m/baseline_20261218T030622Z_summary.csv`, `.../llama_cpp_q8_0/baseline_20261218T030750Z_summary.csv`.

## 4. Improvement calculations (correct direction, as specified)

- **Throughput gain** = (optimized / baseline − 1) × 100 = (15.83 / 12.57 − 1) × 100 = **+25.9%**
- **TTFT reduction** = (baseline − optimized) / baseline × 100 = (1465.27 − 890.30) / 1465.27 × 100 = **39.2%**
- **TPOT reduction** = (34.46 − 29.69) / 34.46 × 100 = **13.8%**
- **Latency p95 reduction** = (9564.03 − 6300.60) / 9564.03 × 100 = **34.1%**
- **Memory reduction (process RSS)** = (212.22 − 156.79) / 212.22 × 100 = **26.1%**
- **Memory reduction (GPU)** = (482.80 − 482.80) / 482.80 × 100 = **0%** — meaningless here: this backend never puts anything on the GPU, so both readings are the idle device-wide value (documented GPU-memory-is-whole-device caveat since Day 6/8).

## 5. Which of these are statistically supported, not just nominal

Per this project's own Day 20 noise-aware rule (`configs/regression.yaml`:
a change counts as **confirmed** only if it clears both a fixed threshold
*and* 2× the baseline's own repeat-to-repeat coefficient of variation;
otherwise it is **inconclusive**, not a false negative):

| Metric | Nominal change | Threshold | 2×baseline CV | Verdict |
|---|---|---|---|---|
| Latency p95 | 34.1% reduction | 15% | 11.46% | **CONFIRMED** — exceeds both |
| TTFT | 39.2% reduction | 15% | 68.6% | Inconclusive — exceeds threshold but not 2×CV; baseline TTFT varied 34% repeat-to-repeat on its own |
| TPOT | 13.8% reduction | 15% | 14.76% | Inconclusive — below the fixed threshold |
| Throughput | 25.9% gain | 10% (decrease dir; applied symmetrically here) | 31.1% | Inconclusive — exceeds threshold but not 2×CV |

**Plain statement, not cherry-picked:** only the p95 end-to-end latency
improvement is confirmed beyond measurement noise at n=3 repeats. TTFT,
TPOT, and throughput all moved in the favorable (Q4_K_M) direction in this
run, but at only 3 repeats their observed swings are not distinguishable
from this machine's own repeat-to-repeat noise (TTFT in particular showed
34% CV on the Q8_0 baseline alone, dominated by first-repeat OS/cache
variance). More repeats would be needed to confirm them; this report does
not claim they are confirmed.

Peak process RSS (26.1% lower for Q4_K_M) is a single reading per
config (the profiler records one peak per run, not per repeat), so no CV
exists to judge it against — it is reported as a single measured data
point, directionally consistent with Q4_K_M's known ~half-the-bytes
weight file versus Q8_0, but not repeat-validated.

## 6. Output quality (Day 16/17 evaluation, reused unchanged — deterministic, so re-running would reproduce it exactly)

Reference = Q8_0, candidate = Q4_K_M, `data/eval/eval_v1.jsonl` (20 examples,
4 per task type), `temperature=0, seed=42` (greedy, so this is not a noisy
measurement the way latency is).

| Task | Reference score | Candidate score | Δ | Verdict |
|---|---|---|---|---|
| qa (exact match) | 0.75 | 0.75 | 0.000 | inconclusive (n=4, below reliability floor) |
| math_reasoning (exact match) | 1.0 | 1.0 | 0.000 | inconclusive (n=4) |
| structured_extraction (exact match) | 1.0 | 1.0 | 0.000 | inconclusive (n=4) |
| coding (test pass rate) | 1.0 | 1.0 | 0.000 | inconclusive (n=4) |
| summarization (ROUGE-L F1) | 0.4057 | 0.4875 | +0.0818 | inconclusive (n=4, overlapping CIs) |

**Overall quality verdict: inconclusive, not "no regression."** Every
task's verdict is `inconclusive` because n=4/task is below this project's
own reliability floor of 5 — this is stated explicitly rather than
interpreted as proof the two precisions are equivalent in quality. No
task showed a confirmed degradation either. Source:
`results/eval/regression_q8_0_vs_q4_k_m.json`.

## 7. Reproducible charts

Regenerated this session from the fresh run (not reused from an older run):
- `reports/quantization/comparison_latency_p95.png`
- `reports/quantization/comparison_throughput_p50.png`
- `reports/quantization/comparison_peak_process_rss.png`
- `reports/quantization/comparison_peak_gpu_memory.png`
- Raw comparison table: `reports/quantization/comparison.csv`
- Full findings narrative: `reports/quantization/findings.md`

Resource time-series (per-run CPU/RAM/GPU over time, Day 8 profiler):
`results/quantization/llama_cpp_q4_k_m/baseline_20261218T030622Z_resource_profile.html`,
`results/quantization/llama_cpp_q8_0/baseline_20261218T030750Z_resource_profile.html`.

Reproduce from scratch:
```
python -m inference_optimizer quantization-benchmark --config configs/quantization_matrix.yaml
python -m inference_optimizer evaluate --config configs/evaluation.yaml   # quality, if re-running (deterministic, same result)
```

## 8. Technical interpretation

Q4_K_M is the better config on this hardware for serving latency/throughput:
4-bit block quantization roughly halves the weight bytes llama.cpp must
stream through memory per token on this CPU-only, memory-bandwidth-bound
0.5B deployment (confirms Day 13's diagnosis: decode/CPU-bound, not
compute- or VRAM-bound — the GPU is never actually exercised by this
backend). The one effect strong enough to clear this project's own
noise-aware confirmation bar in a 3-repeat run is p95 end-to-end latency
(−34.1%). TTFT, TPOT, and throughput moved the same direction but are not
yet distinguishable from repeat-to-repeat noise at this sample size —
stated as such, not rounded up to "confirmed." Output quality shows no
detected degradation on this 20-example dataset, but the dataset is too
small to call that proven equivalence either.

## 9. Limitations (explicit)

- **3 repeats** is enough to flag noise but not enough to confirm every
  metric; TTFT/TPOT/throughput need more repeats before being called
  "improved" rather than "trending improved."
- **GPU memory is not a real signal** here — this backend never uses the
  GPU, so the identical 482.80 MB reading both sides is the idle
  device-wide value, not a per-config measurement (documented since Day 6).
- **Quality n=4/task** is below this project's own reliability floor; the
  `inconclusive` verdicts are the correct, honest reading of that sample
  size, not a weakness to paper over.
- **No vLLM / cross-backend comparison** — vLLM has never run on this
  Windows/no-confirmed-CUDA-host machine (same gap since Day 3); this
  report compares two GGUF quantizations on the same backend only, so it
  is not confounded by backend differences (both experiments ran
  `backend_type=llama-cpp`), but it also cannot speak to vLLM or other
  serving stacks.
- **Peak process RSS** has no per-repeat breakdown to compute variability
  against, so its 26.1% reduction is a single-run reading, not a
  statistically confirmed one.
- **No cherry-picking**: all 3 repeats for both configs are included in
  every mean/CV above; none were dropped or selected after the fact.
