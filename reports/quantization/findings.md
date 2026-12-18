# Day 9: Quantization Benchmarking Findings

Run started at: 2026-12-18T03:06:20.374744+00:00

## Comparison table

Every row below is a real measured result from a completed run on this machine (see the matching `results/quantization/<experiment_id>/` baseline artifacts for raw observations). Latency/TTFT/TPOT/throughput are the mean of each repeat's p50/p95 across all repeats in that run.

| Experiment | Precision | Backend | Format | Model | Peak process RSS (MB) | Peak GPU mem (MB) | TTFT p50 (ms) | TPOT p50 (ms) | Latency p95 (ms) | Throughput p50 (tok/s) |
|---|---|---|---|---|---|---|---|---|---|---|
| llama_cpp_q4_k_m | Q4_K_M | llama-cpp | gguf | qwen2.5-0.5b-instruct | 156.79 | 482.80 | 890.29 | 29.69 | 6300.60 | 15.83 |
| llama_cpp_q8_0 | Q8_0 | llama-cpp | gguf | qwen2.5-0.5b-instruct | 212.22 | 482.80 | 1465.26 | 34.46 | 9564.03 | 12.57 |

## Backend confound

All completed experiments ran on the same backend_type, so differences in the table above are attributable to the quantization format change alone (model, tokenizer, backend, workload, and sampling settings were held fixed across experiments).

## Unsupported experiments

- vllm_fp16 (FP16 on vllm, format=vllm_native): vLLM has no official Windows build; it requires Linux (native or WSL2) with a CUDA GPU. Alternative: use the llama-cpp backend (CPU-capable), or run this under WSL2 with the `gpu` extra installed (`pip install -e '.[gpu]'`).
- vllm_int8 (INT8 on vllm, format=vllm_native): vLLM has no official Windows build; it requires Linux (native or WSL2) with a CUDA GPU. Alternative: use the llama-cpp backend (CPU-capable), or run this under WSL2 with the `gpu` extra installed (`pip install -e '.[gpu]'`).
- vllm_int4 (INT4 on vllm, format=vllm_native): vLLM has no official Windows build; it requires Linux (native or WSL2) with a CUDA GPU. Alternative: use the llama-cpp backend (CPU-capable), or run this under WSL2 with the `gpu` extra installed (`pip install -e '.[gpu]'`).

## Why GGUF and vLLM quantization formats are not interchangeable

GGUF formats (e.g. Q4_K_M, Q8_0) are llama.cpp-specific block quantization schemes applied to a `.gguf` checkpoint llama.cpp itself produces/consumes. vLLM does not load `.gguf` files at all -- its precision/quantization path instead operates on HF-format (safetensors) checkpoints, either at full precision (FP16/BF16) or via its own quantization backends (AWQ, GPTQ, bitsandbytes INT8/INT4). These are different algorithms operating on different file formats with different numerics; a "Q4_K_M" result and an "INT4" result are not two measurements of the same quantization technique, even when both are colloquially called "4-bit".
