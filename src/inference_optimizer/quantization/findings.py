"""Renders the Day 9 technical findings document (Markdown) from a real
QuantizationMatrixReport: comparison table, confounding disclosure, and a
plain-language explanation of every unsupported experiment. Never writes a
number that isn't traceable to a QuantizationComparisonRow built from a
completed, measured BaselineReport (see comparison.py).
"""

from __future__ import annotations

from pathlib import Path

from inference_optimizer.quantization.models import QuantizationMatrixReport


def _format(value: float | None, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if value is not None else "n/a"


def _comparison_table(report: QuantizationMatrixReport) -> str:
    if not report.comparison_rows:
        return "No experiment completed on this machine -- see Unsupported experiments below.\n"

    header = (
        "| Experiment | Precision | Backend | Format | Model | "
        "Peak process RSS (MB) | Peak GPU mem (MB) | TTFT p50 (ms) | "
        "TPOT p50 (ms) | Latency p95 (ms) | Throughput p50 (tok/s) |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = "".join(
        f"| {row.experiment_id} | {row.precision_label} | {row.backend_type} | "
        f"{row.format_family} | {row.model_name} | {_format(row.peak_process_rss_mb)} | "
        f"{_format(row.peak_gpu_memory_used_mb)} | {_format(row.ttft_ms_p50)} | "
        f"{_format(row.tpot_ms_p50)} | {_format(row.latency_ms_p95)} | "
        f"{_format(row.throughput_tps_p50)} |\n"
        for row in report.comparison_rows
    )
    return header + rows


def render_findings_markdown(report: QuantizationMatrixReport) -> str:
    lines: list[str] = [
        "# Day 9: Quantization Benchmarking Findings",
        "",
        f"Run started at: {report.run_started_at}",
        "",
        "## Comparison table",
        "",
        "Every row below is a real measured result from a completed run on "
        "this machine (see the matching `results/quantization/<experiment_id>/` "
        "baseline artifacts for raw observations). Latency/TTFT/TPOT/throughput "
        "are the mean of each repeat's p50/p95 across all repeats in that run.",
        "",
        _comparison_table(report),
    ]

    if report.confounded_by_backend:
        lines += [
            "## Confounded by backend differences",
            "",
            "**This comparison spans more than one backend_type "
            f"({sorted({row.backend_type for row in report.comparison_rows})}).** Any "
            "difference in the table above cannot be attributed to the quantization "
            "format alone -- it is also, unavoidably, a difference between the "
            "llama.cpp and vLLM runtimes themselves (different inference engines, "
            "different kernels, different process models). Treat cross-backend rows "
            "as directional signal only, never as an isolated quantization effect.",
            "",
        ]
    else:
        lines += [
            "## Backend confound",
            "",
            "All completed experiments ran on the same backend_type, so differences "
            "in the table above are attributable to the quantization format change "
            "alone (model, tokenizer, backend, workload, and sampling settings were "
            "held fixed across experiments).",
            "",
        ]

    lines += [
        "## Unsupported experiments",
        "",
    ]
    if report.unsupported_notes:
        lines += [f"- {note}" for note in report.unsupported_notes]
    else:
        lines.append("- None: every configured experiment completed.")
    lines.append("")

    lines += [
        "## Why GGUF and vLLM quantization formats are not interchangeable",
        "",
        "GGUF formats (e.g. Q4_K_M, Q8_0) are llama.cpp-specific block "
        "quantization schemes applied to a `.gguf` checkpoint llama.cpp itself "
        "produces/consumes. vLLM does not load `.gguf` files at all -- its "
        "precision/quantization path instead operates on HF-format "
        "(safetensors) checkpoints, either at full precision (FP16/BF16) or "
        "via its own quantization backends (AWQ, GPTQ, bitsandbytes INT8/INT4). "
        "These are different algorithms operating on different file formats "
        "with different numerics; a \"Q4_K_M\" result and an \"INT4\" result "
        "are not two measurements of the same quantization technique, even "
        "when both are colloquially called \"4-bit\".",
        "",
    ]

    return "\n".join(lines)


def write_findings_markdown(report: QuantizationMatrixReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_findings_markdown(report), encoding="utf-8")
    return path
