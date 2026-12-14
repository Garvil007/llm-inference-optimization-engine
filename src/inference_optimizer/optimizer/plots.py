"""Day 17 requirement 8: a bar chart comparing each quantization choice's
best-observed throughput against its quality-gate outcome, so the
performance-quality tradeoff is visible at a glance. Uses matplotlib's
non-interactive Agg backend, same convention as batching/plots.py.

Deliberately does not plot a single combined "quality score" axis (Day 17
requirement 10: heterogeneous per-task metrics are never collapsed into one
number) -- the quality dimension shown here is pass/fail plus a violation
count, annotated on each bar, not a continuous score.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402 - backend must be set before this import

from inference_optimizer.optimizer.models import CandidateResult, QualityGateReport

_PASS_COLOR = "#55A868"
_FAIL_COLOR = "#C44E52"
_UNKNOWN_COLOR = "#8C8C8C"


def generate_quality_vs_throughput_plot(
    results: list[CandidateResult],
    quality_gate: QualityGateReport | None,
    output_dir: Path,
) -> Path | None:
    completed = [r for r in results if r.status == "completed" and r.aggregate is not None]
    if not completed:
        return None

    best_by_quantization: dict[str, CandidateResult] = {}
    for result in completed:
        assert result.aggregate is not None  # guaranteed by the `completed` filter above
        quantization_id = result.spec.quantization.id
        current = best_by_quantization.get(quantization_id)
        if (
            current is None
            or result.aggregate.successful_output_tokens_per_second_mean
            > current.aggregate.successful_output_tokens_per_second_mean  # type: ignore[union-attr]
        ):
            best_by_quantization[quantization_id] = result

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "quality_vs_throughput.png"

    labels = sorted(best_by_quantization)
    throughputs = [
        best_by_quantization[label].aggregate.successful_output_tokens_per_second_mean  # type: ignore[union-attr]
        for label in labels
    ]
    colors = []
    annotations = []
    for label in labels:
        check = quality_gate.checks.get(label) if quality_gate is not None else None
        if check is None:
            colors.append(_UNKNOWN_COLOR)
            annotations.append("quality: not evaluated")
        elif check.satisfied:
            colors.append(_PASS_COLOR)
            annotations.append("quality: pass")
        else:
            colors.append(_FAIL_COLOR)
            annotations.append(f"quality: {len(check.violations)} violation(s)")

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, throughputs, color=colors)
    for bar, annotation in zip(bars, annotations, strict=True):
        ax.annotate(
            annotation,
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xlabel("Quantization choice")
    ax.set_ylabel("Best observed successful output tokens/sec")
    ax.set_title("Performance vs. quality gate, by quantization choice")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path
