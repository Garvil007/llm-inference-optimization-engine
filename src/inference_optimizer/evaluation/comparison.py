"""Compares a reference run (e.g. Q8_0) against a candidate run (e.g. Q4_K_M)
produced by the same dataset version, and decides per task whether the
candidate regressed.

Deliberately never concludes "quality preserved" from similarity alone: a
task is only "no_regression_detected" when neither of two explicit rules
fires (a point-estimate drop past `threshold`, or the candidate's confidence
interval falling entirely below the reference's), and even then the caveats
list reminds the caller this is a bounded claim on 4-example-per-task
samples, not a statistically powered benchmark.
"""

from __future__ import annotations

from typing import Literal

from inference_optimizer.evaluation.models import (
    EvalRunReport,
    RegressionFinding,
    RegressionReport,
    TaskMetricSummary,
)

_MIN_RELIABLE_N = 5
"""Below this per-task sample size, a Wilson/normal-approx interval is wide
enough that "no regression detected" means "not enough data to tell", not
"confirmed equivalent" -- such tasks are always flagged inconclusive."""


def _compare_task(
    reference: TaskMetricSummary, candidate: TaskMetricSummary, threshold: float
) -> RegressionFinding:
    task_type = reference.task_type

    if reference.n_scored == 0 or candidate.n_scored == 0:
        return RegressionFinding(
            task_type=task_type,
            metric_name=reference.metric_name,
            reference_value=None,
            candidate_value=None,
            reference_ci=None,
            candidate_ci=None,
            delta=None,
            verdict="not_comparable",
            reasoning=(
                f"reference n_scored={reference.n_scored}, candidate n_scored="
                f"{candidate.n_scored}; at least one run has no scorable examples "
                f"for {task_type} (metric_unavailable_reason="
                f"{reference.metric_unavailable_reason or candidate.metric_unavailable_reason!r})."
            ),
        )

    # Binary-correctness tasks compare accuracy; summarization (no binary
    # correctness) falls back to mean_score. Never mix the two metrics.
    ref_value = reference.accuracy if reference.accuracy is not None else reference.mean_score
    cand_value = candidate.accuracy if candidate.accuracy is not None else candidate.mean_score
    if ref_value is None or cand_value is None:
        return RegressionFinding(
            task_type=task_type,
            metric_name=reference.metric_name,
            reference_value=ref_value,
            candidate_value=cand_value,
            reference_ci=reference.confidence_interval,
            candidate_ci=candidate.confidence_interval,
            delta=None,
            verdict="not_comparable",
            reasoning=f"{task_type}: missing a usable summary value on one side.",
        )

    delta = cand_value - ref_value
    ref_ci = reference.confidence_interval
    cand_ci = candidate.confidence_interval

    magnitude_regression = (ref_value - cand_value) >= threshold
    ci_regression = ref_ci is not None and cand_ci is not None and cand_ci.upper < ref_ci.lower

    min_n = min(reference.n_scored, candidate.n_scored)

    if magnitude_regression or ci_regression:
        reasons = []
        if magnitude_regression:
            reasons.append(
                f"point-estimate drop {ref_value - cand_value:.3f} >= threshold {threshold}"
            )
        if ci_regression:
            assert ref_ci is not None and cand_ci is not None  # guaranteed by ci_regression
            reasons.append(
                f"candidate CI [{cand_ci.lower:.3f}, {cand_ci.upper:.3f}] entirely below "
                f"reference CI [{ref_ci.lower:.3f}, {ref_ci.upper:.3f}]"
            )
        return RegressionFinding(
            task_type=task_type,
            metric_name=reference.metric_name,
            reference_value=ref_value,
            candidate_value=cand_value,
            reference_ci=ref_ci,
            candidate_ci=cand_ci,
            delta=delta,
            verdict="regression",
            reasoning=f"{task_type}: " + "; ".join(reasons) + ".",
        )

    if min_n < _MIN_RELIABLE_N:
        return RegressionFinding(
            task_type=task_type,
            metric_name=reference.metric_name,
            reference_value=ref_value,
            candidate_value=cand_value,
            reference_ci=ref_ci,
            candidate_ci=cand_ci,
            delta=delta,
            verdict="inconclusive",
            reasoning=(
                f"{task_type}: no regression rule triggered (delta={delta:.3f}), but "
                f"n_scored={min_n} is below the reliability floor of {_MIN_RELIABLE_N} -- "
                f"this is a smoke-test sample, not evidence of equivalence."
            ),
        )

    return RegressionFinding(
        task_type=task_type,
        metric_name=reference.metric_name,
        reference_value=ref_value,
        candidate_value=cand_value,
        reference_ci=ref_ci,
        candidate_ci=cand_ci,
        delta=delta,
        verdict="no_regression_detected",
        reasoning=(
            f"{task_type}: delta={delta:.3f}, below threshold {threshold}, and candidate CI "
            f"overlaps reference CI -- no regression rule triggered on this sample."
        ),
    )


def compare_runs(
    reference: EvalRunReport, candidate: EvalRunReport, threshold: float
) -> RegressionReport:
    if reference.dataset_version != candidate.dataset_version:
        raise ValueError(
            f"Cannot compare runs on different dataset versions: "
            f"reference={reference.dataset_version!r} candidate={candidate.dataset_version!r}"
        )
    if reference.status != "completed" or candidate.status != "completed":
        raise ValueError(
            "Cannot compare: reference.status="
            f"{reference.status!r} candidate.status={candidate.status!r} "
            "(one or both runs never produced predictions)."
        )

    ref_by_task = {s.task_type: s for s in reference.task_summaries}
    cand_by_task = {s.task_type: s for s in candidate.task_summaries}
    shared_tasks = sorted(set(ref_by_task) & set(cand_by_task))

    findings = [_compare_task(ref_by_task[t], cand_by_task[t], threshold) for t in shared_tasks]

    overall: Literal["regression_detected", "no_regression_detected", "inconclusive"]
    if any(f.verdict == "regression" for f in findings):
        overall = "regression_detected"
    elif any(f.verdict in ("inconclusive", "not_comparable") for f in findings):
        overall = "inconclusive"
    else:
        overall = "no_regression_detected"

    caveats = [
        "Per-task sample sizes in this dataset are small (4 examples/task); treat "
        "'no_regression_detected' as 'nothing detected on this small sample', not "
        "as proof of equivalence.",
        "Similar-looking outputs are never, by themselves, evidence of preserved "
        "quality -- every verdict here comes from the explicit threshold/CI rules "
        "above, applied to measured scores.",
        f"Comparison uses generation_config reference={reference.generation_config} "
        f"candidate={candidate.generation_config}; a non-matching generation config "
        "between runs would make this comparison invalid.",
    ]

    return RegressionReport(
        reference_label=reference.label,
        candidate_label=candidate.label,
        reference_run_id=reference.run_metadata.run_id,
        candidate_run_id=candidate.run_metadata.run_id,
        dataset_version=reference.dataset_version,
        threshold=threshold,
        findings=findings,
        overall_verdict=overall,
        caveats=caveats,
    )
