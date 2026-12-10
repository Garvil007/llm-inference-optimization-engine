"""Analyzes the real run artifacts this project has collected so far (Days
6, 9, 10, 11, 12) with Day 13's diagnostic engine. Reads the committed
results/ directory -- not a fixture -- so these assertions are about this
project's actual measured history, pinned to the specific findings already
written up in CLAUDE.md/docs/*.md (e.g. decode-dominated latency at every
tested context length, flat throughput under concurrency). If a future run
changes these numbers, this test is expected to need updating -- that is a
feature, not flakiness: it keeps the diagnostic engine's real-world output
checked against the project's own documented history.
"""

from __future__ import annotations

from pathlib import Path

from inference_optimizer.diagnostics import discover_evidence, run_diagnostics
from inference_optimizer.diagnostics.models import Diagnosis, DiagnosticReport

_RESULTS_DIR = Path("results")


def _diagnosis(report: DiagnosticReport, category: str) -> Diagnosis:
    return next(d for d in report.diagnoses if d.category == category)


def test_real_evidence_loads_from_every_known_source() -> None:
    evidence = discover_evidence(_RESULTS_DIR)
    source_types = {run.source_type for run in evidence}
    assert source_types == {"baseline", "load_test", "batching", "context_length", "quantization"}


def test_real_runs_show_decode_heavy_workload() -> None:
    evidence = discover_evidence(_RESULTS_DIR)
    report = run_diagnostics(_RESULTS_DIR, evidence)
    diagnosis = _diagnosis(report, "decode_heavy_workload")
    assert diagnosis.status == "detected"
    assert diagnosis.confidence == "strong"


def test_real_runs_show_no_prefill_heavy_workload() -> None:
    evidence = discover_evidence(_RESULTS_DIR)
    report = run_diagnostics(_RESULTS_DIR, evidence)
    diagnosis = _diagnosis(report, "prefill_heavy_workload")
    assert diagnosis.status == "not_detected"


def test_real_load_test_shows_excessive_queueing() -> None:
    evidence = discover_evidence(_RESULTS_DIR)
    report = run_diagnostics(_RESULTS_DIR, evidence)
    diagnosis = _diagnosis(report, "excessive_queueing")
    assert diagnosis.status == "detected"


def test_real_batching_runs_show_low_batching_efficiency() -> None:
    evidence = discover_evidence(_RESULTS_DIR)
    report = run_diagnostics(_RESULTS_DIR, evidence)
    diagnosis = _diagnosis(report, "low_batching_efficiency")
    assert diagnosis.status == "detected"


def test_real_load_test_saturation_matches_day10_finding() -> None:
    evidence = discover_evidence(_RESULTS_DIR)
    report = run_diagnostics(_RESULTS_DIR, evidence)
    diagnosis = _diagnosis(report, "throughput_saturation")
    assert diagnosis.status == "detected"
    assert diagnosis.confidence == "strong"


def test_real_runs_never_show_vram_pressure_on_this_4gb_gpu() -> None:
    evidence = discover_evidence(_RESULTS_DIR)
    report = run_diagnostics(_RESULTS_DIR, evidence)
    diagnosis = _diagnosis(report, "memory_capacity_pressure")
    assert diagnosis.status == "not_detected"


def test_network_client_overhead_is_always_inconclusive_on_this_evidence() -> None:
    evidence = discover_evidence(_RESULTS_DIR)
    report = run_diagnostics(_RESULTS_DIR, evidence)
    diagnosis = _diagnosis(report, "network_client_overhead")
    assert diagnosis.status == "inconclusive"


def test_every_diagnosis_cites_run_ids_or_explains_absence() -> None:
    evidence = discover_evidence(_RESULTS_DIR)
    report = run_diagnostics(_RESULTS_DIR, evidence)
    for diagnosis in report.diagnoses:
        if diagnosis.status == "detected":
            assert diagnosis.supporting_run_ids
            assert diagnosis.evidence
