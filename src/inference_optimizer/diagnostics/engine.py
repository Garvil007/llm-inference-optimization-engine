"""Runs every rule in rules.ALL_RULES over a loaded evidence list and
assembles the DiagnosticReport. Deliberately has no logic of its own beyond
sequencing and provenance -- diagnosis vs. configuration-optimization stay
separate, per the Day 13 brief: this module never recommends a configuration
change itself, only the follow-up experiments each rule already names.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from inference_optimizer.diagnostics.models import DiagnosticReport, RunEvidence
from inference_optimizer.diagnostics.rules import ALL_RULES


def run_diagnostics(results_dir: Path, evidence: list[RunEvidence]) -> DiagnosticReport:
    diagnoses = [rule(evidence) for rule in ALL_RULES]
    return DiagnosticReport(
        generated_at=datetime.now(UTC).isoformat(),
        results_dir=str(results_dir),
        evidence_run_count=len(evidence),
        evidence_sources=sorted(f"{run.source_type}:{run.run_id}" for run in evidence),
        diagnoses=diagnoses,
    )
