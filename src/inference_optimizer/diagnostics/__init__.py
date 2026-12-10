"""Day 13: rule-based inference bottleneck diagnostic engine.

Public API: discover_evidence() loads real run artifacts under a results
directory into RunEvidence, run_diagnostics() applies every rule in
rules.ALL_RULES to produce a DiagnosticReport, write_report_json() persists
it. See rules.py for the diagnostic categories and their evidence policy.
"""

from __future__ import annotations

from inference_optimizer.diagnostics.engine import run_diagnostics
from inference_optimizer.diagnostics.evidence import discover_evidence
from inference_optimizer.diagnostics.models import (
    Diagnosis,
    DiagnosticReport,
    EvidenceRef,
    ResourceStats,
    RunEvidence,
)
from inference_optimizer.diagnostics.persistence import write_report_json
from inference_optimizer.diagnostics.rules import ALL_RULES

__all__ = [
    "ALL_RULES",
    "Diagnosis",
    "DiagnosticReport",
    "EvidenceRef",
    "ResourceStats",
    "RunEvidence",
    "discover_evidence",
    "run_diagnostics",
    "write_report_json",
]
