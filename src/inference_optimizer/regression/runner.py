"""Top-level entry point: load a baseline and candidate BaselineReport JSON
file (as written by `python -m inference_optimizer baseline`), compare them,
and write Markdown + JSON regression reports to output_dir.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from inference_optimizer.baseline.models import BaselineReport
from inference_optimizer.exceptions import ConfigurationError
from inference_optimizer.regression.comparator import compare_runs
from inference_optimizer.regression.config import RegressionThresholds
from inference_optimizer.regression.models import RegressionReport
from inference_optimizer.regression.render import render_json, render_markdown


def _load_baseline_report(path: Path) -> BaselineReport:
    if not path.exists():
        raise ConfigurationError(f"Baseline report file not found: {path}")
    try:
        return BaselineReport.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid baseline report at {path}: {exc}") from exc


def run_regression_check(
    baseline_report_path: Path,
    candidate_report_path: Path,
    thresholds: RegressionThresholds,
    output_dir: Path | None = None,
) -> RegressionReport:
    baseline = _load_baseline_report(baseline_report_path)
    candidate = _load_baseline_report(candidate_report_path)

    report = compare_runs(baseline, candidate, thresholds)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "regression_report.json").write_text(render_json(report), encoding="utf-8")
        (output_dir / "regression_report.md").write_text(render_markdown(report), encoding="utf-8")

    return report
