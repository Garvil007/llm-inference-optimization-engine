"""Builds RunEvidence from real, already-written report artifacts.

Each `extract_from_*` function reads exactly the fields a prior day's report
schema actually defines (see baseline/models.py, loadtest/models.py,
batching/models.py, context_length/models.py) -- nothing here recomputes or
re-estimates a metric those days didn't already produce. `_resource_stats`
is the one place this module computes something new: a mean/max over a run's
Day 8 `*_resource_samples.csv`, since the report JSON itself only stores the
profiler's own sampling overhead (profiler/models.py's OverheadSummary), not
usage aggregates.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from inference_optimizer.diagnostics.models import ResourceStats, RunEvidence

_RESOURCE_COLUMNS = (
    "system_cpu_percent",
    "process_cpu_percent",
    "gpu_utilization_percent",
    "gpu_memory_used_mb",
    "process_rss_mb",
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resource_stats(csv_path: str | None, base_dir: Path) -> ResourceStats | None:
    """Reads a run's resource_samples.csv (path as stored in its report JSON,
    resolved relative to base_dir since these projects' stored paths are
    repo-relative) and aggregates the columns rules.py needs. Returns None
    when the file is missing rather than fabricating zeros."""
    if csv_path is None:
        return None
    resolved = Path(csv_path)
    if not resolved.is_absolute():
        resolved = base_dir / csv_path
    if not resolved.exists():
        return None

    columns: dict[str, list[float]] = {name: [] for name in _RESOURCE_COLUMNS}
    sample_count = 0
    with resolved.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sample_count += 1
            for name in _RESOURCE_COLUMNS:
                raw = row.get(name)
                if raw:
                    try:
                        columns[name].append(float(raw))
                    except ValueError:
                        continue

    def _mean(name: str) -> float | None:
        values = columns[name]
        return sum(values) / len(values) if values else None

    def _max(name: str) -> float | None:
        values = columns[name]
        return max(values) if values else None

    return ResourceStats(
        sample_count=sample_count,
        system_cpu_percent_mean=_mean("system_cpu_percent"),
        process_cpu_percent_mean=_mean("process_cpu_percent"),
        gpu_utilization_percent_mean=_mean("gpu_utilization_percent"),
        gpu_memory_used_mb_max=_max("gpu_memory_used_mb"),
        process_rss_mb_max=_max("process_rss_mb"),
    )


def extract_from_baseline_report(path: Path, *, group_key: str = "baseline") -> RunEvidence | None:
    """Builds one RunEvidence from a Day 6 BaselineReport (reused as-is by
    Day 9's quantization runs). Averages across repeats when there is more
    than one, same way the Day 6/9 findings documents already do."""
    data = _load_json(path)
    if data.get("status") != "completed":
        return None
    repeats = data.get("repeats", [])
    if not repeats:
        return None

    def _stat(metric: str, field: str) -> float | None:
        values = [
            r["summary"][metric][field]
            for r in repeats
            if r["summary"][metric].get(field) is not None
        ]
        return sum(values) / len(values) if values else None

    run_metadata = data["run_metadata"]
    hardware = run_metadata.get("hardware", {})
    resource_profile = data.get("resource_profile")
    base_dir = Path.cwd()

    return RunEvidence(
        run_id=run_metadata["run_id"],
        source_type="baseline",
        source_path=str(path),
        group_key=group_key,
        backend_type=run_metadata.get("backend_config_snapshot", {}).get("backend_type"),
        concurrency=1,
        ttft_ms_p50=_stat("ttft_ms", "p50"),
        tpot_ms_p50=_stat("tpot_ms", "p50"),
        latency_ms_p50=_stat("latency_ms", "p50"),
        latency_ms_p95=_stat("latency_ms", "p95"),
        throughput_tokens_per_second_p50=_stat("throughput_tokens_per_second", "p50"),
        failure_rate=(
            sum(r["summary"]["failure_rate"] for r in repeats) / len(repeats) if repeats else None
        ),
        gpu_vram_total_mb=hardware.get("gpu", {}).get("vram_total_mb"),
        system_ram_total_gb=hardware.get("memory", {}).get("total_gb"),
        resource_stats=_resource_stats(
            resource_profile.get("csv_path") if resource_profile else None, base_dir
        ),
    )


def extract_from_load_test_report(path: Path) -> list[RunEvidence]:
    """One RunEvidence per closed-loop concurrency level, plus one per
    open-loop arrival rate. Day 10's load-test engine has no Day 8 profiler
    wired in, so resource_stats is always None here -- reported as missing,
    never backfilled from another run."""
    data = _load_json(path)
    saturation = data.get("saturation", {})
    evidence: list[RunEvidence] = []
    for result in data.get("closed_loop_results", []):
        summary = result["summary"]
        evidence.append(
            RunEvidence(
                run_id=f"load_test:concurrency_{result['concurrency']}",
                source_type="load_test",
                source_path=str(path),
                group_key="load_test_closed_loop",
                concurrency=result["concurrency"],
                ttft_ms_p50=summary["ttft_ms"].get("p50"),
                tpot_ms_p50=summary["tpot_ms"].get("p50"),
                latency_ms_p95=summary["latency_ms"].get("p95"),
                throughput_tokens_per_second_p50=summary["throughput_tokens_per_second"].get(
                    "p50"
                ),
                achieved_throughput_requests_per_second=summary[
                    "achieved_throughput_requests_per_second"
                ],
                failure_rate=summary["failure_rate"],
                empty_output_responses=summary["empty_output_responses"],
                saturation_observed=saturation.get("observed"),
                saturation_detail=saturation.get("detail"),
            )
        )
    for result in data.get("open_loop_results", []):
        outcomes = result.get("outcomes", [])
        waits = sorted(
            o["queue_wait_ms"] for o in outcomes if o.get("queue_wait_ms") is not None
        )
        p95_wait = waits[int(0.95 * (len(waits) - 1))] if waits else None
        summary = result["summary"]
        evidence.append(
            RunEvidence(
                run_id=f"load_test:arrival_rate_{result['target_arrival_rate_per_second']}",
                source_type="load_test",
                source_path=str(path),
                group_key="load_test_open_loop",
                ttft_ms_p50=summary["ttft_ms"].get("p50"),
                latency_ms_p95=summary["latency_ms"].get("p95"),
                achieved_throughput_requests_per_second=summary[
                    "achieved_throughput_requests_per_second"
                ],
                failure_rate=summary["failure_rate"],
                empty_output_responses=summary["empty_output_responses"],
                queue_wait_ms_p95=p95_wait,
                saturation_observed=saturation.get("observed"),
                saturation_detail=saturation.get("detail"),
            )
        )
    return evidence


def extract_from_batching_report(path: Path) -> list[RunEvidence]:
    """One RunEvidence per BatchingComparisonRow, grouped by experiment_id so
    rules.py can compare concurrency levels within the same configuration."""
    data = _load_json(path)
    base_dir = Path.cwd()
    resource_csv_by_experiment = {
        result["spec"]["id"]: (
            result.get("resource_profile", {}).get("csv_path")
            if result.get("resource_profile")
            else None
        )
        for result in data.get("results", [])
    }
    evidence: list[RunEvidence] = []
    for row in data.get("comparison_rows", []):
        evidence.append(
            RunEvidence(
                run_id=f"batching:{row['experiment_id']}:concurrency_{row['concurrency']}",
                source_type="batching",
                source_path=str(path),
                group_key=row["experiment_id"],
                backend_type=row.get("backend_type"),
                concurrency=row["concurrency"],
                ttft_ms_p50=row.get("ttft_ms_p50"),
                tpot_ms_p50=row.get("tpot_ms_p50"),
                latency_ms_p95=row.get("latency_ms_p95"),
                achieved_throughput_requests_per_second=row.get(
                    "achieved_throughput_requests_per_second"
                ),
                failure_rate=row.get("failure_rate"),
                empty_output_responses=row.get("empty_output_responses"),
                resource_stats=_resource_stats(
                    resource_csv_by_experiment.get(row["experiment_id"]), base_dir
                ),
            )
        )
    return evidence


def extract_from_context_length_report(path: Path) -> list[RunEvidence]:
    """One RunEvidence per ContextLengthComparisonRow, grouped so rules.py
    can see the whole input-length sweep together."""
    data = _load_json(path)
    base_dir = Path.cwd()
    resource_csv_by_experiment = {
        result["spec"]["id"]: (
            result.get("resource_profile", {}).get("csv_path")
            if result.get("resource_profile")
            else None
        )
        for result in data.get("results", [])
    }
    evidence: list[RunEvidence] = []
    for row in data.get("comparison_rows", []):
        evidence.append(
            RunEvidence(
                run_id=f"context_length:{row['experiment_id']}",
                source_type="context_length",
                source_path=str(path),
                group_key="context_length",
                concurrency=row.get("concurrency"),
                ttft_ms_p50=row.get("ttft_ms_p50"),
                tpot_ms_p50=row.get("tpot_ms_p50"),
                achieved_throughput_requests_per_second=row.get(
                    "throughput_requests_per_second"
                ),
                failure_rate=row.get("throughput_failure_rate"),
                decode_fraction=row.get("decode_fraction"),
                estimated_prefill_ms=row.get("estimated_prefill_ms"),
                estimated_decode_total_ms=row.get("estimated_decode_total_ms"),
                resource_stats=_resource_stats(
                    resource_csv_by_experiment.get(row["experiment_id"]), base_dir
                ),
            )
        )
    return evidence


def discover_evidence(results_dir: Path) -> list[RunEvidence]:
    """Scans results_dir for every completed-run artifact this project's
    prior days write, and builds the flattened evidence list rules.py
    consumes. Silently skips a source whose expected file(s) don't exist
    (e.g. no quantization run has been done on this machine yet) -- that
    absence is surfaced later via DiagnosticReport.evidence_sources /
    "inconclusive" statuses, never treated as an error."""
    evidence: list[RunEvidence] = []

    baseline_dir = results_dir / "baseline"
    if baseline_dir.is_dir():
        for report_path in sorted(baseline_dir.glob("*_report.json")):
            result = extract_from_baseline_report(report_path)
            if result is not None:
                evidence.append(result)

    load_test_path = results_dir / "load_test" / "load_test_report.json"
    if load_test_path.is_file():
        evidence.extend(extract_from_load_test_report(load_test_path))

    batching_path = results_dir / "batching" / "batching_matrix_report.json"
    if batching_path.is_file():
        evidence.extend(extract_from_batching_report(batching_path))

    context_length_path = results_dir / "context_length" / "context_length_report.json"
    if context_length_path.is_file():
        evidence.extend(extract_from_context_length_report(context_length_path))

    quantization_dir = results_dir / "quantization"
    if quantization_dir.is_dir():
        for precision_dir in sorted(p for p in quantization_dir.iterdir() if p.is_dir()):
            for report_path in sorted(precision_dir.glob("*_report.json")):
                result = extract_from_baseline_report(
                    report_path, group_key=f"quantization:{precision_dir.name}"
                )
                if result is not None:
                    result.source_type = "quantization"
                    evidence.append(result)

    return evidence
