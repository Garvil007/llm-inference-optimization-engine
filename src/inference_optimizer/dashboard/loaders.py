"""Per-kind loader functions: read one result/report file (plus its
documented companion files, e.g. a baseline report's own
`resource_profile.csv_path`) and return a typed dashboard view. Every
loader is defensive about missing/malformed data -- a missing field
becomes `None` (never a fabricated number), and a missing companion file
means an empty list, not an exception. This is the only file in the
`dashboard` package that touches benchmarking-domain pydantic models
(`BaselineReport`, etc.) directly -- `app.py` never imports those, only
this module's return types.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

from inference_optimizer.dashboard.models import (
    KPISet,
    LatencyDistribution,
    LatencyThroughputPoint,
    ParetoPoint,
    QualityPerformancePoint,
    QuantizationRow,
    ResourceSample,
)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _mean_or_none(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.mean(present) if present else None


class RunView:
    """Normalized view of one Day 6 `baseline` (or Day 9 per-precision
    `quantization`) run report -- both are `BaselineReport`-shaped JSON."""

    def __init__(self, report: dict[str, Any], report_path: Path) -> None:
        self.report = report
        self.report_path = report_path

    @property
    def status(self) -> str | None:
        return self.report.get("status")

    def kpis(self) -> KPISet:
        repeats = self.report.get("repeats") or []
        summaries: list[dict[str, Any]] = []
        for repeat in repeats:
            if not isinstance(repeat, dict):
                continue
            summary = repeat.get("summary")
            if isinstance(summary, dict):
                summaries.append(summary)
        if not summaries:
            return KPISet()

        def metric_p50(field: str) -> list[float | None]:
            return [(s.get(field) or {}).get("p50") for s in summaries]

        latency_p95 = [(s.get("latency_ms") or {}).get("p95") for s in summaries]
        failure_rates: list[float | None] = [s.get("failure_rate") for s in summaries]
        return KPISet(
            throughput_tps=_mean_or_none(metric_p50("throughput_tokens_per_second")),
            ttft_ms=_mean_or_none(metric_p50("ttft_ms")),
            tpot_ms=_mean_or_none(metric_p50("tpot_ms")),
            latency_p95_ms=_mean_or_none(latency_p95),
            failure_rate=_mean_or_none(failure_rates),  # type: ignore[arg-type]
        )

    def latency_distribution(self) -> LatencyDistribution:
        observations_path = self.report_path.with_name(
            self.report_path.name.replace("_report.json", "_observations.jsonl")
        )
        if not observations_path.exists():
            return LatencyDistribution()

        ttft, latency, tpot = [], [], []
        with observations_path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("is_warmup") or not record.get("success"):
                    continue
                if record.get("ttft_ms") is not None:
                    ttft.append(record["ttft_ms"])
                if record.get("latency_ms") is not None:
                    latency.append(record["latency_ms"])
                if record.get("tpot_ms") is not None:
                    tpot.append(record["tpot_ms"])
        return LatencyDistribution(ttft_ms=ttft, latency_ms=latency, tpot_ms=tpot)

    def resource_samples(self) -> list[ResourceSample]:
        profile = self.report.get("resource_profile")
        if not isinstance(profile, dict):
            return []
        csv_path_str = profile.get("csv_path")
        if not csv_path_str:
            return []
        csv_path = Path(csv_path_str)
        if not csv_path.exists():
            return []

        samples: list[ResourceSample] = []
        with csv_path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            start: float | None = None
            for row in reader:
                try:
                    elapsed = float(row["monotonic_seconds"])
                except (KeyError, ValueError):
                    continue
                if start is None:
                    start = elapsed

                def _float_or_none(key: str, _row: dict[str, str] = row) -> float | None:
                    value = _row.get(key)
                    try:
                        return None if value is None or value == "" else float(value)
                    except ValueError:
                        return None

                gpu_available = row.get("gpu_available") == "True"
                samples.append(
                    ResourceSample(
                        elapsed_seconds=elapsed - start,
                        cpu_percent=_float_or_none("system_cpu_percent"),
                        process_rss_mb=_float_or_none("process_rss_mb"),
                        gpu_utilization_percent=(
                            _float_or_none("gpu_utilization_percent") if gpu_available else None
                        ),
                        gpu_memory_used_mb=(
                            _float_or_none("gpu_memory_used_mb") if gpu_available else None
                        ),
                    )
                )
        return samples


def load_run(path: Path) -> RunView | None:
    """Loads a Day 6/9 `BaselineReport`-shaped JSON file (used for both
    `baseline` and `quantization`-per-precision kinds)."""
    data = _read_json(path)
    return RunView(data, path) if data is not None else None


def load_load_test(path: Path) -> list[LatencyThroughputPoint]:
    """Day 10 load-test report -> one point per concurrency/arrival-rate
    run (brief item 5's latency-vs-throughput plot)."""
    data = _read_json(path)
    if data is None:
        return []
    points: list[LatencyThroughputPoint] = []
    for key in ("closed_loop_results", "open_loop_results"):
        for run in data.get(key) or []:
            if not isinstance(run, dict):
                continue
            summary = run.get("summary") or {}
            points.append(
                LatencyThroughputPoint(
                    label=f"c={run.get('concurrency')}"
                    if "concurrency" in run
                    else f"rate={run.get('target_arrival_rate_per_second')}",
                    concurrency=run.get("concurrency"),
                    throughput_tps=(summary.get("throughput_tokens_per_second") or {}).get("p50"),
                    latency_p95_ms=(summary.get("latency_ms") or {}).get("p95"),
                    failure_rate=summary.get("failure_rate"),
                )
            )
    return points


def load_simulator(path: Path) -> list[LatencyThroughputPoint]:
    """Day 15 simulator report -> one point per compared config."""
    data = _read_json(path)
    if data is None:
        return []
    points: list[LatencyThroughputPoint] = []
    for result in data.get("results") or []:
        if not isinstance(result, dict):
            continue
        summary = result.get("summary") or {}
        points.append(
            LatencyThroughputPoint(
                label=str(result.get("label")),
                throughput_tps=result.get("offered_requests_per_second"),
                latency_p95_ms=(summary.get("latency_ms") or {}).get("p95"),
                failure_rate=summary.get("failure_rate"),
            )
        )
    return points


def load_quantization(path: Path) -> list[QuantizationRow]:
    """Day 9's `reports/quantization/comparison.csv`."""
    if not path.exists():
        return []
    rows: list[QuantizationRow] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:

            def _f(key: str, _row: dict[str, str] = row) -> float | None:
                value = _row.get(key)
                try:
                    return None if value is None or value == "" else float(value)
                except ValueError:
                    return None

            rows.append(
                QuantizationRow(
                    experiment_id=row.get("experiment_id", ""),
                    precision_label=row.get("precision_label", ""),
                    backend_type=row.get("backend_type", ""),
                    format_family=row.get("format_family", ""),
                    peak_process_rss_mb=_f("peak_process_rss_mb"),
                    peak_gpu_memory_used_mb=_f("peak_gpu_memory_used_mb"),
                    ttft_ms_p50=_f("ttft_ms_p50"),
                    tpot_ms_p50=_f("tpot_ms_p50"),
                    latency_ms_p95=_f("latency_ms_p95"),
                    throughput_tps_p50=_f("throughput_tps_p50"),
                    confounded_by_backend=row.get("confounded_by_backend") == "True",
                )
            )
    return rows


def load_eval(path: Path) -> list[QualityPerformancePoint]:
    """Day 16/17 eval report -> one point per task type. `throughput_tps`
    is always None here (the eval report has no throughput field) -- the
    caller (app.py) pairs this with an optimizer/quantization throughput
    number for the same label when one exists."""
    data = _read_json(path)
    if data is None:
        return []
    label = str(data.get("label", path.stem))
    points: list[QualityPerformancePoint] = []
    for summary in data.get("task_summaries") or []:
        if not isinstance(summary, dict):
            continue
        points.append(
            QualityPerformancePoint(
                label=label,
                task_type=summary.get("task_type"),
                quality_score=summary.get("mean_score"),
            )
        )
    return points


def load_optimizer(path: Path) -> tuple[list[ParetoPoint], str | None]:
    """Day 14/17 optimizer report -> Pareto frontier points (brief item
    9), read directly from `pareto_frontier` -- never recomputed here.
    Second return value is the recommended candidate id, or None."""
    data = _read_json(path)
    if data is None:
        return [], None

    frontier_ids = {
        entry.get("candidate_id")
        for entry in (data.get("pareto_frontier") or [])
        if isinstance(entry, dict)
    }
    feasible_ids = {
        entry.get("candidate_id")
        for entry in (data.get("ranked_feasible") or [])
        if isinstance(entry, dict)
    }
    points: list[ParetoPoint] = []
    for result in data.get("results") or []:
        if not isinstance(result, dict):
            continue
        spec = result.get("spec") or {}
        candidate_id = spec.get("id")
        aggregate = result.get("aggregate") or {}
        points.append(
            ParetoPoint(
                candidate_id=str(candidate_id),
                throughput_tps=aggregate.get("successful_output_tokens_per_second_mean"),
                latency_p95_ms=aggregate.get("latency_ms_p95_mean"),
                peak_memory_mb=aggregate.get("peak_process_rss_mb_max"),
                on_frontier=candidate_id in frontier_ids,
                feasible=candidate_id in feasible_ids,
            )
        )
    recommendation = data.get("recommendation") or {}
    return points, recommendation.get("candidate_id")


def load_reliability(path: Path) -> list[LatencyThroughputPoint]:
    """Day 18 reliability report -> one point per fault scenario, reused
    as a latency/failure-rate view (brief items 5 and 8 both apply to
    behavior under stress, not only under plain concurrency)."""
    data = _read_json(path)
    if data is None:
        return []
    points: list[LatencyThroughputPoint] = []
    for scenario in data.get("scenarios") or []:
        if not isinstance(scenario, dict):
            continue
        latency = scenario.get("latency_ms") or {}
        points.append(
            LatencyThroughputPoint(
                label=str(scenario.get("scenario")),
                latency_p95_ms=latency.get("p95"),
                failure_rate=scenario.get("failure_rate"),
            )
        )
    return points
