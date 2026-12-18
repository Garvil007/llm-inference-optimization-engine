"""Day 22 Streamlit dashboard. Run via `python -m inference_optimizer
dashboard` (wraps `streamlit run` on this exact file) or directly with
`streamlit run src/inference_optimizer/dashboard/app.py`.

This module imports ONLY `inference_optimizer.dashboard.*` (the data layer)
and `inference_optimizer.hardware` (Day 2's read-only hardware detector,
for the system-overview panel) from this project's own code -- never
`benchmark/`, `baseline/`, `optimizer/`, etc. directly. That keeps
dashboard code separate from benchmarking logic per the brief: this file
only renders what `dashboard/loaders.py` already parsed from disk.
"""

from __future__ import annotations

import os
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from inference_optimizer.dashboard import (
    ExperimentRef,
    discover_experiments,
    load_eval,
    load_load_test,
    load_optimizer,
    load_quantization,
    load_run,
    load_simulator,
)
from inference_optimizer.dashboard.experiment_client import ExperimentApiClient
from inference_optimizer.hardware import detect_hardware

_DEFAULT_EXPERIMENT_API_URL = os.environ.get("EXPERIMENT_API_BASE_URL", "http://127.0.0.1:8100")
"""Day 24: Docker Compose sets EXPERIMENT_API_BASE_URL=http://experiment-api:8100
(the service's Docker-network DNS name) -- falls back to localhost for a
bare host-run dashboard, same default Day 23 shipped with."""

_NA = "N/A"


def _fmt(value: float | None, suffix: str = "") -> str:
    return f"{value:.2f}{suffix}" if value is not None else _NA


def _system_overview() -> None:
    st.subheader("1. System overview")
    try:
        hardware = detect_hardware()
    except Exception as exc:  # noqa: BLE001 - this panel must never crash the page
        st.error(f"Hardware detection failed: {exc}")
        return

    cols = st.columns(4)
    cols[0].metric("OS", hardware.os_name or _NA)
    cols[1].metric("CPU cores (logical)", hardware.cpu.logical_cores or _NA)
    cols[2].metric("RAM total (GB)", _fmt(hardware.memory.total_gb))
    if hardware.gpu.available:
        cols[3].metric("GPU", hardware.gpu.name or _NA)
    else:
        cols[3].metric("GPU", "not available")
    st.caption(
        "Backend: llama-cpp (pinned llama-cpp-python==0.3.2). Model: "
        "qwen2.5-0.5b-instruct (Q4_K_M GGUF), per configs/baseline.yaml. "
        "Re-run `python -m inference_optimizer hardware-info` for a fresh "
        "reading -- this panel can go stale across sessions, same caveat "
        "as CLAUDE.md's hardware ground-truth section."
    )


def _experiment_selector(experiments: list[ExperimentRef]) -> ExperimentRef | None:
    st.subheader("2. Experiment selector")
    if not experiments:
        st.warning(
            "No experiments found under results/ or reports/. Run a benchmark "
            "command first (e.g. `python -m inference_optimizer baseline "
            "--config configs/baseline.yaml`), then reload this page."
        )
        return None
    labels = [exp.label for exp in experiments]
    chosen_label = st.selectbox("Choose an experiment", labels, index=len(labels) - 1)
    return next(exp for exp in experiments if exp.label == chosen_label)


def _kpi_section(selected: ExperimentRef) -> None:
    st.subheader("3. Key performance indicators")
    if selected.kind not in ("baseline", "quantization"):
        st.info(f"KPIs are shown for baseline/quantization runs, not '{selected.kind}'.")
        return
    run = load_run(selected.path)
    if run is None or run.status != "completed":
        st.warning(f"Run status: {run.status if run else _NA} -- no KPIs to show.")
        return
    kpis = run.kpis()
    cols = st.columns(4)
    cols[0].metric("Throughput (tok/s, p50)", _fmt(kpis.throughput_tps))
    cols[1].metric("TTFT (ms, p50)", _fmt(kpis.ttft_ms))
    cols[2].metric("TPOT (ms, p50)", _fmt(kpis.tpot_ms))
    cols[3].metric("Latency p95 (ms)", _fmt(kpis.latency_p95_ms))


def _latency_distribution_section(selected: ExperimentRef) -> None:
    st.subheader("4. Latency distribution")
    if selected.kind not in ("baseline", "quantization"):
        st.info(f"Shown for baseline/quantization runs only, not {selected.kind!r}")
        return
    run = load_run(selected.path)
    dist = run.latency_distribution() if run else None
    if not dist or not dist.latency_ms:
        st.warning("N/A -- no per-request observations file found for this run.")
        return
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=dist.ttft_ms, name="TTFT (ms)", opacity=0.6))
    fig.add_trace(go.Histogram(x=dist.latency_ms, name="Latency (ms)", opacity=0.6))
    fig.add_trace(go.Histogram(x=dist.tpot_ms, name="TPOT (ms)", opacity=0.6))
    fig.update_layout(barmode="overlay", title="Per-request distributions (warmup excluded)")
    st.plotly_chart(fig, use_container_width=True)


def _latency_throughput_section(experiments: list[ExperimentRef]) -> None:
    st.subheader("5. Latency vs. throughput")
    load_test = next((e for e in experiments if e.kind == "load_test"), None)
    simulator = next((e for e in experiments if e.kind == "simulator"), None)
    points = []
    if load_test:
        points += load_load_test(load_test.path)
    if simulator:
        points += load_simulator(simulator.path)
    if not points:
        st.warning("N/A -- no load_test or simulator reports found.")
        return
    fig = go.Figure(
        data=go.Scatter(
            x=[p.throughput_tps for p in points],
            y=[p.latency_p95_ms for p in points],
            mode="markers+text",
            text=[p.label for p in points],
            textposition="top center",
        )
    )
    fig.update_layout(
        xaxis_title="Throughput (requests/s or tok/s, mixed units -- see point labels)",
        yaxis_title="Latency p95 (ms)",
    )
    st.plotly_chart(fig, use_container_width=True)


def _quantization_section(experiments: list[ExperimentRef]) -> None:
    st.subheader("6. Quantization comparison")
    quant_exp = next((e for e in experiments if e.kind == "quantization"), None)
    if quant_exp is None:
        st.warning("N/A -- no reports/quantization/comparison.csv found.")
        return
    rows = load_quantization(quant_exp.path)
    if not rows:
        st.warning("N/A -- comparison.csv was empty.")
        return
    fig = go.Figure(
        data=go.Bar(
            x=[row.precision_label for row in rows],
            y=[row.throughput_tps_p50 for row in rows],
        )
    )
    fig.update_layout(
        xaxis_title="Precision",
        yaxis_title="Throughput (tok/s, p50)",
        title="Confounded-by-backend candidates are included; see table below",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe([row.model_dump() for row in rows], use_container_width=True)


def _resource_section(selected: ExperimentRef) -> None:
    st.subheader("7. CPU / GPU resource utilization")
    if selected.kind not in ("baseline", "quantization"):
        st.info(f"Resource charts are shown for baseline/quantization runs, not '{selected.kind}'.")
        return
    run = load_run(selected.path)
    samples = run.resource_samples() if run else []
    if not samples:
        st.warning("N/A -- no resource profile recorded for this run (Day 8 profiler).")
        return
    elapsed = [s.elapsed_seconds for s in samples]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=elapsed, y=[s.cpu_percent for s in samples], name="CPU %"))
    fig.add_trace(
        go.Scatter(x=elapsed, y=[s.process_rss_mb for s in samples], name="Process RSS (MB)")
    )
    if any(s.gpu_utilization_percent is not None for s in samples):
        fig.add_trace(
            go.Scatter(
                x=elapsed,
                y=[s.gpu_utilization_percent for s in samples],
                name="GPU %  (device-wide, not process-level)",
            )
        )
    fig.update_layout(xaxis_title="Elapsed seconds")
    st.plotly_chart(fig, use_container_width=True)


def _quality_vs_performance_section(experiments: list[ExperimentRef]) -> None:
    st.subheader("8. Quality vs. performance")
    eval_exps = [e for e in experiments if e.kind == "eval"]
    if not eval_exps:
        st.warning("N/A -- no eval reports found.")
        return
    quant_exp = next((e for e in experiments if e.kind == "quantization"), None)
    throughput_by_label = {}
    if quant_exp:
        for row in load_quantization(quant_exp.path):
            throughput_by_label[row.experiment_id] = row.throughput_tps_p50

    fig = go.Figure()
    for exp in eval_exps:
        points = load_eval(exp.path)
        if not points:
            continue
        label = points[0].label
        throughput = throughput_by_label.get(label)
        fig.add_trace(
            go.Scatter(
                x=[throughput] * len(points),
                y=[p.quality_score for p in points],
                mode="markers+text",
                text=[p.task_type for p in points],
                name=label,
            )
        )
    fig.update_layout(
        xaxis_title="Throughput (tok/s, p50) -- N/A plotted at x=None when no match exists",
        yaxis_title="Quality score (task-specific metric, 0-1)",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Quality scores are not comparable across task types (different metrics: "
        "exact match, ROUGE-L, test-pass-rate). Each point is one eval run's task."
    )


def _pareto_section(experiments: list[ExperimentRef]) -> None:
    st.subheader("9. Pareto frontier")
    optimizer_exps = [e for e in experiments if e.kind == "optimizer"]
    if not optimizer_exps:
        st.warning("N/A -- no optimizer reports found.")
        return
    chosen = st.selectbox(
        "Optimizer report", [e.label for e in optimizer_exps], key="pareto_select"
    )
    exp = next(e for e in optimizer_exps if e.label == chosen)
    points, recommended_id = load_optimizer(exp.path)
    if not points:
        st.warning("N/A -- optimizer report had no results.")
        return
    fig = go.Figure()
    for feasible_flag, name in ((True, "feasible"), (False, "infeasible")):
        subset = [p for p in points if p.feasible == feasible_flag]
        if not subset:
            continue
        symbols = ["star" if p.on_frontier else "circle" for p in subset]
        fig.add_trace(
            go.Scatter(
                x=[p.throughput_tps for p in subset],
                y=[p.latency_p95_ms for p in subset],
                mode="markers",
                name=name,
                marker={"symbol": symbols, "size": 12},
                text=[p.candidate_id for p in subset],
            )
        )
    fig.update_layout(
        xaxis_title="Throughput (tok/s)",
        yaxis_title="Latency p95 (s -- see docs/optimizer.md units note)",
        title="Star markers = on the Pareto frontier",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Recommended candidate: {recommended_id or _NA}")


def _export_section(experiments: list[ExperimentRef]) -> None:
    st.subheader("10. Exportable results and reports")
    candidates = [
        Path("WEEK3_REPORT.md"),
        Path("reports/week3/validation_report.json"),
        Path("reports/optimizer/optimizer_report.json"),
        Path("reports/quantization/findings.md"),
        Path("reports/reliability/findings.md"),
    ]
    found_any = False
    for path in candidates:
        if not path.exists():
            continue
        found_any = True
        st.download_button(
            label=f"Download {path}",
            data=path.read_bytes(),
            file_name=path.name,
        )
    if not found_any:
        st.warning("N/A -- none of the known report files exist yet.")
    if experiments:
        selected_raw = experiments[-1]
        st.download_button(
            label=f"Download raw: {selected_raw.path}",
            data=selected_raw.path.read_bytes(),
            file_name=selected_raw.path.name,
        )


def _live_experiments_section() -> None:
    """Day 23: talks to the experiment management API over HTTP only
    (ExperimentApiClient) -- never imports experiment_api/backends/
    benchmark modules directly. Shows "experiment API unavailable" rather
    than crashing when that service isn't running (it is a separate
    process, started via `python -m inference_optimizer experiment-api`)."""
    st.subheader("Live experiments (Day 23 experiment management API)")
    base_url = st.text_input("Experiment API base URL", value=_DEFAULT_EXPERIMENT_API_URL)
    client = ExperimentApiClient(base_url)

    ok, reason, configs = client.list_experiment_configs()
    if not ok:
        st.warning(f"Experiment API unavailable at {base_url}: {reason}")
        return

    rec_ok, _rec_reason, recommended = client.get_recommended_config()
    if rec_ok and recommended and recommended.get("available"):
        st.info(
            f"Recommended config: {recommended.get('candidate_id')} "
            f"({_fmt(recommended.get('successful_output_tokens_per_second'))} tok/s, "
            f"p95={_fmt(recommended.get('latency_ms_p95'))}ms) -- "
            f"{recommended.get('rationale', _NA)}"
        )

    with st.form("start_experiment_form"):
        options = {f"{c['experiment_type']}: {c['config_path']}": c for c in configs}
        choice = st.selectbox("Experiment config", list(options) or [_NA])
        submitted = st.form_submit_button("Start experiment")
        if submitted and options:
            selected_config = options[choice]
            start_ok, start_reason, record = client.start_experiment(
                selected_config["experiment_type"], selected_config["config_path"]
            )
            if start_ok and record:
                st.success(f"Started experiment {record['experiment_id']}")
            else:
                st.error(f"Failed to start experiment: {start_reason}")

    exp_ok, exp_reason, experiments_live = client.list_experiments()
    if not exp_ok:
        st.warning(f"Could not list experiments: {exp_reason}")
        return
    if not experiments_live:
        st.caption("No experiments started via this API yet.")
        return

    for record in experiments_live:
        cols = st.columns([3, 1, 1])
        cols[0].write(
            f"**{record['experiment_id']}** ({record['experiment_type']}) -- "
            f"{record['status']}"
        )
        if record["status"] in ("queued", "running"):
            if cols[1].button("Cancel", key=f"cancel_{record['experiment_id']}"):
                client.cancel_experiment(record["experiment_id"])
                st.rerun()
        elif record["status"] == "completed":
            if cols[1].button("Metrics", key=f"metrics_{record['experiment_id']}"):
                metrics_ok, _metrics_reason, metrics = client.get_metrics(record["experiment_id"])
                if metrics_ok and metrics:
                    st.json(metrics.get("metrics", {}))


def main() -> None:
    st.set_page_config(page_title="LLM Inference Optimization Engine", layout="wide")
    st.title("LLM Inference Optimization Engine -- Dashboard")
    st.caption(
        "Reads only already-written result/report files under results/ and "
        "reports/ (there is no experiment database in this project -- see "
        "dashboard/__init__.py's docstring). Never runs a benchmark itself."
    )

    experiments = discover_experiments(Path("."))
    _system_overview()
    selected = _experiment_selector(experiments)

    if selected is not None:
        _kpi_section(selected)
        _latency_distribution_section(selected)
    _latency_throughput_section(experiments)
    _quantization_section(experiments)
    if selected is not None:
        _resource_section(selected)
    _quality_vs_performance_section(experiments)
    _pareto_section(experiments)
    _live_experiments_section()
    _export_section(experiments)


if __name__ == "__main__":
    main()
