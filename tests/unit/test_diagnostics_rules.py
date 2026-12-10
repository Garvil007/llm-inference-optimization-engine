"""Deterministic unit tests for every Day 13 diagnostic rule, against
fixture-labeled synthetic RunEvidence -- never claimed as a real measurement,
same convention as test_context_length_comparison.py. Each rule gets a
detected case, a not_detected case, and (where applicable) an inconclusive
(no-evidence) case.
"""

from __future__ import annotations

from inference_optimizer.diagnostics.models import ResourceStats, RunEvidence
from inference_optimizer.diagnostics.rules import (
    rule_cpu_bound_processing,
    rule_decode_heavy_workload,
    rule_excessive_queueing,
    rule_gpu_compute_saturation,
    rule_low_batching_efficiency,
    rule_memory_capacity_pressure,
    rule_network_client_overhead,
    rule_prefill_heavy_workload,
    rule_throughput_saturation,
)


def _run(**kwargs: object) -> RunEvidence:
    defaults: dict[str, object] = {
        "run_id": "fixture",
        "source_type": "baseline",
        "source_path": "fixture.json",
        "group_key": "fixture",
    }
    defaults.update(kwargs)
    return RunEvidence(**defaults)  # type: ignore[arg-type]


# -- memory_capacity_pressure -------------------------------------------------


def test_memory_pressure_inconclusive_with_no_evidence() -> None:
    diagnosis = rule_memory_capacity_pressure([_run(run_id="r1")])
    assert diagnosis.status == "inconclusive"


def test_memory_pressure_not_detected_when_ratio_low() -> None:
    evidence = [
        _run(
            run_id="r1",
            gpu_vram_total_mb=4096.0,
            resource_stats=ResourceStats(sample_count=1, gpu_memory_used_mb_max=500.0),
        )
    ]
    diagnosis = rule_memory_capacity_pressure(evidence)
    assert diagnosis.status == "not_detected"


def test_memory_pressure_detected_weak_without_second_signal() -> None:
    evidence = [
        _run(
            run_id="r1",
            gpu_vram_total_mb=4096.0,
            failure_rate=0.0,
            resource_stats=ResourceStats(sample_count=1, gpu_memory_used_mb_max=3600.0),
        )
    ]
    diagnosis = rule_memory_capacity_pressure(evidence)
    assert diagnosis.status == "detected"
    assert diagnosis.confidence == "weak"


def test_memory_pressure_detected_moderate_with_failure_signal() -> None:
    evidence = [
        _run(
            run_id="r1",
            gpu_vram_total_mb=4096.0,
            failure_rate=0.2,
            resource_stats=ResourceStats(sample_count=1, gpu_memory_used_mb_max=3600.0),
        )
    ]
    diagnosis = rule_memory_capacity_pressure(evidence)
    assert diagnosis.status == "detected"
    assert diagnosis.confidence == "moderate"


# -- gpu_compute_saturation ---------------------------------------------------


def test_gpu_saturation_inconclusive_with_no_evidence() -> None:
    diagnosis = rule_gpu_compute_saturation([_run(run_id="r1")])
    assert diagnosis.status == "inconclusive"


def test_gpu_saturation_not_detected_when_util_low() -> None:
    evidence = [
        _run(
            run_id="r1",
            resource_stats=ResourceStats(sample_count=1, gpu_utilization_percent_mean=20.0),
        )
    ]
    diagnosis = rule_gpu_compute_saturation(evidence)
    assert diagnosis.status == "not_detected"


def test_gpu_saturation_detected_moderate_with_plateau_signal() -> None:
    evidence = [
        _run(
            run_id="r1",
            group_key="sweep",
            concurrency=1,
            achieved_throughput_requests_per_second=5.0,
            resource_stats=ResourceStats(sample_count=1, gpu_utilization_percent_mean=90.0),
        ),
        _run(
            run_id="r2",
            group_key="sweep",
            concurrency=2,
            achieved_throughput_requests_per_second=5.0,
            resource_stats=ResourceStats(sample_count=1, gpu_utilization_percent_mean=90.0),
        ),
    ]
    diagnosis = rule_gpu_compute_saturation(evidence)
    assert diagnosis.status == "detected"
    assert diagnosis.confidence == "moderate"


# -- cpu_bound_processing ------------------------------------------------------


def test_cpu_bound_inconclusive_with_no_evidence() -> None:
    diagnosis = rule_cpu_bound_processing([_run(run_id="r1")])
    assert diagnosis.status == "inconclusive"


def test_cpu_bound_not_detected_when_cpu_low() -> None:
    evidence = [
        _run(
            run_id="r1",
            resource_stats=ResourceStats(
                sample_count=1, system_cpu_percent_mean=10.0, gpu_utilization_percent_mean=5.0
            ),
        )
    ]
    diagnosis = rule_cpu_bound_processing(evidence)
    assert diagnosis.status == "not_detected"


def test_cpu_bound_detected_strong_when_cpu_very_high_and_gpu_idle() -> None:
    evidence = [
        _run(
            run_id="r1",
            resource_stats=ResourceStats(
                sample_count=1, system_cpu_percent_mean=90.0, gpu_utilization_percent_mean=3.0
            ),
        )
    ]
    diagnosis = rule_cpu_bound_processing(evidence)
    assert diagnosis.status == "detected"
    assert diagnosis.confidence == "strong"


def test_cpu_bound_detected_moderate_when_cpu_moderately_high() -> None:
    evidence = [
        _run(
            run_id="r1",
            resource_stats=ResourceStats(
                sample_count=1, system_cpu_percent_mean=65.0, gpu_utilization_percent_mean=10.0
            ),
        )
    ]
    diagnosis = rule_cpu_bound_processing(evidence)
    assert diagnosis.status == "detected"
    assert diagnosis.confidence == "moderate"


# -- prefill/decode-heavy workload --------------------------------------------


def test_prefill_heavy_inconclusive_with_no_evidence() -> None:
    diagnosis = rule_prefill_heavy_workload([_run(run_id="r1")])
    assert diagnosis.status == "inconclusive"


def test_prefill_heavy_not_detected_for_decode_dominated_runs() -> None:
    evidence = [_run(run_id="r1", decode_fraction=0.9)]
    diagnosis = rule_prefill_heavy_workload(evidence)
    assert diagnosis.status == "not_detected"


def test_prefill_heavy_detected_for_prefill_dominated_run() -> None:
    evidence = [_run(run_id="r1", decode_fraction=0.2)]
    diagnosis = rule_prefill_heavy_workload(evidence)
    assert diagnosis.status == "detected"


def test_decode_heavy_detected_strong_for_consistent_runs() -> None:
    evidence = [_run(run_id=f"r{i}", decode_fraction=0.9) for i in range(5)]
    diagnosis = rule_decode_heavy_workload(evidence)
    assert diagnosis.status == "detected"
    assert diagnosis.confidence == "strong"


def test_decode_heavy_not_detected_for_prefill_dominated_runs() -> None:
    evidence = [_run(run_id="r1", decode_fraction=0.2)]
    diagnosis = rule_decode_heavy_workload(evidence)
    assert diagnosis.status == "not_detected"


# -- excessive_queueing --------------------------------------------------------


def test_queueing_inconclusive_without_sweep() -> None:
    diagnosis = rule_excessive_queueing([_run(run_id="r1")])
    assert diagnosis.status == "inconclusive"


def test_queueing_detected_when_latency_grows_and_throughput_flat() -> None:
    evidence = [
        _run(
            run_id="c1",
            group_key="load_test_closed_loop",
            concurrency=1,
            latency_ms_p95=100.0,
            achieved_throughput_requests_per_second=5.0,
        ),
        _run(
            run_id="c2",
            group_key="load_test_closed_loop",
            concurrency=16,
            latency_ms_p95=1200.0,
            achieved_throughput_requests_per_second=5.5,
        ),
    ]
    diagnosis = rule_excessive_queueing(evidence)
    assert diagnosis.status == "detected"


def test_queueing_not_detected_when_throughput_scales() -> None:
    evidence = [
        _run(
            run_id="c1",
            group_key="load_test_closed_loop",
            concurrency=1,
            latency_ms_p95=100.0,
            achieved_throughput_requests_per_second=5.0,
        ),
        _run(
            run_id="c2",
            group_key="load_test_closed_loop",
            concurrency=16,
            latency_ms_p95=110.0,
            achieved_throughput_requests_per_second=70.0,
        ),
    ]
    diagnosis = rule_excessive_queueing(evidence)
    assert diagnosis.status == "not_detected"


# -- low_batching_efficiency ---------------------------------------------------


def test_batching_efficiency_inconclusive_without_batching_sweep() -> None:
    diagnosis = rule_low_batching_efficiency([_run(run_id="r1", source_type="load_test")])
    assert diagnosis.status == "inconclusive"


def test_batching_efficiency_detected_when_flat() -> None:
    evidence = [
        _run(
            run_id="b1",
            source_type="batching",
            group_key="exp1",
            concurrency=1,
            achieved_throughput_requests_per_second=3.0,
        ),
        _run(
            run_id="b2",
            source_type="batching",
            group_key="exp1",
            concurrency=8,
            achieved_throughput_requests_per_second=3.5,
        ),
    ]
    diagnosis = rule_low_batching_efficiency(evidence)
    assert diagnosis.status == "detected"
    assert diagnosis.confidence == "strong"


def test_batching_efficiency_not_detected_when_throughput_scales() -> None:
    evidence = [
        _run(
            run_id="b1",
            source_type="batching",
            group_key="exp1",
            concurrency=1,
            achieved_throughput_requests_per_second=3.0,
        ),
        _run(
            run_id="b2",
            source_type="batching",
            group_key="exp1",
            concurrency=8,
            achieved_throughput_requests_per_second=20.0,
        ),
    ]
    diagnosis = rule_low_batching_efficiency(evidence)
    assert diagnosis.status == "not_detected"


# -- throughput_saturation ------------------------------------------------------


def test_throughput_saturation_inconclusive_without_load_test() -> None:
    diagnosis = rule_throughput_saturation([_run(run_id="r1", source_type="baseline")])
    assert diagnosis.status == "inconclusive"


def test_throughput_saturation_detected_when_observed() -> None:
    evidence = [
        _run(
            run_id="l1",
            source_type="load_test",
            saturation_observed=True,
            saturation_detail="plateau at concurrency 2",
        )
    ]
    diagnosis = rule_throughput_saturation(evidence)
    assert diagnosis.status == "detected"
    assert diagnosis.confidence == "strong"


def test_throughput_saturation_not_detected_when_unobserved() -> None:
    evidence = [_run(run_id="l1", source_type="load_test", saturation_observed=False)]
    diagnosis = rule_throughput_saturation(evidence)
    assert diagnosis.status == "not_detected"


# -- network_client_overhead: always inconclusive by design --------------------


def test_network_overhead_always_inconclusive() -> None:
    diagnosis = rule_network_client_overhead([_run(run_id="r1")])
    assert diagnosis.status == "inconclusive"
    assert diagnosis.recommended_experiments
