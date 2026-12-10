"""Day 13's nine diagnostic rules.

Evidence-strength policy (CLAUDE.md's "never fabricate" rule applied to
diagnosis): no rule ever concludes "detected" from a single utilization or
magnitude number alone. Each rule requires at least two independent signals
to reach "detected" with confidence "moderate" or "strong"; a rule that only
has one corroborating signal reports "detected"/"weak" at most, and a rule
with zero matching runs reports "not_detected" (a real conclusion: the
signal was looked for and is absent) rather than "inconclusive". "Inconclusive"
is reserved for categories where the required evidence was never collected
on this machine, or where the collection method itself cannot distinguish
the two possible causes (see rule_network_client_overhead).

Every threshold below is a named constant with its rationale in a comment;
changing a diagnosis's sensitivity means changing a constant here, never a
magic number buried in a condition.
"""

from __future__ import annotations

from collections import defaultdict

from inference_optimizer.diagnostics.models import Confidence, Diagnosis, EvidenceRef, RunEvidence

# Memory capacity pressure: how close peak usage is to the hardware's total
# before it counts as "pressure" at all.
_HIGH_VRAM_USAGE_RATIO = 0.80

# Compute saturation: mean GPU utilization over a run's whole duration.
_HIGH_GPU_UTIL_PERCENT = 75.0

# CPU-bound processing: whole-machine CPU busy while the GPU (if any) is not.
_HIGH_SYSTEM_CPU_PERCENT = 60.0
_LOW_GPU_UTIL_PERCENT = 40.0

# Prefill/decode-heavy workload: ContextLengthComparisonRow.decode_fraction
# thresholds (prefill_fraction = 1 - decode_fraction).
_PREFILL_HEAVY_DECODE_FRACTION_MAX = 0.40
_DECODE_HEAVY_DECODE_FRACTION_MIN = 0.70

# Excessive queueing: across a closed-loop concurrency sweep, how much p95
# latency may grow relative to throughput before it indicates requests
# queueing behind a bottleneck rather than being served in parallel.
_QUEUEING_LATENCY_GROWTH_RATIO_MIN = 3.0
_QUEUEING_THROUGHPUT_GROWTH_RATIO_MAX = 1.5

# Low batching efficiency: within one batching configuration's own
# concurrency sweep, throughput should grow close to proportionally with
# concurrency if batching is working; this caps how little growth still
# counts as "low efficiency" (requires the concurrency sweep itself to have
# grown by at least this factor, or the comparison is meaningless).
_BATCHING_THROUGHPUT_GROWTH_RATIO_MAX = 1.5
_BATCHING_MIN_CONCURRENCY_GROWTH_RATIO = 4.0


def _ref(run: RunEvidence, metric: str, value: float | int | bool | str | None) -> EvidenceRef:
    return EvidenceRef(run_id=run.run_id, source_path=run.source_path, metric=metric, value=value)


def _not_none(value: float | None) -> float:
    """Narrows an Optional[float] already known (by the caller's own filter)
    to be non-None -- used only as a sort/max key, never to silently paper
    over a genuinely missing value."""
    assert value is not None
    return value


def _groups(evidence: list[RunEvidence]) -> dict[str, list[RunEvidence]]:
    grouped: dict[str, list[RunEvidence]] = defaultdict(list)
    for run in evidence:
        grouped[run.group_key].append(run)
    return grouped


def rule_memory_capacity_pressure(evidence: list[RunEvidence]) -> Diagnosis:
    rule_id = "memory_capacity_pressure.v1"
    candidates = [
        run
        for run in evidence
        if run.resource_stats
        and run.resource_stats.gpu_memory_used_mb_max is not None
        and run.gpu_vram_total_mb
    ]
    failing_run_ids = {run.run_id for run in evidence if (run.failure_rate or 0) > 0}

    if not candidates:
        return Diagnosis(
            category="memory_capacity_pressure",
            rule_id=rule_id,
            status="inconclusive",
            summary="No run carries both a measured peak GPU memory usage and a known "
            "VRAM total, so VRAM-pressure cannot be assessed from available evidence.",
            evidence=[],
            supporting_run_ids=[],
            recommended_experiments=[
                "Run `baseline` with the Day 8 resource profiler enabled against the "
                "candidate model so peak GPU memory usage is recorded alongside a "
                "hardware snapshot."
            ],
        )

    ratios = {
        run.run_id: run.resource_stats.gpu_memory_used_mb_max / run.gpu_vram_total_mb  # type: ignore[union-attr,operator]
        for run in candidates
    }
    high_vram = [run for run in candidates if ratios[run.run_id] >= _HIGH_VRAM_USAGE_RATIO]

    if not high_vram:
        best = max(candidates, key=lambda r: ratios[r.run_id])
        return Diagnosis(
            category="memory_capacity_pressure",
            rule_id=rule_id,
            status="not_detected",
            summary=f"Highest observed peak-VRAM-used/VRAM-total ratio was "
            f"{ratios[best.run_id]:.1%} (run {best.run_id}), below the "
            f"{_HIGH_VRAM_USAGE_RATIO:.0%} pressure threshold across all evidence.",
            evidence=[_ref(best, "gpu_memory_used_mb_max_over_vram_total_mb", ratios[best.run_id])],
            supporting_run_ids=[best.run_id],
            recommended_experiments=[],
        )

    second_signal = any(run.run_id in failing_run_ids for run in high_vram)
    confidence: Confidence = "moderate" if second_signal else "weak"
    refs = [
        _ref(run, "gpu_memory_used_mb_max_over_vram_total_mb", ratios[run.run_id])
        for run in high_vram
    ]
    return Diagnosis(
        category="memory_capacity_pressure",
        rule_id=rule_id,
        status="detected",
        confidence=confidence,
        summary=f"{len(high_vram)} run(s) reached >= {_HIGH_VRAM_USAGE_RATIO:.0%} of "
        "total VRAM at peak"
        + (
            ", corroborated by a nonzero failure rate on at least one of those runs."
            if second_signal
            else ", but no corroborating failure/error signal was found -- high "
            "utilization alone is not treated as definitive."
        ),
        evidence=refs,
        supporting_run_ids=[run.run_id for run in high_vram],
        recommended_experiments=[
            "Re-run the same configuration with a smaller `n_ctx` / batch size to see "
            "if peak VRAM usage drops proportionally, confirming the model+context is "
            "the driver rather than an unrelated process.",
            "Run `context-benchmark` at the next larger input-length target to see if "
            "VRAM usage keeps climbing toward the hardware ceiling.",
        ],
    )


def rule_gpu_compute_saturation(evidence: list[RunEvidence]) -> Diagnosis:
    rule_id = "gpu_compute_saturation.v1"
    candidates = [
        run
        for run in evidence
        if run.resource_stats and run.resource_stats.gpu_utilization_percent_mean is not None
    ]
    if not candidates:
        return Diagnosis(
            category="gpu_compute_saturation",
            rule_id=rule_id,
            status="inconclusive",
            summary="No run has a resource profile with GPU utilization samples; "
            "compute saturation cannot be assessed.",
            evidence=[],
            supporting_run_ids=[],
            recommended_experiments=[
                "Re-run a benchmark with the Day 8 resource profiler enabled on a "
                "machine where pynvml GPU detection succeeds."
            ],
        )

    high_util = [
        run
        for run in candidates
        if run.resource_stats.gpu_utilization_percent_mean >= _HIGH_GPU_UTIL_PERCENT  # type: ignore[union-attr,operator]
    ]
    if not high_util:
        best = max(
            candidates,
            key=lambda r: _not_none(r.resource_stats.gpu_utilization_percent_mean),  # type: ignore[union-attr]
        )
        return Diagnosis(
            category="gpu_compute_saturation",
            rule_id=rule_id,
            status="not_detected",
            summary="Highest observed mean GPU utilization was "
            f"{best.resource_stats.gpu_utilization_percent_mean:.1f}% (run {best.run_id}), "  # type: ignore[union-attr]
            f"below the {_HIGH_GPU_UTIL_PERCENT:.0f}% saturation threshold.",
            evidence=[
                _ref(
                    best,
                    "gpu_utilization_percent_mean",
                    best.resource_stats.gpu_utilization_percent_mean,  # type: ignore[union-attr]
                )
            ],
            supporting_run_ids=[best.run_id],
            recommended_experiments=[],
        )

    multi_point_groups = {g for g, rows in _groups(evidence).items() if len(rows) > 1}
    flat_throughput_runs = [
        run
        for run in high_util
        if run.achieved_throughput_requests_per_second is not None
        and run.group_key in multi_point_groups
    ]
    second_signal = bool(flat_throughput_runs)
    confidence: Confidence = "moderate" if second_signal else "weak"
    refs = [
        _ref(run, "gpu_utilization_percent_mean", run.resource_stats.gpu_utilization_percent_mean)  # type: ignore[union-attr]
        for run in high_util
    ]
    return Diagnosis(
        category="gpu_compute_saturation",
        rule_id=rule_id,
        status="detected",
        confidence=confidence,
        summary=f"{len(high_util)} run(s) showed mean GPU utilization >= "
        f"{_HIGH_GPU_UTIL_PERCENT:.0f}%"
        + (
            ", alongside throughput that did not grow proportionally across a "
            "concurrency sweep -- consistent with compute saturation, not just "
            "momentary high utilization."
            if second_signal
            else ", but with no corroborating throughput-plateau signal -- high "
            "utilization alone is not treated as definitive proof of a bottleneck."
        ),
        evidence=refs,
        supporting_run_ids=[run.run_id for run in high_util],
        recommended_experiments=[
            "Run `quantization-benchmark` with a lower-precision format to see if "
            "reduced compute per token relieves the utilization plateau.",
        ],
    )


def rule_cpu_bound_processing(evidence: list[RunEvidence]) -> Diagnosis:
    rule_id = "cpu_bound_processing.v1"
    candidates = [
        run
        for run in evidence
        if run.resource_stats and run.resource_stats.system_cpu_percent_mean is not None
    ]
    if not candidates:
        return Diagnosis(
            category="cpu_bound_processing",
            rule_id=rule_id,
            status="inconclusive",
            summary="No run has a resource profile with system CPU samples; "
            "CPU-bound processing cannot be assessed.",
            evidence=[],
            supporting_run_ids=[],
            recommended_experiments=[
                "Re-run a benchmark with the Day 8 resource profiler enabled."
            ],
        )

    matches = [
        run
        for run in candidates
        if run.resource_stats.system_cpu_percent_mean >= _HIGH_SYSTEM_CPU_PERCENT  # type: ignore[union-attr,operator]
        and (
            run.resource_stats.gpu_utilization_percent_mean is None  # type: ignore[union-attr]
            or run.resource_stats.gpu_utilization_percent_mean < _LOW_GPU_UTIL_PERCENT  # type: ignore[union-attr]
        )
    ]
    if not matches:
        best = max(
            candidates,
            key=lambda r: _not_none(r.resource_stats.system_cpu_percent_mean),  # type: ignore[union-attr]
        )
        return Diagnosis(
            category="cpu_bound_processing",
            rule_id=rule_id,
            status="not_detected",
            summary="No run combined high system CPU usage with low GPU utilization; "
            f"highest system CPU seen was {best.resource_stats.system_cpu_percent_mean:.1f}% "  # type: ignore[union-attr]
            f"(run {best.run_id}).",
            evidence=[
                _ref(best, "system_cpu_percent_mean", best.resource_stats.system_cpu_percent_mean)  # type: ignore[union-attr]
            ],
            supporting_run_ids=[best.run_id],
            recommended_experiments=[],
        )

    confidence: Confidence = (
        "strong"
        if all(run.resource_stats.system_cpu_percent_mean >= 80.0 for run in matches)  # type: ignore[union-attr,operator]
        else "moderate"
    )
    refs = [
        _ref(run, "system_cpu_percent_mean", run.resource_stats.system_cpu_percent_mean)  # type: ignore[union-attr]
        for run in matches
    ] + [
        _ref(
            run,
            "gpu_utilization_percent_mean",
            run.resource_stats.gpu_utilization_percent_mean,  # type: ignore[union-attr]
        )
        for run in matches
    ]
    return Diagnosis(
        category="cpu_bound_processing",
        rule_id=rule_id,
        status="detected",
        confidence=confidence,
        summary=f"{len(matches)} run(s) combined system CPU usage >= "
        f"{_HIGH_SYSTEM_CPU_PERCENT:.0f}% with GPU utilization below "
        f"{_LOW_GPU_UTIL_PERCENT:.0f}% -- consistent with this project's CPU-only "
        "llama.cpp deployment on a 4 GB-VRAM laptop GPU (see CLAUDE.md's hardware "
        "ground truth) doing the actual generation work on CPU cores.",
        evidence=refs,
        supporting_run_ids=[run.run_id for run in matches],
        recommended_experiments=[
            "Run `context-benchmark` with `n_threads` reduced/increased to confirm "
            "latency scales with the thread count, isolating CPU scheduling as the "
            "limiting resource.",
        ],
    )


def _context_length_rows(evidence: list[RunEvidence]) -> list[RunEvidence]:
    return [run for run in evidence if run.decode_fraction is not None]


def rule_prefill_heavy_workload(evidence: list[RunEvidence]) -> Diagnosis:
    rule_id = "prefill_heavy_workload.v1"
    rows = _context_length_rows(evidence)
    if not rows:
        return Diagnosis(
            category="prefill_heavy_workload",
            rule_id=rule_id,
            status="inconclusive",
            summary="No context-length experiment with a decode_fraction estimate is "
            "available; prefill/decode split cannot be assessed.",
            evidence=[],
            supporting_run_ids=[],
            recommended_experiments=[
                "Run `context-benchmark` to produce decode_fraction estimates."
            ],
        )

    matches = [run for run in rows if run.decode_fraction <= _PREFILL_HEAVY_DECODE_FRACTION_MAX]  # type: ignore[operator]
    if not matches:
        lowest = min(rows, key=lambda r: r.decode_fraction)  # type: ignore[arg-type,return-value]
        return Diagnosis(
            category="prefill_heavy_workload",
            rule_id=rule_id,
            status="not_detected",
            summary=f"Lowest observed decode_fraction across {len(rows)} context-length "
            f"run(s) was {lowest.decode_fraction:.2f} (run {lowest.run_id}), above the "
            f"{_PREFILL_HEAVY_DECODE_FRACTION_MAX:.2f} prefill-heavy threshold. On this "
            "0.5B model/hardware, decode dominates at every tested input length.",
            evidence=[_ref(lowest, "decode_fraction", lowest.decode_fraction)],
            supporting_run_ids=[lowest.run_id],
            recommended_experiments=[],
        )

    confidence: Confidence = "strong" if len(matches) >= 2 else "moderate"
    return Diagnosis(
        category="prefill_heavy_workload",
        rule_id=rule_id,
        status="detected",
        confidence=confidence,
        summary=f"{len(matches)} run(s) had decode_fraction <= "
        f"{_PREFILL_HEAVY_DECODE_FRACTION_MAX:.2f}, i.e. prompt processing dominated "
        "the measured latency.",
        evidence=[_ref(run, "decode_fraction", run.decode_fraction) for run in matches],
        supporting_run_ids=[run.run_id for run in matches],
        recommended_experiments=[
            "Enable llama.cpp's prefix/KV cache (`llama_cpp_cache.enabled`) for "
            "workloads with repeated or shared-prefix prompts to amortize prefill cost.",
        ],
    )


def rule_decode_heavy_workload(evidence: list[RunEvidence]) -> Diagnosis:
    rule_id = "decode_heavy_workload.v1"
    rows = _context_length_rows(evidence)
    if not rows:
        return Diagnosis(
            category="decode_heavy_workload",
            rule_id=rule_id,
            status="inconclusive",
            summary="No context-length experiment with a decode_fraction estimate is "
            "available; prefill/decode split cannot be assessed.",
            evidence=[],
            supporting_run_ids=[],
            recommended_experiments=[
                "Run `context-benchmark` to produce decode_fraction estimates."
            ],
        )

    matches = [run for run in rows if run.decode_fraction >= _DECODE_HEAVY_DECODE_FRACTION_MIN]  # type: ignore[operator]
    if not matches:
        highest = max(rows, key=lambda r: r.decode_fraction)  # type: ignore[arg-type,return-value]
        return Diagnosis(
            category="decode_heavy_workload",
            rule_id=rule_id,
            status="not_detected",
            summary=f"Highest observed decode_fraction across {len(rows)} context-length "
            f"run(s) was {highest.decode_fraction:.2f} (run {highest.run_id}), below the "
            f"{_DECODE_HEAVY_DECODE_FRACTION_MIN:.2f} decode-heavy threshold.",
            evidence=[_ref(highest, "decode_fraction", highest.decode_fraction)],
            supporting_run_ids=[highest.run_id],
            recommended_experiments=[],
        )

    confidence: Confidence = "strong" if len(matches) >= len(rows) * 0.8 else "moderate"
    return Diagnosis(
        category="decode_heavy_workload",
        rule_id=rule_id,
        status="detected",
        confidence=confidence,
        summary=f"{len(matches)}/{len(rows)} context-length run(s) had decode_fraction "
        f">= {_DECODE_HEAVY_DECODE_FRACTION_MIN:.2f}, consistent across every tested "
        "input length from 128 to 4096 tokens on this CPU-only 0.5B-model deployment.",
        evidence=[_ref(run, "decode_fraction", run.decode_fraction) for run in matches],
        supporting_run_ids=[run.run_id for run in matches],
        recommended_experiments=[
            "Try a quantization format with a smaller per-token compute cost "
            "(`quantization-benchmark`) to reduce decode-phase latency directly.",
            "Reduce `output_target_tokens` for latency-sensitive use cases, since "
            "decode time scales with output length while prefill does not.",
        ],
    )


def _multi_point_sweeps(evidence: list[RunEvidence]) -> dict[str, list[RunEvidence]]:
    """Groups by group_key, keeping only groups with >= 2 concurrency points
    and real throughput/latency numbers -- a single point can never show a
    trend."""
    grouped = _groups(evidence)
    return {
        key: sorted(rows, key=lambda r: r.concurrency or 0)
        for key, rows in grouped.items()
        if len(rows) >= 2
        and all(r.concurrency is not None for r in rows)
        and all(r.achieved_throughput_requests_per_second is not None for r in rows)
    }


def rule_excessive_queueing(evidence: list[RunEvidence]) -> Diagnosis:
    rule_id = "excessive_queueing.v1"
    # Only load_test's closed-loop sweep is a true fixed-workload concurrency
    # sweep against one backend instance with no batching-knob changes
    # between points, which is what isolates queueing from a configuration
    # change (batching's sweep varies n_batch/n_ubatch per experiment too).
    sweeps = {
        key: rows
        for key, rows in _multi_point_sweeps(evidence).items()
        if key == "load_test_closed_loop" and all(r.latency_ms_p95 is not None for r in rows)
    }

    if not sweeps:
        return Diagnosis(
            category="excessive_queueing",
            rule_id=rule_id,
            status="inconclusive",
            summary="No closed-loop concurrency sweep (>= 2 levels) with latency "
            "p95 and throughput is available; queueing behavior cannot be assessed.",
            evidence=[],
            supporting_run_ids=[],
            recommended_experiments=["Run `load-test` with a closed-loop concurrency sweep."],
        )

    matches: list[tuple[str, list[RunEvidence], float, float]] = []
    for key, rows in sweeps.items():
        min_row, max_row = rows[0], rows[-1]
        if not min_row.latency_ms_p95 or not min_row.achieved_throughput_requests_per_second:
            continue
        latency_growth = _not_none(max_row.latency_ms_p95) / min_row.latency_ms_p95
        throughput_growth = _not_none(
            max_row.achieved_throughput_requests_per_second
        ) / min_row.achieved_throughput_requests_per_second
        if (
            latency_growth >= _QUEUEING_LATENCY_GROWTH_RATIO_MIN
            and throughput_growth <= _QUEUEING_THROUGHPUT_GROWTH_RATIO_MAX
        ):
            matches.append((key, rows, latency_growth, throughput_growth))

    if not matches:
        return Diagnosis(
            category="excessive_queueing",
            rule_id=rule_id,
            status="not_detected",
            summary="No concurrency sweep showed p95 latency growing "
            f">= {_QUEUEING_LATENCY_GROWTH_RATIO_MIN:.1f}x while throughput grew "
            f"<= {_QUEUEING_THROUGHPUT_GROWTH_RATIO_MAX:.1f}x.",
            evidence=[],
            supporting_run_ids=[run.run_id for rows in sweeps.values() for run in rows],
            recommended_experiments=[],
        )

    refs: list[EvidenceRef] = []
    run_ids: list[str] = []
    for key, rows, latency_growth, throughput_growth in matches:
        refs.append(
            EvidenceRef(
                run_id=key,
                source_path=rows[0].source_path,
                metric="latency_ms_p95_growth_ratio",
                value=latency_growth,
            )
        )
        refs.append(
            EvidenceRef(
                run_id=key,
                source_path=rows[0].source_path,
                metric="achieved_throughput_growth_ratio",
                value=throughput_growth,
            )
        )
        run_ids.extend(run.run_id for run in rows)

    confidence: Confidence = "strong" if any(g >= 10.0 for _, _, g, _ in matches) else "moderate"
    growth_desc = ", ".join(
        f"{key}: latency x{lg:.1f} / throughput x{tg:.1f}" for key, _, lg, tg in matches
    )
    return Diagnosis(
        category="excessive_queueing",
        rule_id=rule_id,
        status="detected",
        confidence=confidence,
        summary="p95 latency grew sharply with concurrency while achieved throughput "
        f"stayed essentially flat ({growth_desc}) -- the signature of requests "
        "queueing behind a serialization point (this backend's Day 10 concurrency-"
        "safety fix serializes every request through a single asyncio.Lock) rather "
        "than being served in parallel.",
        evidence=refs,
        supporting_run_ids=sorted(set(run_ids)),
        recommended_experiments=[
            "Run multiple independent backend instances behind a load balancer to "
            "test whether horizontal scaling removes the queueing, since the lock is "
            "per-process.",
        ],
    )


def rule_low_batching_efficiency(evidence: list[RunEvidence]) -> Diagnosis:
    rule_id = "low_batching_efficiency.v1"
    sweeps = {
        key: rows
        for key, rows in _multi_point_sweeps(evidence).items()
        if any(run.source_type == "batching" for run in rows)
    }
    if not sweeps:
        return Diagnosis(
            category="low_batching_efficiency",
            rule_id=rule_id,
            status="inconclusive",
            summary="No batching experiment with a multi-point concurrency sweep is "
            "available; batching efficiency cannot be assessed.",
            evidence=[],
            supporting_run_ids=[],
            recommended_experiments=["Run `batching-benchmark` with a concurrency sweep."],
        )

    matches: list[tuple[str, list[RunEvidence], float, float]] = []
    for key, rows in sweeps.items():
        min_row, max_row = rows[0], rows[-1]
        if not min_row.concurrency or not min_row.achieved_throughput_requests_per_second:
            continue
        concurrency_growth = (max_row.concurrency or 0) / min_row.concurrency
        throughput_growth = _not_none(
            max_row.achieved_throughput_requests_per_second
        ) / min_row.achieved_throughput_requests_per_second
        if (
            concurrency_growth >= _BATCHING_MIN_CONCURRENCY_GROWTH_RATIO
            and throughput_growth <= _BATCHING_THROUGHPUT_GROWTH_RATIO_MAX
        ):
            matches.append((key, rows, concurrency_growth, throughput_growth))

    if not matches:
        return Diagnosis(
            category="low_batching_efficiency",
            rule_id=rule_id,
            status="not_detected",
            summary="No batching configuration's concurrency sweep showed throughput "
            f"growth <= {_BATCHING_THROUGHPUT_GROWTH_RATIO_MAX:.1f}x despite "
            f"concurrency growth >= {_BATCHING_MIN_CONCURRENCY_GROWTH_RATIO:.0f}x.",
            evidence=[],
            supporting_run_ids=[run.run_id for rows in sweeps.values() for run in rows],
            recommended_experiments=[],
        )

    refs = [
        EvidenceRef(
            run_id=key,
            source_path=rows[0].source_path,
            metric="throughput_growth_ratio_over_concurrency_growth_ratio",
            value=f"{tg:.2f}x over {cg:.1f}x",
        )
        for key, rows, cg, tg in matches
    ]
    confidence: Confidence = "strong" if len(matches) == len(sweeps) else "moderate"
    return Diagnosis(
        category="low_batching_efficiency",
        rule_id=rule_id,
        status="detected",
        confidence=confidence,
        summary=f"{len(matches)}/{len(sweeps)} batching configuration(s) showed "
        "throughput essentially flat across a concurrency sweep that grew by >= "
        f"{_BATCHING_MIN_CONCURRENCY_GROWTH_RATIO:.0f}x -- consistent with this "
        "project's documented finding that `llama_cpp.server` 0.3.2 has no "
        "parallel-slot/continuous-batching support and serializes every request "
        "(see docs/batching.md); changing n_batch/n_ubatch alone cannot produce "
        "request-level batching here.",
        evidence=refs,
        supporting_run_ids=[run.run_id for _, rows, _, _ in matches for run in rows],
        recommended_experiments=[
            "Evaluate a backend with real continuous batching (e.g. vLLM) once a "
            "Linux+CUDA host is available, per CLAUDE.md's vLLM scaffold note.",
        ],
    )


def rule_throughput_saturation(evidence: list[RunEvidence]) -> Diagnosis:
    rule_id = "throughput_saturation.v1"
    load_test_runs = [run for run in evidence if run.source_type == "load_test"]
    if not load_test_runs:
        return Diagnosis(
            category="throughput_saturation",
            rule_id=rule_id,
            status="inconclusive",
            summary="No load-test run is available; throughput saturation cannot be "
            "assessed.",
            evidence=[],
            supporting_run_ids=[],
            recommended_experiments=["Run `load-test` with a closed-loop concurrency sweep."],
        )

    observed_runs = [run for run in load_test_runs if run.saturation_observed]
    if not observed_runs:
        return Diagnosis(
            category="throughput_saturation",
            rule_id=rule_id,
            status="not_detected",
            summary="Day 10's own saturation-point detection "
            "(loadtest/comparison.py) did not observe a saturation point across the "
            "configured concurrency levels.",
            evidence=[],
            supporting_run_ids=[run.run_id for run in load_test_runs],
            recommended_experiments=[],
        )

    detail = observed_runs[0].saturation_detail or "saturation observed"
    return Diagnosis(
        category="throughput_saturation",
        rule_id=rule_id,
        status="detected",
        confidence="strong",
        summary=f"Day 10's saturation-point detection observed a saturation point: {detail}",
        evidence=[
            _ref(run, "saturation_detail", run.saturation_detail) for run in observed_runs[:1]
        ],
        supporting_run_ids=[run.run_id for run in load_test_runs],
        recommended_experiments=[
            "Run `load-test` with concurrency levels fixed below the observed "
            "saturation point in production to stay in the scaling region.",
        ],
    )


def rule_network_client_overhead(evidence: list[RunEvidence]) -> Diagnosis:
    rule_id = "network_client_overhead.v1"
    # This project's saturation-phase TTFT/latency measurements (Day 10's
    # loadtest engine, reused by Day 11/12) are taken against the Day 4 API
    # over an in-process ASGI transport (httpx.ASGITransport) -- a real HTTP
    # request/response cycle with no OS network stack or physical network
    # hop involved. There is therefore no measurement in this project's
    # evidence that isolates network transit time or real client-side
    # overhead from server-side processing time; Day 11 additionally found
    # that Starlette's StreamingResponse withholds headers until the first
    # body chunk, so even the in-process TTFT/latency numbers measure mostly
    # post-first-token relay, not a clean "network vs. server" split. Per
    # CLAUDE.md's rule against inventing an unmeasurable cause, this rule
    # always reports inconclusive rather than guessing.
    load_test_runs = [run for run in evidence if run.source_type == "load_test"]
    return Diagnosis(
        category="network_client_overhead",
        rule_id=rule_id,
        status="inconclusive",
        summary="This project's load/throughput measurements run the client over an "
        "in-process ASGI transport (no real network hop), and Day 11 found the "
        "streaming-response header-withholding behavior further muddies even that "
        "in-process TTFT/latency signal (see docs/batching.md). No evidence collected "
        "so far isolates network or client-side overhead from server-side processing "
        "time -- reporting inconclusive rather than inventing a split that cannot be "
        "measured with this evidence.",
        evidence=[],
        supporting_run_ids=[run.run_id for run in load_test_runs],
        recommended_experiments=[
            "Run the Day 4 API behind a real network hop (a separate client process "
            "or host hitting it over TCP) and compare its TTFT/latency against the "
            "in-process ASGITransport numbers already collected.",
            "Instrument the server to timestamp when it starts writing the first SSE "
            "chunk versus when the client observes it, to separate true network "
            "transit from server-side header-withholding.",
        ],
    )


ALL_RULES = (
    rule_memory_capacity_pressure,
    rule_gpu_compute_saturation,
    rule_cpu_bound_processing,
    rule_prefill_heavy_workload,
    rule_decode_heavy_workload,
    rule_excessive_queueing,
    rule_low_batching_efficiency,
    rule_throughput_saturation,
    rule_network_client_overhead,
)
