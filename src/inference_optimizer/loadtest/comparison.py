"""Compares throughput against p95 latency across closed-loop concurrency
levels (requirement 10) and detects the concurrency level, if any, where
throughput stops scaling while latency grows sharply (requirement: "report
the concurrency level where throughput begins saturating or latency sharply
increases, if supported by observed data").

Methodology (stated explicitly so the finding is reproducible, not a eyeballed
call): walking concurrency levels in increasing order, the first transition
where p95 latency grows by at least `_LATENCY_SATURATION_MULTIPLIER` while
achieved throughput grows by less than `_THROUGHPUT_SATURATION_FRACTION` is
reported as the saturation point -- latency growing a lot for little/no extra
throughput is the textbook signature of a system past its useful concurrency.
If no such transition exists in the run's own data, `observed=False` is
returned with the reason, never a guessed level.
"""

from __future__ import annotations

from inference_optimizer.loadtest.models import ClosedLoopRunResult, SaturationFinding

_LATENCY_SATURATION_MULTIPLIER = 1.5
_THROUGHPUT_SATURATION_FRACTION = 0.10


def detect_saturation(results: list[ClosedLoopRunResult]) -> SaturationFinding:
    usable = sorted(
        (r for r in results if r.summary.measured_requests > 0 and r.summary.latency_ms.p95),
        key=lambda r: r.concurrency,
    )
    if len(usable) < 2:
        return SaturationFinding(
            observed=False,
            detail=(
                f"Only {len(usable)} closed-loop run(s) had steady-state data -- "
                "need at least two concurrency levels to compare."
            ),
        )

    for previous, current in zip(usable, usable[1:], strict=False):
        prev_p95 = previous.summary.latency_ms.p95 or 0.0
        curr_p95 = current.summary.latency_ms.p95 or 0.0
        prev_throughput = previous.summary.achieved_throughput_requests_per_second
        curr_throughput = current.summary.achieved_throughput_requests_per_second

        if prev_p95 <= 0:
            continue
        latency_ratio = curr_p95 / prev_p95
        throughput_gain = (
            (curr_throughput - prev_throughput) / prev_throughput if prev_throughput > 0 else 0.0
        )

        if latency_ratio >= _LATENCY_SATURATION_MULTIPLIER and throughput_gain < (
            _THROUGHPUT_SATURATION_FRACTION
        ):
            return SaturationFinding(
                observed=True,
                concurrency_level=current.concurrency,
                detail=(
                    f"p95 latency grew {latency_ratio:.2f}x (from {prev_p95:.1f}ms to "
                    f"{curr_p95:.1f}ms) between concurrency {previous.concurrency} and "
                    f"{current.concurrency}, while achieved throughput changed by only "
                    f"{throughput_gain * 100:.1f}% ({prev_throughput:.2f} -> "
                    f"{curr_throughput:.2f} req/s) -- saturation point."
                ),
            )

    levels = [r.concurrency for r in usable]
    return SaturationFinding(
        observed=False,
        detail=(
            f"No transition among tested concurrency levels {levels} showed p95 latency "
            f"growing >= {_LATENCY_SATURATION_MULTIPLIER}x with throughput gain < "
            f"{_THROUGHPUT_SATURATION_FRACTION * 100:.0f}% -- not observed in this run's data."
        ),
    )


def throughput_vs_latency_table(results: list[ClosedLoopRunResult]) -> list[dict[str, object]]:
    return [
        {
            "concurrency": r.concurrency,
            "achieved_throughput_req_s": r.summary.achieved_throughput_requests_per_second,
            "latency_p95_ms": r.summary.latency_ms.p95,
            "ttft_p50_ms": r.summary.ttft_ms.p50,
            "failure_rate": r.summary.failure_rate,
            "empty_output_responses": r.summary.empty_output_responses,
            "measured_requests": r.summary.measured_requests,
        }
        for r in sorted(results, key=lambda r: r.concurrency)
    ]
