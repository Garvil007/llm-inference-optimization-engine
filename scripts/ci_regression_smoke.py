"""Lightweight mock-server benchmark validation for CI (Day 20 brief item:
"lightweight mock-server benchmark validation", run on standard CPU-only
runners -- no real model, no real backend subprocess, no GPU).

Builds two synthetic BaselineReport JSON files entirely in-memory (same
shape `python -m inference_optimizer baseline` writes, but hand-built --
no inference is run), then drives the real `regression-check` CLI
entrypoint as a subprocess against them, asserting its exit code for a
no-regression candidate (0) and a confirmed-regression candidate (2).
This checks the actual packaged CLI (argument parsing, entrypoint wiring,
exit-code contract) rather than only the library functions pytest already
covers under tests/unit/test_regression.py.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _hardware() -> dict[str, object]:
    return {
        "os_name": "Linux",
        "os_version": "ci",
        "python_version": "3.12.0",
        "cpu": {"physical_cores": 2, "logical_cores": 4, "architecture": "x86_64"},
        "memory": {"total_gb": 8.0, "available_gb": 4.0},
        "gpu": {"available": False},
        "disk": {"total_gb": 50.0, "free_gb": 20.0, "path": "."},
        "software": {"docker_available": False},
        "detected_at": "2026-01-01T00:00:00+00:00",
    }


def _model_config() -> dict[str, object]:
    return {
        "name": "mock-model",
        "tokenizer": "mock/tokenizer",
        "revision": "0000000",
        "context_limit": 2048,
        "quantization": "Q4_K_M",
        "license": "apache-2.0",
        "default_params": {"temperature": 0.0, "top_p": 0.9, "max_tokens": 256},
    }


def _run_metadata(run_id: str) -> dict[str, object]:
    return {
        "run_id": run_id,
        "started_at": "2026-01-01T00:00:00+00:00",
        "git_commit_hash": "mock",
        "hardware": _hardware(),
        "software": {"python_version": "3.12.0", "packages": {"llama-cpp-python": "0.3.2"}},
        "model_config_snapshot": _model_config(),
        "backend_config_snapshot": {"backend_type": "llama-cpp"},
    }


def _stats(p50: float, p95: float) -> dict[str, object]:
    return {"count": 10, "p50": p50, "p95": p95, "p99": p95, "mean": p50, "stddev": p50 * 0.05}


def _repeat(index: int, throughput: float, ttft: float, tpot: float, latency_p95: float) -> dict:
    return {
        "repeat_index": index,
        "wall_time_seconds": 1.0,
        "requests_per_second": throughput,
        "memory_before": {
            "label": "before", "process_rss_mb": 100.0, "gpu_memory_used_mb": None,
            "gpu_memory_source": "unavailable",
        },
        "memory_after": {
            "label": "after", "process_rss_mb": 100.0, "gpu_memory_used_mb": None,
            "gpu_memory_source": "unavailable",
        },
        "summary": {
            "total_requests": 10, "warmup_excluded": 0, "measured_requests": 10,
            "successful_requests": 10, "failed_requests": 0, "failure_rate": 0.0,
            "ttft_ms": _stats(ttft, ttft * 1.2),
            "latency_ms": _stats(latency_p95 * 0.8, latency_p95),
            "tpot_ms": _stats(tpot, tpot * 1.2),
            "throughput_tokens_per_second": _stats(throughput, throughput * 1.1),
        },
    }


_STABLE_REPEATS = [
    (50.0, 20.0, 10.0, 100.0),
    (51.0, 20.5, 10.1, 101.0),
    (49.0, 19.5, 9.9, 99.0),
    (50.5, 20.2, 10.0, 100.5),
]


def _report(run_id: str, repeats: list[dict[str, object]]) -> dict[str, object]:
    return {
        "run_metadata": _run_metadata(run_id),
        "config": {},
        "workload_record_ids": ["a", "b", "c"],
        "repeats": repeats,
        "status": "completed",
    }


def _run_cli(baseline_path: Path, candidate_path: Path, output_dir: Path) -> int:
    result = subprocess.run(  # noqa: S603 - fixed args, no untrusted input
        [
            sys.executable, "-m", "inference_optimizer", "regression-check",
            "--baseline-report", str(baseline_path),
            "--candidate-report", str(candidate_path),
            "--output-dir", str(output_dir),
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    print(result.stdout)
    print(result.stderr, file=sys.stderr)
    return result.returncode


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        baseline_repeats = [_repeat(i, *values) for i, values in enumerate(_STABLE_REPEATS)]
        baseline_path = tmp_path / "baseline_report.json"
        baseline_path.write_text(json.dumps(_report("ci-baseline", baseline_repeats)))

        ok_repeats = [
            _repeat(i, t * 0.99, tt * 1.01, tp * 1.01, lat * 1.01)
            for i, (t, tt, tp, lat) in enumerate(_STABLE_REPEATS)
        ]
        ok_path = tmp_path / "ok_candidate_report.json"
        ok_path.write_text(json.dumps(_report("ci-candidate-ok", ok_repeats)))

        regressed_repeats = [
            _repeat(i, t * 0.5, tt, tp, lat) for i, (t, tt, tp, lat) in enumerate(_STABLE_REPEATS)
        ]
        regressed_path = tmp_path / "regressed_candidate_report.json"
        regressed_path.write_text(json.dumps(_report("ci-candidate-regressed", regressed_repeats)))

        ok_exit = _run_cli(baseline_path, ok_path, tmp_path / "out_ok")
        if ok_exit != 0:
            print(f"FAIL: expected exit 0 for no-regression candidate, got {ok_exit}")
            return 1

        regressed_exit = _run_cli(baseline_path, regressed_path, tmp_path / "out_regressed")
        if regressed_exit != 2:
            print(f"FAIL: expected exit 2 for confirmed-regression candidate, got {regressed_exit}")
            return 1

    print("OK: mock-server regression-check smoke validation passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
