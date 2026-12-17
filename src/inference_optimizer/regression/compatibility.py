"""Compatibility checks between a baseline and candidate BaselineReport.

Five dimensions per the Day 20 brief: model, hardware, workload, backend
version, and sampling configuration. A regression check against an
incompatible pair is refused (RegressionReport.status = "incompatible",
no metric comparisons computed) -- a throughput drop between two runs on
different models or GPUs is not a regression, it's an apples-to-oranges
comparison, and reporting a percent change for it would be fabricating
meaning the numbers don't have.
"""

from __future__ import annotations

from inference_optimizer.baseline.models import BaselineReport
from inference_optimizer.regression.models import CompatibilityMismatch, CompatibilityResult

_BACKEND_VERSION_PACKAGES = ("llama-cpp-python",)
"""Packages whose version identifies the backend build. vLLM isn't included:
no confirmed-working CUDA host has ever produced a BaselineReport to compare
on this project (see CLAUDE.md Day 3/9) -- the right fix if that changes is
to add "vllm" here, not to invent a version check now that can't be tested."""


def _mismatch(
    dimension: str, baseline_value: object, candidate_value: object, detail: str
) -> CompatibilityMismatch:
    return CompatibilityMismatch(
        dimension=dimension,  # type: ignore[arg-type]
        baseline_value=str(baseline_value),
        candidate_value=str(candidate_value),
        detail=detail,
    )


def check_compatibility(
    baseline: BaselineReport, candidate: BaselineReport
) -> CompatibilityResult:
    mismatches: list[CompatibilityMismatch] = []

    base_model = baseline.run_metadata.model_config_snapshot
    cand_model = candidate.run_metadata.model_config_snapshot
    if (base_model.name, base_model.revision, base_model.quantization) != (
        cand_model.name,
        cand_model.revision,
        cand_model.quantization,
    ):
        mismatches.append(
            _mismatch(
                "model",
                f"{base_model.name}@{base_model.revision} ({base_model.quantization})",
                f"{cand_model.name}@{cand_model.revision} ({cand_model.quantization})",
                "model name, revision, or quantization differs",
            )
        )

    base_hw = baseline.run_metadata.hardware
    cand_hw = candidate.run_metadata.hardware
    base_gpu_name = base_hw.gpu.name if base_hw.gpu.available else None
    cand_gpu_name = cand_hw.gpu.name if cand_hw.gpu.available else None
    if (base_hw.os_name, base_hw.cpu.architecture, base_gpu_name) != (
        cand_hw.os_name,
        cand_hw.cpu.architecture,
        cand_gpu_name,
    ):
        mismatches.append(
            _mismatch(
                "hardware",
                f"{base_hw.os_name}/{base_hw.cpu.architecture}/gpu={base_gpu_name}",
                f"{cand_hw.os_name}/{cand_hw.cpu.architecture}/gpu={cand_gpu_name}",
                "OS, CPU architecture, or GPU presence/model differs",
            )
        )

    base_workload = set(baseline.workload_record_ids)
    cand_workload = set(candidate.workload_record_ids)
    if base_workload != cand_workload:
        mismatches.append(
            _mismatch(
                "workload",
                f"{len(base_workload)} record(s)",
                f"{len(cand_workload)} record(s)",
                "workload_record_ids differ -- runs did not benchmark the same prompts",
            )
        )

    base_backend = baseline.run_metadata.backend_config_snapshot
    cand_backend = candidate.run_metadata.backend_config_snapshot
    if base_backend.backend_type != cand_backend.backend_type:
        mismatches.append(
            _mismatch(
                "backend_version",
                base_backend.backend_type,
                cand_backend.backend_type,
                "backend_type differs",
            )
        )
    else:
        for package in _BACKEND_VERSION_PACKAGES:
            base_version = baseline.run_metadata.software.packages.get(package)
            cand_version = candidate.run_metadata.software.packages.get(package)
            if base_version != cand_version:
                mismatches.append(
                    _mismatch(
                        "backend_version",
                        f"{package}=={base_version}",
                        f"{package}=={cand_version}",
                        f"installed {package} version differs",
                    )
                )

    base_params = base_model.default_params
    cand_params = cand_model.default_params
    if (base_params.temperature, base_params.top_p, base_params.max_tokens) != (
        cand_params.temperature,
        cand_params.top_p,
        cand_params.max_tokens,
    ):
        mismatches.append(
            _mismatch(
                "sampling_config",
                base_params.model_dump(),
                cand_params.model_dump(),
                "generation sampling parameters (temperature/top_p/max_tokens) differ",
            )
        )

    return CompatibilityResult(compatible=not mismatches, mismatches=mismatches)
