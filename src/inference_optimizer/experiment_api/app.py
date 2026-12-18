"""Day 23's experiment management API: a separate FastAPI service from
`api/app.py` (which serves inference requests). This one manages
experiments -- it never serves `/generate` itself.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from inference_optimizer.experiment_api import compare as compare_mod
from inference_optimizer.experiment_api import metrics as metrics_mod
from inference_optimizer.experiment_api import recommendation as recommendation_mod
from inference_optimizer.experiment_api import registry
from inference_optimizer.experiment_api.runner import (
    ExperimentNotFoundError,
    ExperimentNotRunningError,
    ExperimentRunner,
    SchedulerFullError,
)
from inference_optimizer.experiment_api.schemas import (
    BackendInfo,
    CompareRequest,
    CompareResponse,
    ExperimentConfigInfo,
    ExperimentRecord,
    MetricsResponse,
    ModelInfo,
    RecommendedConfigResponse,
    StartExperimentRequest,
)
from inference_optimizer.experiment_api.security import ConfigPathError, resolve_config_path
from inference_optimizer.experiment_api.store import ExperimentStore


def create_experiment_api(
    repo_root: Path = Path("."),
    max_concurrent_jobs: int = 1,
    max_queue_size: int = 10,
) -> FastAPI:
    store = ExperimentStore(root=repo_root / "results" / "experiments")
    runner = ExperimentRunner(
        store,
        repo_root=repo_root,
        max_concurrent_jobs=max_concurrent_jobs,
        max_queue_size=max_queue_size,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        runner.start_workers()
        try:
            yield
        finally:
            await runner.stop_workers()

    app = FastAPI(
        title="Experiment Management API",
        description=(
            "Manages benchmark experiments as separate OS subprocesses on this "
            "single host. Never runs benchmarking/backend code inside this "
            "API's own process. See docs/experiment_api.md."
        ),
        lifespan=lifespan,
    )

    def _load_or_404(experiment_id: str) -> ExperimentRecord:
        record = store.load(experiment_id)
        if record is None:
            raise HTTPException(404, f"experiment {experiment_id!r} not found")
        return record

    @app.get("/health")
    def health() -> dict[str, bool]:
        """Day 24: used by the Docker Compose healthcheck -- intentionally
        checks nothing but this process's own liveness (no backend, no
        subprocess), since a stuck benchmark job must never make this
        control-plane service itself report unhealthy."""
        return {"healthy": True}

    @app.get("/models", response_model=list[ModelInfo])
    def get_models() -> list[ModelInfo]:
        return registry.list_models(repo_root)

    @app.get("/backends", response_model=list[BackendInfo])
    def get_backends() -> list[BackendInfo]:
        return registry.list_backends()

    @app.get("/experiment-configs", response_model=list[ExperimentConfigInfo])
    def get_experiment_configs() -> list[ExperimentConfigInfo]:
        return registry.list_experiment_configs(repo_root)

    @app.post("/experiments", response_model=ExperimentRecord, status_code=202)
    def start_experiment(body: StartExperimentRequest) -> ExperimentRecord:
        try:
            config_path = resolve_config_path(body.config_path, repo_root)
        except ConfigPathError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            return runner.submit(body.experiment_type, config_path, body.label, body.gpu_exclusive)
        except SchedulerFullError as exc:
            raise HTTPException(429, str(exc)) from exc

    @app.get("/experiments/{experiment_id}", response_model=ExperimentRecord)
    def get_experiment(experiment_id: str) -> ExperimentRecord:
        return _load_or_404(experiment_id)

    @app.get("/experiments", response_model=list[ExperimentRecord])
    def list_experiments() -> list[ExperimentRecord]:
        return store.list_all()

    @app.get("/experiments/{experiment_id}/metrics", response_model=MetricsResponse)
    def get_experiment_metrics(experiment_id: str) -> MetricsResponse:
        record = _load_or_404(experiment_id)
        available, reason, metrics = metrics_mod.get_metrics(record)
        return MetricsResponse(
            experiment_id=experiment_id,
            experiment_type=record.experiment_type,
            available=available,
            reason=reason,
            metrics=metrics,
        )

    @app.post("/experiments/compare", response_model=CompareResponse)
    def compare_experiments(body: CompareRequest) -> CompareResponse:
        record_a = _load_or_404(body.experiment_id_a)
        record_b = _load_or_404(body.experiment_id_b)
        compatible, reason, metrics_a, metrics_b, diff = compare_mod.compare_experiments(
            record_a, record_b
        )
        return CompareResponse(
            experiment_id_a=body.experiment_id_a,
            experiment_id_b=body.experiment_id_b,
            compatible=compatible,
            reason=reason,
            metrics_a=metrics_a,
            metrics_b=metrics_b,
            diff=diff,
        )

    @app.get("/recommended-config", response_model=RecommendedConfigResponse)
    def get_recommended_config() -> RecommendedConfigResponse:
        available, reason, report = recommendation_mod.get_recommended_config(
            repo_root / "reports" / "optimizer" / "optimizer_report.json"
        )
        if not available or report is None or report.recommendation is None:
            return RecommendedConfigResponse(available=False, reason=reason)
        rec = report.recommendation
        return RecommendedConfigResponse(
            available=True,
            candidate_id=rec.candidate_id,
            config_summary=rec.config_summary,
            successful_output_tokens_per_second=rec.successful_output_tokens_per_second,
            latency_ms_p95=rec.latency_ms_p95,
            peak_memory_mb=rec.peak_memory_mb,
            rationale=rec.rationale,
            source_report_path=repo_root / "reports" / "optimizer" / "optimizer_report.json",
        )

    @app.delete("/experiments/{experiment_id}", response_model=ExperimentRecord)
    async def cancel_experiment(experiment_id: str) -> ExperimentRecord:
        try:
            return await runner.cancel(experiment_id)
        except ExperimentNotFoundError as exc:
            raise HTTPException(404, f"experiment {experiment_id!r} not found") from exc
        except ExperimentNotRunningError as exc:
            raise HTTPException(409, str(exc)) from exc

    return app
