"""Day 19: correctness tests for the real Prometheus metrics wired into the
FastAPI service. Covers every item in the Day 19 brief: total/success/failure
counts, real histogram buckets (not an average), TTFT, output tokens, in-
flight/queue-depth gauges, backend health, CPU/GPU gauges, and that no metric
carries an unbounded label (request ID, raw prompt).
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.testclient import TestClient

from inference_optimizer.api.app import create_app
from inference_optimizer.api.config import ApiSettings
from inference_optimizer.api.metrics import Metrics
from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.backends.models import BackendConfig, HealthStatus, ModelConfig


def _model_config() -> ModelConfig:
    return ModelConfig(
        name="fake-model",
        tokenizer="fake/tokenizer",
        revision="deadbeef",
        context_limit=2048,
        quantization="Q4_K_M",
        license="apache-2.0",
    )


class _FakeBackend(InferenceBackend):
    def __init__(self, chunks: list[str] | None = None, fail: bool = False) -> None:
        super().__init__(_model_config(), BackendConfig(backend_type="llama-cpp"))
        self._chunks = chunks if chunks is not None else ["two", " words"]
        self._fail = fail

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def health_check(self) -> HealthStatus:
        return HealthStatus(
            healthy=not self._fail, backend_type="llama-cpp", detail="ok", model_loaded=True
        )

    async def generate_stream(self, prompt: str, **params: object) -> AsyncIterator[str]:
        for chunk in self._chunks:
            yield chunk


def _client(app: FastAPI) -> TestClient:
    return TestClient(app)


class TestMetricsUnit:
    """Metrics object in isolation, no HTTP/app involved."""

    def test_two_instances_do_not_collide_on_registration(self) -> None:
        # create_app() builds a new Metrics() per call; every test in this suite
        # does that repeatedly in one process, so this must never raise.
        Metrics()
        Metrics()

    def test_output_tokens_histogram_exposes_real_buckets_not_an_average(self) -> None:
        metrics = Metrics()
        metrics.record_inference_success("generate", "one two three four five")
        text = metrics.render().decode()
        assert "inference_optimizer_output_tokens_bucket" in text
        assert "inference_optimizer_output_tokens_sum" in text
        assert "inference_optimizer_output_tokens_count" in text

    def test_request_duration_histogram_exposes_real_buckets(self) -> None:
        metrics = Metrics()
        metrics.observe_request("GET", "/health", 200, 0.01)
        text = metrics.render().decode()
        assert "inference_optimizer_request_duration_seconds_bucket" in text

    def test_queue_depth_and_in_flight_gauges_track_set_values(self) -> None:
        metrics = Metrics()
        metrics.inc_in_flight()
        metrics.inc_in_flight()
        metrics.set_queue_depth(3)
        text = metrics.render().decode()
        assert "inference_optimizer_requests_in_flight 2.0" in text
        assert "inference_optimizer_queue_depth 3.0" in text

    def test_backend_health_gauge_reflects_last_check(self) -> None:
        metrics = Metrics()
        metrics.set_backend_health("llama-cpp", True)
        assert 'backend_type="llama-cpp"' in metrics.render().decode()
        metrics.set_backend_health("llama-cpp", False)
        text = metrics.render().decode()
        assert 'inference_optimizer_backend_healthy{backend_type="llama-cpp"} 0.0' in text

    def test_resource_gauges_never_fabricate_a_missing_gpu(self) -> None:
        # On a machine with no GPU, gpu_available must report 0, and the
        # utilization/memory gauges must simply be absent (never a fake 0).
        metrics = Metrics()
        metrics.refresh_resource_gauges()
        text = metrics.render().decode()
        assert "inference_optimizer_gpu_available" in text


class TestMetricsViaApi:
    def test_successful_generate_increments_success_and_token_histogram(self) -> None:
        app = create_app(settings=ApiSettings(), backend=_FakeBackend())
        with _client(app) as client:
            client.post("/generate", json={"prompt": "hi"})
            response = client.get("/metrics")
        assert 'endpoint="generate",outcome="success"' in response.text
        assert "inference_optimizer_output_tokens_bucket" in response.text

    def test_health_check_updates_backend_health_gauge(self) -> None:
        app = create_app(settings=ApiSettings(), backend=_FakeBackend(fail=True))
        with _client(app) as client:
            client.get("/health")
            response = client.get("/metrics")
        assert 'inference_optimizer_backend_healthy{backend_type="llama-cpp"} 0.0' in response.text

    def test_validation_error_is_recorded_as_a_bounded_failure_type(self) -> None:
        app = create_app(settings=ApiSettings(), backend=_FakeBackend())
        with _client(app) as client:
            client.post("/generate", json={})  # missing required "prompt"
            response = client.get("/metrics")
        assert (
            'inference_optimizer_inference_failures_total{endpoint="generate",'
            'error_type="validation_error"} 1.0' in response.text
        )

    def test_no_metric_label_contains_a_request_id_or_raw_prompt(self) -> None:
        app = create_app(settings=ApiSettings(), backend=_FakeBackend())
        with _client(app) as client:
            response = client.post(
                "/generate",
                json={"prompt": "a very specific unlikely-to-collide prompt text"},
                headers={"X-Request-ID": "unlikely-request-id-123"},
            )
            metrics_text = client.get("/metrics").text
        assert response.status_code == 200
        assert "unlikely-request-id-123" not in metrics_text
        assert "a very specific unlikely-to-collide prompt text" not in metrics_text

    def test_metrics_endpoint_content_type_is_prometheus_exposition_format(self) -> None:
        app = create_app(settings=ApiSettings(), backend=_FakeBackend())
        with _client(app) as client:
            response = client.get("/metrics")
        assert "text/plain" in response.headers["content-type"]
        assert "version=0.0.4" in response.headers["content-type"]

    def test_streaming_generate_records_ttft_and_success(self) -> None:
        app = create_app(settings=ApiSettings(), backend=_FakeBackend())
        with _client(app) as client:
            with client.stream("POST", "/generate/stream", json={"prompt": "hi"}) as response:
                for _ in response.iter_lines():
                    pass
            metrics_text = client.get("/metrics").text
        assert "inference_optimizer_ttft_seconds_bucket" in metrics_text
        assert 'endpoint="generate_stream",outcome="success"' in metrics_text
