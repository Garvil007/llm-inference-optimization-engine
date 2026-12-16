"""Day 19: real Prometheus metrics for the FastAPI service, via
`prometheus_client` (replaces Day 4's hand-rolled text-exposition counters,
which only tracked request_duration_seconds_sum/_count -- enough for an
average, never a real percentile). Every histogram here exposes real bucket
counts, so Grafana/PromQL can compute `histogram_quantile()` percentiles
from actual data instead of averaging pre-computed percentiles (which is
mathematically invalid -- an average of p95s is not a p95).

Every metric here uses a *bounded* label set: HTTP method (2 values), path/
endpoint (a handful of fixed routes), status code, and a closed set of
known error-type strings (exception class names from this project's own
hierarchy). Nothing here is ever labeled with a request ID, a raw prompt,
or any other unbounded/high-cardinality value -- see docs/monitoring.md.

Each `Metrics` instance owns its own `CollectorRegistry` (never the global
default registry): `create_app()` can otherwise be called more than once
per process (every test in this suite does exactly that), and prometheus_
client raises on a duplicate metric name registered twice against the same
registry.
"""

from __future__ import annotations

import psutil
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from inference_optimizer.benchmark.token_counter import WhitespaceApproxCounter
from inference_optimizer.logging import get_logger
from inference_optimizer.profiler.sampler import prime_cpu_percent, sample_resources

logger = get_logger(__name__)

METRICS_CONTENT_TYPE = CONTENT_TYPE_LATEST

_DURATION_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)
_TTFT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30)
_OUTPUT_TOKEN_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)

_token_counter = WhitespaceApproxCounter()
"""Shared, stateless: WhitespaceApproxCounter.count() depends only on its
argument. Always labeled "approximate" in metric HELP text below -- the
project's real-tokenizer path (benchmark/token_counter.py's
HFTokenizerCounter) is not wired into this hot path, same decision as Day
18's context-limit guard, to keep /generate and /generate/stream free of an
extra per-request tokenizer-load dependency."""


def approximate_output_tokens(text: str) -> int:
    return _token_counter.count(text) or 0


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()

        self.requests_total = Counter(
            "inference_optimizer_requests_total",
            "Total HTTP requests, by method/path/status.",
            ["method", "path", "status"],
            registry=self.registry,
        )
        self.request_duration_seconds = Histogram(
            "inference_optimizer_request_duration_seconds",
            "End-to-end HTTP request duration in seconds.",
            ["method", "path"],
            buckets=_DURATION_BUCKETS,
            registry=self.registry,
        )
        self.requests_in_flight = Gauge(
            "inference_optimizer_requests_in_flight",
            "Requests currently being processed.",
            registry=self.registry,
        )

        self.inference_requests_total = Counter(
            "inference_optimizer_inference_requests_total",
            "Total inference requests (/generate, /generate/stream), by "
            "endpoint and outcome (success/failure).",
            ["endpoint", "outcome"],
            registry=self.registry,
        )
        self.inference_failures_total = Counter(
            "inference_optimizer_inference_failures_total",
            "Failed inference requests, by endpoint and a bounded error_type "
            "(exception class name or admission-control label -- never a raw "
            "error message).",
            ["endpoint", "error_type"],
            registry=self.registry,
        )
        self.ttft_seconds = Histogram(
            "inference_optimizer_ttft_seconds",
            "Time to first generated token, streaming requests only.",
            ["endpoint"],
            buckets=_TTFT_BUCKETS,
            registry=self.registry,
        )
        self.output_tokens = Histogram(
            "inference_optimizer_output_tokens",
            "Output tokens per successful inference request. Approximate "
            "(whitespace-based count), not a real tokenizer -- see "
            "docs/monitoring.md. Its auto-exposed "
            "`_sum` series is the cumulative output-token count: apply "
            "rate(inference_optimizer_output_tokens_sum[5m]) for output "
            "token throughput (requirement 6) -- a separate Counter would "
            "duplicate this same cumulative sum, so none is defined here.",
            ["endpoint"],
            buckets=_OUTPUT_TOKEN_BUCKETS,
            registry=self.registry,
        )

        self.queue_depth = Gauge(
            "inference_optimizer_queue_depth",
            "Requests currently waiting for an admission slot. Always 0 "
            "when admission_mode=\"reject\" (no queueing configured).",
            registry=self.registry,
        )
        self.backend_healthy = Gauge(
            "inference_optimizer_backend_healthy",
            "1 if the most recent /health check reported the backend "
            "healthy, 0 otherwise. Updated only when /health is called.",
            ["backend_type"],
            registry=self.registry,
        )

        self.process_cpu_percent = Gauge(
            "inference_optimizer_process_cpu_percent",
            "This service process's CPU usage percent, sampled on scrape.",
            registry=self.registry,
        )
        self.process_rss_mb = Gauge(
            "inference_optimizer_process_rss_mb",
            "This service process's resident memory (MB), sampled on scrape.",
            registry=self.registry,
        )
        self.system_cpu_percent = Gauge(
            "inference_optimizer_system_cpu_percent",
            "System-wide CPU usage percent, sampled on scrape.",
            registry=self.registry,
        )
        self.system_ram_available_mb = Gauge(
            "inference_optimizer_system_ram_available_mb",
            "System-wide available RAM (MB), sampled on scrape.",
            registry=self.registry,
        )
        self.gpu_available = Gauge(
            "inference_optimizer_gpu_available",
            "1 if a GPU was detected via pynvml at the last scrape, 0 "
            "otherwise (e.g. no NVIDIA GPU, driver, or pynvml installed).",
            registry=self.registry,
        )
        self.gpu_utilization_percent = Gauge(
            "inference_optimizer_gpu_utilization_percent",
            "Device-wide GPU utilization percent (not process-attributed), "
            "sampled on scrape. Unset (absent from scrape output) when no "
            "GPU is available.",
            registry=self.registry,
        )
        self.gpu_memory_used_mb = Gauge(
            "inference_optimizer_gpu_memory_used_mb",
            "Device-wide GPU memory used (MB), sampled on scrape.",
            registry=self.registry,
        )
        self.gpu_memory_total_mb = Gauge(
            "inference_optimizer_gpu_memory_total_mb",
            "Device-wide total GPU memory (MB), sampled on scrape.",
            registry=self.registry,
        )

        self._process = psutil.Process()
        prime_cpu_percent(self._process)

    # -- HTTP-level (every request) --------------------------------------

    def observe_request(
        self, method: str, path: str, status_code: int, duration_seconds: float
    ) -> None:
        self.requests_total.labels(method=method, path=path, status=str(status_code)).inc()
        self.request_duration_seconds.labels(method=method, path=path).observe(duration_seconds)

    def inc_in_flight(self) -> None:
        self.requests_in_flight.inc()

    def dec_in_flight(self) -> None:
        self.requests_in_flight.dec()

    def set_queue_depth(self, depth: int) -> None:
        self.queue_depth.set(depth)

    # -- Inference-level (only /generate, /generate/stream) ---------------

    def record_inference_success(self, endpoint: str, output_text: str) -> None:
        self.inference_requests_total.labels(endpoint=endpoint, outcome="success").inc()
        token_count = approximate_output_tokens(output_text)
        self.output_tokens.labels(endpoint=endpoint).observe(token_count)

    def record_inference_failure(self, endpoint: str, error_type: str) -> None:
        self.inference_requests_total.labels(endpoint=endpoint, outcome="failure").inc()
        self.inference_failures_total.labels(endpoint=endpoint, error_type=error_type).inc()

    def observe_ttft(self, endpoint: str, ttft_seconds: float) -> None:
        self.ttft_seconds.labels(endpoint=endpoint).observe(ttft_seconds)

    # -- Health / resources -------------------------------------------------

    def set_backend_health(self, backend_type: str, healthy: bool) -> None:
        self.backend_healthy.labels(backend_type=backend_type).set(1.0 if healthy else 0.0)

    def refresh_resource_gauges(self) -> None:
        """Pull-based sampling: called once per /metrics scrape rather than on
        a background timer, matching Prometheus's own pull model and avoiding
        a background thread in a process that otherwise has none on this
        path. Any field sample_resources() could not read (missing hardware,
        psutil error) is left unset here rather than overwritten with a
        fabricated 0 -- the gauge simply keeps reporting its last known value,
        or never appears if it has never been set.
        """
        sample = sample_resources(self._process)
        if sample.process_cpu_percent is not None:
            self.process_cpu_percent.set(sample.process_cpu_percent)
        if sample.process_rss_mb is not None:
            self.process_rss_mb.set(sample.process_rss_mb)
        if sample.system_cpu_percent is not None:
            self.system_cpu_percent.set(sample.system_cpu_percent)
        if sample.system_ram_available_mb is not None:
            self.system_ram_available_mb.set(sample.system_ram_available_mb)
        self.gpu_available.set(1.0 if sample.gpu_available else 0.0)
        if sample.gpu_utilization_percent is not None:
            self.gpu_utilization_percent.set(sample.gpu_utilization_percent)
        if sample.gpu_memory_used_mb is not None:
            self.gpu_memory_used_mb.set(sample.gpu_memory_used_mb)
        if sample.gpu_memory_total_mb is not None:
            self.gpu_memory_total_mb.set(sample.gpu_memory_total_mb)

    def render(self) -> bytes:
        self.refresh_resource_gauges()
        return generate_latest(self.registry)
