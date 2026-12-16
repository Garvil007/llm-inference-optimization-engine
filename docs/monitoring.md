# Day 19: production-style monitoring

Real Prometheus metrics (`prometheus_client`, not Day 4's hand-rolled text
exposition) wired into the FastAPI service, plus a local Prometheus +
Grafana stack for inspecting them.

## What changed in the service

`src/inference_optimizer/api/metrics.py` was rewritten around
`prometheus_client`. Each `Metrics` instance owns its own `CollectorRegistry`
(not the global default one), because `create_app()` is called repeatedly
within one process across this project's test suite, and the default
registry would raise on the second registration of the same metric name.

### Metrics exposed at `/metrics`

| Metric | Type | Labels | Brief item |
|---|---|---|---|
| `inference_optimizer_requests_total` | Counter | `method`, `path`, `status` | 1 |
| `inference_optimizer_inference_requests_total` | Counter | `endpoint`, `outcome` | 1, 2 |
| `inference_optimizer_inference_failures_total` | Counter | `endpoint`, `error_type` | 2 |
| `inference_optimizer_request_duration_seconds` | Histogram | `method`, `path` | 3 |
| `inference_optimizer_ttft_seconds` | Histogram | `endpoint` (stream only) | 4 |
| `inference_optimizer_output_tokens` | Histogram | `endpoint` | 5, 6 |
| `inference_optimizer_requests_in_flight` | Gauge | — | 7 |
| `inference_optimizer_queue_depth` | Gauge | — | 8 |
| `inference_optimizer_backend_healthy` | Gauge | `backend_type` | 9 |
| `inference_optimizer_process_cpu_percent` / `_rss_mb` | Gauge | — | 10 |
| `inference_optimizer_system_cpu_percent` / `_ram_available_mb` | Gauge | — | 10 |
| `inference_optimizer_gpu_available` / `_utilization_percent` / `_memory_used_mb` / `_memory_total_mb` | Gauge | — | 10 |

### Why there is no separate "output tokens total" counter

A Prometheus `Histogram` already exposes a cumulative `<name>_sum` series
(the running total of every observed value) alongside its buckets. Item 6
("output token throughput counters") is satisfied by
`rate(inference_optimizer_output_tokens_sum[5m])` directly on the histogram
-- a separate `Counter` would just duplicate that same running total under
a different name, so none is defined.

### Real histograms, not averaged percentiles

Day 4's original `api/metrics.py` only tracked `duration_sum`/`duration_count`
-- enough to compute a mean, never a real percentile (averaging several
pre-computed p95s is not a valid p95). Every histogram here now exposes real
bucket counts (`_bucket{le=...}`), so Grafana/PromQL computes percentiles
with `histogram_quantile()` over actual data. See the dashboard's "Request
duration p50/p95/p99" and "TTFT p50/p95/p99" panels.

### Bounded label cardinality

Every label here is drawn from a small, closed set fixed in code, never from
request content:
- `path`/`endpoint`: the service's own fixed routes (`/generate`,
  `/generate/stream`, `/health`, `/models`, `/metrics`).
- `method`: `GET`/`POST`.
- `status`: HTTP status codes actually returned by this service.
- `error_type`: exception class names from this project's own exception
  hierarchy, or a fixed admission-control string (`too_many_requests`,
  `insufficient_memory`, `generation_timeout`, `context_limit_exceeded`,
  `validation_error`).
- `backend_type`: the configured backend (`llama-cpp` or `vllm`).

**Never labeled**: request ID, raw prompt text, or any other value that
scales with traffic. `tests/unit/test_metrics.py::TestMetricsViaApi::
test_no_metric_label_contains_a_request_id_or_raw_prompt` asserts this
directly against a real request/response round trip.

### Output token counts are approximate

`approximate_output_tokens()` in `api/metrics.py` reuses
`benchmark/token_counter.py`'s `WhitespaceApproxCounter` -- a whitespace
split, not a real tokenizer. This project's real-tokenizer path
(`HFTokenizerCounter`) is deliberately not wired into the `/generate`/
`/generate/stream` hot path, the same decision Day 18 made for the
context-limit guard, to avoid an extra per-request tokenizer load. The
metric's HELP text says "approximate" explicitly.

### CPU/GPU sampling

`Metrics.refresh_resource_gauges()` reuses `profiler/sampler.py`'s
`sample_resources()` (the same psutil/pynvml code Day 8's background
profiler uses) and is called once per `/metrics` scrape -- a pull, not a
background thread, matching Prometheus's own pull model. Any field
`sample_resources()` could not read (no GPU, a psutil error) is left unset
rather than written as a fabricated `0`; the gauge simply keeps its last
value, or never appears if it was never set. `gpu_available` is always set
(1 or 0) so "no GPU" is visible rather than silent.

## Running the stack

```
# 1. Start the service on the host (not in a container -- see below)
pip install -e ".[serving]"
python -m inference_optimizer serve
# -> http://localhost:8000/metrics

# 2. Set a Grafana admin password (no default is baked in -- compose fails
#    fast if GRAFANA_ADMIN_PASSWORD is unset)
cp .env.example .env && edit .env

# 3. Start Prometheus + Grafana (bound to 127.0.0.1 only, not 0.0.0.0)
docker compose up
# Prometheus: http://localhost:9090  (check Status > Targets for scrape health)
# Grafana:    http://localhost:3000  (anonymous viewer access enabled;
#             admin login uses the password from .env)
```

The "Inference Optimizer" dashboard is provisioned automatically
(`monitoring/grafana/provisioning/dashboards/dashboard.yml` points Grafana at
`monitoring/grafana/dashboards/inference_optimizer.json`), reading from the
auto-provisioned Prometheus datasource
(`monitoring/grafana/provisioning/datasources/datasource.yml`).

### Why the service itself isn't in docker-compose.yml

This machine's `llama-cpp-python==0.3.2` pin and GGUF checkpoint setup
(CLAUDE.md's hardware ground truth) are already fragile outside a plain
Windows Python venv -- containerizing the serving process is its own
undertaking, out of scope for Day 19. `monitoring/prometheus.yml` scrapes
the host-run server via `host.docker.internal`, which Docker Desktop
resolves automatically on Windows (the `extra_hosts: host-gateway` entry in
`docker-compose.yml` is the Linux-container-on-Windows-host form of the
same alias).

### Scrape verification: not run this session

`docker version` was checked during this session and returned
`error during connect: ... dockerDesktopLinuxEngine ...` -- Docker Desktop's
engine was not running at the time, only its CLI/compose plugin. Per this
project's rule against fabricating results: **live scrape verification
against a running Prometheus container was not performed this session.**
To verify it yourself once Docker Desktop is running:

```
python -m inference_optimizer serve &            # or a separate terminal
docker compose up -d
curl http://localhost:9090/api/v1/targets        # look for "health":"up"
                                                  # under job "inference_optimizer"
```

What **was** verified this session (measured, not assumed):
- `monitoring/grafana/dashboards/inference_optimizer.json` parses as valid
  JSON (`python -c "import json; json.load(open(...))"`).
- `docker compose version` reports `v2.31.0-desktop.2` is installed.
- Every PromQL expression in the dashboard references a metric name that
  `tests/unit/test_metrics.py` confirms the service actually emits.

## Tests

`tests/unit/test_metrics.py` (12 tests, all passing): registry isolation
across repeated `create_app()` calls, real histogram buckets present (not
just a sum/count), in-flight/queue-depth gauges track `inc`/`dec`/`set`
calls exactly, backend-health gauge reflects the last `/health` check,
resource gauges never fabricate a missing GPU, a successful `/generate`
increments the right success/token series, a 422 validation error is
recorded under the bounded `validation_error` error_type, the `/metrics`
content-type is the real Prometheus exposition format
(`text/plain; version=0.0.4; charset=utf-8`), streaming requests record a
real TTFT and success, and no metric label ever contains the request ID or
raw prompt used in the same test's own request.

Full local run this session: `pytest tests/unit -q` -> 384 passed, 3 failed
(the pre-existing, unrelated `test_hardware_detector.py::TestDetectGPU`
failures documented since Day 16/18 -- this real machine's working `pynvml`
install defeats those tests' nvidia-smi-fallback monkeypatches; out of
scope here). `ruff check` and `mypy` both clean on every touched file.

## Known limitations

- No live container-based scrape verification this session (Docker
  Desktop's engine wasn't running) -- see above for how to do it.
- CPU/GPU gauges are sampled synchronously on each `/metrics` scrape, not
  continuously: a spike between two scrapes is invisible, same tradeoff
  Day 8's pull-vs-push design note already accepts elsewhere in this
  project.
- Output token counts/throughput are an approximate whitespace count, not
  a real tokenizer count (see above).
- `queue_depth` is sampled at request entry/exit in the HTTP middleware, not
  continuously; it is exact at those instants but can miss a depth change
  between two requests under very bursty load.
- The Grafana dashboard ships with reasonable default panels but is not
  tuned against a real sustained-load run the way Day 10-18's load/
  reliability reports were; treat its exact look as a starting point, not a
  validated baseline.
