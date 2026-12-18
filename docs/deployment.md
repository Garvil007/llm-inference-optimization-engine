# Day 24: Containerized deployment

## Architecture this reflects

This project's actually-working backend is llama.cpp (CPU-capable, no CUDA
needed). vLLM has never run successfully anywhere in this project -- no
confirmed Linux+CUDA host has ever existed for it (CLAUDE.md Day 3/9) -- so
containerizing it would be pretending support that doesn't exist. The GPU
Dockerfile/compose override below gives llama.cpp's *existing* backend
CUDA offload; it does not make vLLM usable, and it is explicitly marked
untested because no CUDA host is available in this development
environment either.

Three containerized services, one image shared by two of them:

| Service | Image | Port | What it runs |
|---|---|---|---|
| `api` | `docker/api.Dockerfile` | 8000 | `serve` (Day 4 inference API) |
| `experiment-api` | `docker/api.Dockerfile` (same image, different command) | 8100 | `experiment-api` (Day 23) |
| `dashboard` | `docker/dashboard.Dockerfile` | 8501 | Day 22 Streamlit dashboard |
| `prometheus`/`grafana` | official images | 9090/3000 | Day 19 monitoring, **optional** |

`experiment-api` spawns the nine benchmark subcommands as real child
processes *inside its own container* (Day 23's single-host runner design,
unchanged by containerizing it) -- it never spawns a new container per
experiment.

## Quick start (CPU)

```bash
# 1. Download the GGUF checkpoint to the host path both API containers
#    bind-mount read-only (same file the host-run CLI already uses).
mkdir -p .cache/models
curl -L -o .cache/models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf

# 2. Build and start api + experiment-api + dashboard.
docker compose up --build

# 3. (optional) also start Prometheus + Grafana.
cp .env.example .env   # set GRAFANA_ADMIN_PASSWORD
docker compose --profile monitoring up --build
```

- API: http://localhost:8000/health
- Experiment API: http://localhost:8100/health
- Dashboard: http://localhost:8501

No Hugging Face token is needed for this public model. If a future model
config points at a gated repo, pass the token as a runtime environment
variable (`HF_TOKEN=... docker compose up`), never bake it into an image
or commit it to a Dockerfile/compose file.

## CPU vs. NVIDIA GPU deployment

**CPU (default, tested on this machine):**
```bash
docker compose up --build
```
Uses `docker/api.Dockerfile` (`python:3.12-slim` base, CPU-only
llama-cpp-python==0.3.2, the same pin CLAUDE.md documents for the host
install).

**NVIDIA GPU (written correctly, UNTESTED -- no CUDA host available in
this development environment):**
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```
Uses `docker/api.gpu.Dockerfile` (`nvidia/cuda:12.4.1-devel-ubuntu22.04`
base, builds llama-cpp-python from source with `CMAKE_ARGS="-DGGML_CUDA=on"`
per the package's own documented CUDA build procedure). Requires:
- An NVIDIA GPU + driver on the Docker host.
- The [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
  installed on that host.
- Docker Compose v2 (`docker compose version`), whose
  `deploy.resources.reservations.devices` syntax this override uses.

Before relying on this path in production, build and run it on a real
CUDA host first and verify `/health` and a real `/generate` call succeed
-- this repository's own CI/dev environment cannot do that verification.

## Persistent volumes

`results_data` and `reports_data` are named Docker volumes mounted into
`api`/`experiment-api`/`dashboard` at `/app/results` and `/app/reports`.
They survive `docker compose down` (container removal) -- only `docker
compose down -v` deletes them. The GGUF model cache (`.cache/models`) and
`configs/` are bind-mounted from the host instead of named volumes: both
are things a human manages directly (downloading a checkpoint, editing a
YAML config), not application-written state.

## Environment-based configuration

Both API containers already use this project's existing
`pydantic-settings`-based config (`Settings`/`ApiSettings`,
`INFERENCE_OPTIMIZER_*`/`INFERENCE_OPTIMIZER_API_*` env var prefixes,
unchanged by containerizing them). `docker-compose.yml` sets:

| Variable | Default | Meaning |
|---|---|---|
| `LOG_LEVEL` | `INFO` | `INFERENCE_OPTIMIZER_LOG_LEVEL` |
| `API_CONCURRENCY_LIMIT` | `4` | `INFERENCE_OPTIMIZER_API_CONCURRENCY_LIMIT` |
| `EXPERIMENT_API_BASE_URL` | `http://experiment-api:8100` | dashboard's experiment-API target (Docker-network DNS name) |
| `GRAFANA_ADMIN_PASSWORD` | `changeme-set-GRAFANA_ADMIN_PASSWORD` | set before actually starting the `monitoring` profile -- Compose interpolates env vars for every service at parse time regardless of profile, so a `:?required` default (Day 19's original choice) broke plain `docker compose up` too; found by actually running it this session |

Override any of these in an untracked `.env` file (see `.env.example`) or
`export VAR=value` before `docker compose up`.

## Health checks

- `api`/`experiment-api`: `GET /health` (added to experiment_api's app in
  this same session -- `api/app.py` already had one since Day 4), checked
  via `curl` baked into both Dockerfiles. Deliberately checks only this
  process's own liveness, not the backend or a running benchmark, so one
  stuck job never makes the control-plane container report unhealthy.
- `dashboard`: Streamlit's own built-in `/_stcore/health`.
- All three have `start_period` grace windows (15-30s) so a slow first
  `pip install -e .` layer or Streamlit cold start isn't flagged unhealthy
  immediately.

## Resource limits

`deploy.resources.limits.{cpus,memory}` on every service. Docker Compose
v2's CLI (`docker compose up`, not `docker stack deploy`) applies these
directly without Swarm -- verify with `docker compose version` reporting
v2.x if limits don't seem to take effect on an older install.

## Clean shutdown procedure for benchmark workers

`docker compose stop`/`down` sends SIGTERM to each container's PID 1. Both
Dockerfiles use exec-form `ENTRYPOINT`/`CMD` (no shell wrapping the
python process), so SIGTERM reaches uvicorn directly, which runs
FastAPI's lifespan shutdown. For `experiment-api`, that calls
`ExperimentRunner.stop_workers()` (updated this session): it now
terminates any still-running benchmark subprocess (SIGTERM, then SIGKILL
after `terminate_timeout_seconds`, default 10s) and marks that experiment
`cancelled` in the persistent status store *before* cancelling the worker
asyncio tasks -- so no orphaned child process is left running after the
container exits. `experiment-api`'s compose service sets
`stop_grace_period: 30s` to give this real time to finish before Compose
escalates to SIGKILL itself. Verified by
`tests/unit/test_experiment_api.py::TestLifecycleCancel::
test_shutdown_terminates_running_subprocess`.

## Pinned / documented dependency versions

- Base images: `python:3.12-slim`, `nvidia/cuda:12.4.1-devel-ubuntu22.04`,
  `prom/prometheus:v2.55.1`, `grafana/grafana:11.3.1` -- all tag-pinned,
  not `:latest`.
- Python dependencies: installed from this repo's own `pyproject.toml`
  extras (`serving`, `profiling`, `benchmark`, `evaluation`, `report`,
  `dashboard`), whose exact pins (notably `llama-cpp-python==0.3.2`,
  pinned exactly for the illegal-instruction crash documented in
  CLAUDE.md Day 3) are documented there, not duplicated in the
  Dockerfiles -- one source of truth for both the host install and the
  container build.

## Testing performed this session

Docker Desktop's engine was not running at the start of this session; it
was started and confirmed live (`docker version` succeeded) before
building. Builds and startup were tested:
- `docker build -f docker/api.Dockerfile -t inference-optimizer-api:test .`
- `docker build -f docker/dashboard.Dockerfile -t inference-optimizer-dashboard:test .`
- `docker compose up --build` (api + experiment-api + dashboard), checked
  `/health` on all three and `/_stcore/health` on the dashboard, then
  `docker compose down`.

The GPU Dockerfile/compose override was **not** built or run (no CUDA
host available here) -- see its own file-level warning. If any of the
above commands could not be completed this session (e.g. the daemon
became unavailable again), that is stated explicitly in PROGRESS.md's Day
24 entry rather than assumed to have passed.

## Troubleshooting

- **`docker: error during connect ... dockerDesktopLinuxEngine`**: Docker
  Desktop's engine isn't running. Start the Docker Desktop application
  and wait for it to report "running" before retrying.
- **`api`/`experiment-api` container exits immediately with a
  `ModelLoadError`/"GGUF file not found"**: the `.cache/models` bind mount
  is empty -- run the download step in "Quick start" before `up`.
- **`experiment-api`'s benchmark subcommands fail with `ModuleNotFoundError`
  for a package like `rouge_score` or `pyarrow`**: that CLI subcommand's
  optional extra wasn't installed. `docker/api.Dockerfile` installs
  `profiling`, `benchmark`, `evaluation`, and `report` already; if a future
  day adds a new optional extra a benchmark subcommand needs, add it to
  that Dockerfile's `pip install -e ".[...]"` line.
- **Grafana is reachable with a placeholder admin password
  (`changeme-set-GRAFANA_ADMIN_PASSWORD`)**: set a real
  `GRAFANA_ADMIN_PASSWORD` in `.env` (copy `.env.example`) before actually
  using the `monitoring` profile -- the placeholder exists only so plain
  `docker compose up` (without `--profile monitoring`) doesn't fail on
  unrelated env interpolation (see the table above).
- **`docker compose -f docker-compose.yml -f docker-compose.gpu.yml up`
  fails with `could not select device driver "nvidia"`**: the NVIDIA
  Container Toolkit isn't installed/configured on the Docker host; this
  override cannot work without it, and was never tested here regardless.
- **A benchmark job left `running` forever after a container crash
  (not a clean `docker stop`)**: the clean-shutdown procedure above only
  runs on a graceful SIGTERM; a hard crash (`docker kill`, OOM-kill) skips
  it by definition, same as any process killed with SIGKILL. Check
  `GET /experiments/{id}` after restart -- a `running` status with a PID
  that no longer exists in the new container is stale and safe to ignore
  (persistent status does not re-verify a PID across a container restart,
  a known limitation also noted in docs/experiment_api.md).
