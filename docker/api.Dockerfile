# Day 24: control-plane image (CPU). Runs either `serve` (inference API) or
# `experiment-api` (Day 23's experiment management API) -- same image, two
# compose services, different CMD. Both need the full `serving` extra
# (llama-cpp-python, uvicorn, fastapi) because `experiment-api` launches the
# nine benchmark subcommands as real child processes inside this container,
# and several of those (baseline, quantization-benchmark, batching-benchmark,
# context-benchmark, simulate) start a llama.cpp backend themselves.
#
# llama-cpp-python is pinned to exactly 0.3.2 via pyproject.toml's `serving`
# extra (not duplicated here): newer prebuilt CPU wheels crash with an
# illegal-instruction error on this project's own dev machine (CLAUDE.md,
# Day 3) -- the same pin applies in this image since it installs from the
# same pyproject.toml, not a separate requirements file.
FROM python:3.12-slim AS base

# build-essential + cmake: llama-cpp-python's sdist falls back to building
# from source if no matching prebuilt wheel exists for this base image's
# glibc/Python ABI; curl: used by the documented GGUF-download step and by
# the Docker Compose healthcheck (no separate healthcheck tool image).
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

# --no-cache-dir keeps the image smaller; the `serving` extra's exact pins
# (llama-cpp-python==0.3.2, fastapi, uvicorn, sse-starlette, prometheus-client)
# live in pyproject.toml, documented there, not duplicated here.
RUN pip install --no-cache-dir -e ".[serving,profiling,benchmark,evaluation,report]"

# No model file, no HF token, and no .env are ever COPYed into this image --
# the GGUF checkpoint is mounted as a volume at runtime (see docker-compose.yml
# and docs/deployment.md) and any HF_TOKEN needed for a gated model is passed
# as a runtime environment variable, never baked into a layer.
RUN mkdir -p /app/.cache/models /app/results /app/reports

# Exec form: signals (SIGTERM from `docker stop`) reach the python process
# directly, no shell in between -- required for the Day 24 clean-shutdown
# procedure (experiment_api/runner.py's stop_workers()) to actually run.
ENTRYPOINT ["python", "-m", "inference_optimizer"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
