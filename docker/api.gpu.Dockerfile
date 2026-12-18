# Day 24: NVIDIA GPU variant of the control-plane image.
#
# UNTESTED ON THIS MACHINE: this project's dev environment is Windows with
# no confirmed Linux+CUDA host (CLAUDE.md hardware ground truth, and the
# same documented gap behind vLLM's scaffold-only status since Day 3/9).
# This Dockerfile is written to the correct, documented llama-cpp-python
# CUDA build procedure (https://github.com/abetlen/llama-cpp-python#installation-with-hardware-acceleration)
# but has never actually been built or run here -- do not assume it works
# without building and testing it on a real NVIDIA+CUDA host first. This is
# the same "do not pretend GPU support exists on unsupported platforms"
# rule the brief states explicitly, applied here rather than skipped.
#
# vLLM remains out of scope regardless of this Dockerfile: it has no
# official native Windows build and was never confirmed working on any
# host available to this project (see CLAUDE.md Day 3/9). This image only
# gives llama.cpp's existing, working backend GPU offload -- it does not
# make vLLM usable.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS base

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3-pip cmake build-essential curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

# CMAKE_ARGS enables CUDA offload in llama-cpp-python's build (the package's
# own documented env var for this) -- FORCE_CMAKE=1 bypasses its prebuilt-
# wheel fast path so it actually compiles against this image's CUDA
# toolkit instead of silently installing a CPU-only wheel.
ENV CMAKE_ARGS="-DGGML_CUDA=on"
ENV FORCE_CMAKE=1

RUN python3.12 -m pip install --no-cache-dir -e ".[serving,profiling,benchmark,evaluation,report]"

RUN mkdir -p /app/.cache/models /app/results /app/reports

ENTRYPOINT ["python3.12", "-m", "inference_optimizer"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
