# Contributing

This project started as a 28-day solo build log (see `PROGRESS.md`), but the
code and docs are structured to take outside contributions. This file covers
what you need to get a change merged.

## Before you start

- Check `PROGRESS.md` and `ARCHITECTURE.md` first — they explain *why* things
  are built the way they are (e.g. why `llama-cpp-python` is pinned to
  `0.3.2`, why vLLM is a hardware-gated scaffold on Windows, why GPU memory
  readings are device-wide). A PR that "fixes" one of these without reading
  the rationale will likely get asked to revert.
- For anything beyond a small fix, open an issue describing the change
  before writing code, especially if it touches `backends/`, `api/`, or
  adds a new CLI subcommand — these have the most cross-module coupling.

## Development setup

```bash
python -m venv .venv
.venv\Scripts\activate       # Windows
source .venv/bin/activate    # Linux/macOS

pip install -e ".[dev]"
```

Cross-platform task runner (works without `make` on Windows):

```bash
python tasks.py lint     # ruff + mypy
python tasks.py format   # ruff format + autofix
python tasks.py test     # pytest with coverage
```

Equivalent `make lint` / `make format` / `make test` targets exist for
Unix/WSL users.

## Required before opening a PR

1. **Lint and type-check pass**: `ruff check src tests` and
   `mypy src/inference_optimizer` — same checks CI runs.
2. **Tests pass**: `pytest tests/unit tests/integration -q`. All of this
   project's existing tests mock the backend/subprocess layer — no GPU, no
   real model weights, and no real llama.cpp/vLLM process are needed to run
   the suite (see `.github/workflows/ci.yml`).
3. **New behavior has a test.** This project follows TDD throughout — a
   feature or bug fix PR without a test covering it will be asked for one.
4. **No fabricated numbers.** This is a hard project rule, not a style
   preference: never hardcode a benchmark/throughput/latency/quality number
   that wasn't actually measured on a real run. If you can't run something
   on your hardware (e.g. the GPU backend), say so explicitly in the PR
   description instead of estimating.
5. **Docs updated** when behavior changes — most modules have a matching
   `docs/<module>.md`; update it in the same PR, not as a follow-up.

## Commit style

Conventional commits: `feat:`, `fix:`, `refactor:`, `docs:`, `test:`,
`chore:`, `perf:`, `ci:`. One logical change per commit where practical.

## Code style

- Many small, cohesive files over few large ones (typical module: 200-400
  lines, 800 max).
- Explicit error handling at every boundary; no silently swallowed
  exceptions.
- No speculative abstraction — build what the current task needs, not what
  a hypothetical future one might.
- Type hints throughout; `mypy` is part of CI, not optional.

## Reporting security issues

No dedicated security contact exists yet for this project. Please open a
regular GitHub issue; avoid including real credentials or production data in
it (this project itself never stores real secrets in the repo — see
`.env.example`).

## Scope note on hardware-gated code

Several areas of this codebase (vLLM backend, GPU batching config, the
`gpu-benchmark.yml` workflow) are explicitly marked as untested on this
project's dev machine (Windows, no confirmed CUDA host) rather than removed.
If you have access to a Linux+CUDA machine and want to validate or extend
that path, that is one of the most valuable contributions available — please
report exact commands and real output, following the same
measured-not-estimated rule above.
