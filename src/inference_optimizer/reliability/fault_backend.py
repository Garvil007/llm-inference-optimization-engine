"""FaultInjectingBackend: a controllable InferenceBackend double used by both
the automated unit tests (mocked backend, requirement "Build automated
fault-injection tests with a mocked backend") and the in-process reliability
runner. No subprocess, no real model -- same spirit as test_api.py's
FakeBackend, generalized to the fault scenarios this day's brief lists.

Each FaultScenario models one failure mode from the Day 18 brief:

- "none": normal generation (chunks/delay configurable) -- the baseline to
  compare every other scenario's latency/failure rate against.
- "not_responding": backend unreachable -- health_check reports unhealthy and
  every generate_stream call raises BackendConnectionError immediately.
- "hang": generate_stream never completes within any reasonable deadline
  (sleeps `hang_seconds`, far longer than the configured request timeout) --
  exercises the client/server request-timeout path, not a crash.
- "process_terminated": simulates a worker/backend process dying outright --
  generate_stream raises BackendConnectionError, same as a closed connection.
- "crash_mid_stream": yields `crash_after_chunks` chunks successfully, then
  raises BackendConnectionError -- exercises partial-streaming-response
  handling (the client/caller sees some real output before the failure).
- "oom": raises MemoryError immediately -- simulates the backend failing to
  allocate (e.g. KV cache) under memory pressure, without this process
  actually allocating anything close to exhausting host memory.

`stop()`/`start()` toggle an internal "process down" flag so a controlled
restart-and-recovery scenario (requirement 10) can be modeled directly: call
stop() mid-run (process_terminated-equivalent), then start() again, and
health_check()/generate_stream() go back to healthy/successful.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Literal

from inference_optimizer.backends.base import InferenceBackend
from inference_optimizer.backends.models import BackendConfig, HealthStatus, ModelConfig
from inference_optimizer.exceptions import BackendConnectionError, ResourceExhaustedError

FaultScenario = Literal[
    "none",
    "not_responding",
    "hang",
    "process_terminated",
    "crash_mid_stream",
    "oom",
]


def default_fault_model_config(context_limit: int = 2048) -> ModelConfig:
    return ModelConfig(
        name="fault-test-model",
        tokenizer="fault/tokenizer",
        revision="deadbeef",
        context_limit=context_limit,
        quantization="Q4_K_M",
        license="apache-2.0",
    )


class FaultInjectingBackend(InferenceBackend):
    def __init__(
        self,
        scenario: FaultScenario = "none",
        model_config: ModelConfig | None = None,
        chunks: list[str] | None = None,
        delay_seconds: float = 0.0,
        hang_seconds: float = 30.0,
        crash_after_chunks: int = 1,
    ) -> None:
        super().__init__(
            model_config or default_fault_model_config(), BackendConfig(backend_type="llama-cpp")
        )
        self._scenario = scenario
        self._chunks = chunks if chunks is not None else ["Hello", " world"]
        self._delay_seconds = delay_seconds
        self._hang_seconds = hang_seconds
        self._crash_after_chunks = crash_after_chunks
        self._running = False
        self.call_count = 0
        """Number of generate_stream invocations attempted so far -- lets a
        caller (e.g. the recovery scenario) tell before-recovery calls from
        after-recovery calls without a separate counter."""

    @property
    def scenario(self) -> FaultScenario:
        return self._scenario

    def set_scenario(self, scenario: FaultScenario) -> None:
        """Lets the restart/recovery runner flip the fault off mid-run (e.g.
        "process_terminated" -> "none") without constructing a new backend,
        matching a real operator fixing the underlying fault and restarting."""
        self._scenario = scenario

    async def start(self) -> None:
        self._running = True

    async def stop(self) -> None:
        self._running = False

    async def health_check(self) -> HealthStatus:
        if not self._running or self._scenario == "not_responding":
            return HealthStatus(
                healthy=False,
                backend_type="llama-cpp",
                detail="Backend not responding.",
                model_loaded=False,
            )
        return HealthStatus(
            healthy=True, backend_type="llama-cpp", detail="ok", model_loaded=True
        )

    async def generate_stream(self, prompt: str, **params: object) -> AsyncIterator[str]:
        self.call_count += 1
        if not self._running or self._scenario == "process_terminated":
            raise BackendConnectionError("Backend process terminated or not started.")
        if self._scenario == "not_responding":
            raise BackendConnectionError("Connection refused: backend not responding.")
        if self._scenario == "oom":
            raise ResourceExhaustedError(
                "Simulated OOM: insufficient memory to allocate KV cache."
            )
        if self._scenario == "hang":
            await asyncio.sleep(self._hang_seconds)
            yield "unreachable"  # pragma: no cover - never reached before a timeout fires
            return
        if self._scenario == "crash_mid_stream":
            for index, chunk in enumerate(self._chunks):
                if index >= self._crash_after_chunks:
                    raise BackendConnectionError("Backend crashed mid-stream.")
                if self._delay_seconds:
                    await asyncio.sleep(self._delay_seconds)
                yield chunk
            raise BackendConnectionError("Backend crashed mid-stream.")
        for chunk in self._chunks:
            if self._delay_seconds:
                await asyncio.sleep(self._delay_seconds)
            yield chunk
