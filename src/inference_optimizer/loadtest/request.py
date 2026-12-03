"""Issues one /generate/stream request and builds a RequestOutcome. Shared by
closed_loop.py and open_loop.py so both modes measure TTFT/TPOT/latency the
same way.

Reuses benchmark/client.py's `_consume_sse_stream` (same SSE parsing: three
clock samples per request -- start, first non-empty content, completion --
never one per chunk) rather than duplicating it, since the wire format and
timing semantics are identical to Day 4's benchmark client; only what wraps
it (phase tagging, queue-wait, status-code capture, no-retry policy) differs.

No retries: a failed request is recorded as failed and returned immediately
(requirement 8 -- retries are disabled by default to preserve benchmark
accuracy; a retried request would hide real failure/latency behavior behind
an artificially-successful aggregate).
"""

from __future__ import annotations

import time
from collections.abc import Callable

import httpx

from inference_optimizer.benchmark.client import _consume_sse_stream
from inference_optimizer.benchmark.token_counter import TokenCounter
from inference_optimizer.loadtest.models import Phase, RequestOutcome

Clock = Callable[[], float]


async def issue_request(
    client: httpx.AsyncClient,
    client_id: int,
    request_index: int,
    phase: Phase,
    prompt: str,
    generate_params: dict[str, object],
    timeout_seconds: float,
    token_counter: TokenCounter | None,
    scheduled_at_perf: float | None = None,
    clock: Clock = time.perf_counter,
) -> RequestOutcome:
    issued_at_perf = clock()
    queue_wait_ms = (
        (issued_at_perf - scheduled_at_perf) * 1000 if scheduled_at_perf is not None else None
    )
    payload: dict[str, object] = {"prompt": prompt, **generate_params}
    status_code: int | None = None

    try:
        async with client.stream(
            "POST", "/generate/stream", json=payload, timeout=timeout_seconds
        ) as response:
            status_code = response.status_code
            response.raise_for_status()
            output_text, start_perf, first_token_perf, end_perf, stream_error = (
                await _consume_sse_stream(response.aiter_lines(), clock)
            )
    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code
        now = clock()
        return RequestOutcome(
            client_id=client_id,
            request_index=request_index,
            phase=phase,
            scheduled_at_perf=scheduled_at_perf,
            issued_at_perf=issued_at_perf,
            queue_wait_ms=queue_wait_ms,
            success=False,
            status_code=status_code,
            error=f"HTTP {status_code}: {exc}",
            latency_ms=(now - issued_at_perf) * 1000,
        )
    except httpx.HTTPError as exc:
        now = clock()
        return RequestOutcome(
            client_id=client_id,
            request_index=request_index,
            phase=phase,
            scheduled_at_perf=scheduled_at_perf,
            issued_at_perf=issued_at_perf,
            queue_wait_ms=queue_wait_ms,
            success=False,
            status_code=status_code,
            error=f"HTTP error: {exc}",
            latency_ms=(now - issued_at_perf) * 1000,
        )

    latency_ms = (end_perf - start_perf) * 1000
    ttft_ms = (first_token_perf - start_perf) * 1000 if first_token_perf is not None else None
    success = stream_error is None

    token_count: int | None = None
    tpot_ms: float | None = None
    throughput: float | None = None
    if success and token_counter is not None:
        token_count = token_counter.count(output_text)
        if token_count is not None:
            if token_count >= 2 and ttft_ms is not None:
                tpot_ms = (latency_ms - ttft_ms) / (token_count - 1)
            if latency_ms > 0:
                throughput = token_count / (latency_ms / 1000)

    return RequestOutcome(
        client_id=client_id,
        request_index=request_index,
        phase=phase,
        scheduled_at_perf=scheduled_at_perf,
        issued_at_perf=issued_at_perf,
        queue_wait_ms=queue_wait_ms,
        success=success,
        status_code=status_code,
        error=stream_error,
        ttft_ms=ttft_ms,
        latency_ms=latency_ms,
        tpot_ms=tpot_ms,
        output_tokens_per_second=throughput,
    )
