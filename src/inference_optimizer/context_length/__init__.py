"""Day 12 context-length / KV-cache benchmarking framework.

For each configured input-length target (approximately 128/512/1024/2048/4096
tokens, subject to the model's `context_limit`), this measures:

1. Sequential (concurrency = 1) TTFT/TPOT/end-to-end latency/failure rate,
   driven directly against the backend (reuses baseline.runner's
   run_one_against_backend, same convention as Day 11's batching module).
2. Peak process RSS and device-wide GPU memory (Day 8's BackgroundProfiler,
   plus explicit before/after snapshots -- see runner.py's docstring for
   what "peak" means here and its limitations).
3. Throughput and failure rate at one fixed concurrency level, via a real
   HTTP concurrency sweep (Day 10's loadtest.run_closed_loop) against an
   in-process ASGI copy of the Day 4 API -- same pattern as Day 11's
   batching module, with the same known SSE-timing caveat (see
   docs/context_length.md).

Optional backend-supported experiments (llama.cpp only; see backends/models.py's
LlamaCppCacheConfig) compare prefix-caching on/off and cache-capacity settings,
and explicitly distinguish genuine KV-cache prefix reuse (llama.cpp's own
longest-token-prefix state reload) from merely re-sending identical text --
see docs/context_length.md.
"""

from inference_optimizer.context_length.comparison import build_comparison_rows
from inference_optimizer.context_length.config import (
    ContextLengthMatrixConfig,
    load_context_length_matrix,
)
from inference_optimizer.context_length.findings import (
    build_cache_effect_findings,
    render_findings_markdown,
    write_findings_markdown,
)
from inference_optimizer.context_length.models import (
    CacheEffectFinding,
    ContextLengthComparisonRow,
    ContextLengthExperimentResult,
    ContextLengthExperimentSpec,
    ContextLengthMatrixReport,
)
from inference_optimizer.context_length.persistence import write_comparison_csv, write_report_json
from inference_optimizer.context_length.runner import run_context_length_matrix

__all__ = [
    "ContextLengthMatrixConfig",
    "load_context_length_matrix",
    "ContextLengthExperimentSpec",
    "ContextLengthExperimentResult",
    "ContextLengthComparisonRow",
    "CacheEffectFinding",
    "ContextLengthMatrixReport",
    "build_comparison_rows",
    "build_cache_effect_findings",
    "render_findings_markdown",
    "write_findings_markdown",
    "write_comparison_csv",
    "write_report_json",
    "run_context_length_matrix",
]
