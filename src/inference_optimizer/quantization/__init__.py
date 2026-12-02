"""Day 9 quantization benchmarking framework: a configuration matrix of
QuantizationExperimentSpecs, each run as a Day 6 baseline against identical
prompts/sampling/output-length settings, compared in a table that explicitly
flags cross-backend confounding, plus bar-chart plots and a Markdown
findings document. See docs/quantization.md.
"""

from inference_optimizer.quantization.comparison import (
    build_comparison_rows,
    write_comparison_csv,
)
from inference_optimizer.quantization.config import (
    QuantizationMatrixConfig,
    load_quantization_matrix,
)
from inference_optimizer.quantization.findings import (
    render_findings_markdown,
    write_findings_markdown,
)
from inference_optimizer.quantization.models import (
    QuantizationComparisonRow,
    QuantizationExperimentResult,
    QuantizationExperimentSpec,
    QuantizationMatrixReport,
)
from inference_optimizer.quantization.runner import run_quantization_matrix

__all__ = [
    "QuantizationExperimentSpec",
    "QuantizationExperimentResult",
    "QuantizationComparisonRow",
    "QuantizationMatrixReport",
    "QuantizationMatrixConfig",
    "load_quantization_matrix",
    "run_quantization_matrix",
    "build_comparison_rows",
    "write_comparison_csv",
    "render_findings_markdown",
    "write_findings_markdown",
]
