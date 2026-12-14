"""Confidence intervals for small evaluation samples. Stdlib-only (no scipy):
Wilson score interval for binary-correctness proportions (qa/structured_extraction/
math_reasoning/coding accuracy), and a normal-approximation interval for continuous
scores (summarization's ROUGE-L) where a proportion isn't the right model.

Both are explicitly labeled with their sample size so callers never read a tight-
looking interval from n=4 as strong evidence -- see docs/evaluation.md.
"""

from __future__ import annotations

import math
import statistics

from inference_optimizer.evaluation.models import ConfidenceInterval

_Z_95 = 1.959963984540054


def wilson_interval(successes: int, n: int, z: float = _Z_95) -> ConfidenceInterval:
    """Wilson score interval for a binomial proportion -- more reliable than the
    naive normal approximation at small n or extreme proportions (0 or 1 correct),
    both of which are routine here with 4 examples per task.
    """
    if n <= 0:
        raise ValueError("n must be positive to compute a confidence interval")

    p_hat = successes / n
    denominator = 1 + z**2 / n
    center = (p_hat + z**2 / (2 * n)) / denominator
    half_width = (z * math.sqrt((p_hat * (1 - p_hat) / n) + (z**2 / (4 * n**2)))) / denominator

    return ConfidenceInterval(
        point_estimate=p_hat,
        lower=max(0.0, center - half_width),
        upper=min(1.0, center + half_width),
        method="wilson",
        n=n,
    )


def mean_confidence_interval(values: list[float], z: float = _Z_95) -> ConfidenceInterval:
    """Normal-approximation CI on a sample mean, for continuous scores (e.g.
    ROUGE-L F1) that aren't a 0/1 proportion. With n < 2 the standard error is
    undefined, so the interval collapses to the point estimate itself -- still
    reported, but callers must treat an n=1 "interval" as no uncertainty estimate
    at all, not as a confident result.
    """
    if not values:
        raise ValueError("values must be non-empty to compute a confidence interval")

    n = len(values)
    mean = statistics.fmean(values)
    if n < 2:
        return ConfidenceInterval(
            point_estimate=mean, lower=mean, upper=mean, method="normal_approx", n=n
        )

    stderr = statistics.stdev(values) / math.sqrt(n)
    half_width = z * stderr
    return ConfidenceInterval(
        point_estimate=mean,
        lower=mean - half_width,
        upper=mean + half_width,
        method="normal_approx",
        n=n,
    )
