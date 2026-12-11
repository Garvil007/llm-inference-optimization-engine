"""Day 14 requirements 1 and 4: build the grid-search candidate list from an
OptimizerSearchConfig's four choice dimensions crossed with concurrency
levels, applying compatibility rejection (requirement 5) before counting
against max_combinations (the "small configurable number of combinations"
cap) -- raised as ConfigurationError rather than silently truncated, so a
search space that is too large is always visible to the person who sized it.
"""

from __future__ import annotations

from itertools import product

from inference_optimizer.exceptions import ConfigurationError
from inference_optimizer.optimizer.compatibility import check_compatibility
from inference_optimizer.optimizer.config import OptimizerSearchConfig
from inference_optimizer.optimizer.models import CandidateRejection, OptimizerCandidateSpec


def build_candidates(
    config: OptimizerSearchConfig,
) -> tuple[list[OptimizerCandidateSpec], list[CandidateRejection]]:
    candidates: list[OptimizerCandidateSpec] = []
    rejections: list[CandidateRejection] = []

    for quantization, batching, cache, context, concurrency in product(
        config.quantization_choices,
        config.batching_choices,
        config.cache_choices,
        config.context_choices,
        config.concurrency_levels,
    ):
        candidate_id = (
            f"{quantization.id}__{batching.id}__{cache.id}__{context.id}__c{concurrency}"
        )

        if concurrency < 1:
            rejections.append(
                CandidateRejection(
                    candidate_id=candidate_id,
                    reason=f"concurrency must be >= 1, got {concurrency}",
                )
            )
            continue

        incompatible_reason = check_compatibility(quantization, batching, cache)
        if incompatible_reason is not None:
            rejections.append(
                CandidateRejection(candidate_id=candidate_id, reason=incompatible_reason)
            )
            continue

        candidates.append(
            OptimizerCandidateSpec(
                id=candidate_id,
                quantization=quantization,
                batching=batching,
                cache=cache,
                context=context,
                concurrency=concurrency,
            )
        )

    if len(candidates) > config.max_combinations:
        raise ConfigurationError(
            f"Optimizer search space has {len(candidates)} compatible candidates, "
            f"which exceeds max_combinations={config.max_combinations}. Narrow the "
            "search space (fewer choices per dimension or a smaller concurrency_levels "
            "list) or raise max_combinations explicitly if a larger grid search sweep "
            "is really intended."
        )

    return candidates, rejections
