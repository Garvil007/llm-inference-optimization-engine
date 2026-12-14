"""Loads a versioned evaluation dataset: one EvalExample per line in a JSONL
file, plus a sibling `<stem>.manifest.json` carrying the dataset version and
declared per-task-type counts. Mirrors workload/validator.py's pattern of
cross-checking the manifest against the file's actual contents rather than
trusting either source alone.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from inference_optimizer.evaluation.models import EvalDatasetManifest, EvalExample
from inference_optimizer.exceptions import ConfigurationError


def _manifest_path(dataset_path: Path) -> Path:
    return dataset_path.with_suffix("").with_suffix(".manifest.json")


def load_eval_dataset(dataset_path: Path) -> tuple[list[EvalExample], EvalDatasetManifest]:
    if not dataset_path.exists():
        raise ConfigurationError(f"Evaluation dataset not found: {dataset_path}")

    examples: list[EvalExample] = []
    for line_number, line in enumerate(
        dataset_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            examples.append(EvalExample.model_validate(json.loads(line)))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ConfigurationError(
                f"Invalid example at {dataset_path}:{line_number}: {exc}"
            ) from exc

    manifest_path = _manifest_path(dataset_path)
    if not manifest_path.exists():
        raise ConfigurationError(f"Dataset manifest not found: {manifest_path}")
    try:
        manifest = EvalDatasetManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid manifest at {manifest_path}: {exc}") from exc

    validate_eval_dataset(examples, manifest, dataset_path)
    return examples, manifest


def validate_eval_dataset(
    examples: list[EvalExample], manifest: EvalDatasetManifest, dataset_path: Path
) -> None:
    if len(examples) != manifest.example_count:
        raise ConfigurationError(
            f"{dataset_path}: manifest declares example_count="
            f"{manifest.example_count} but file has {len(examples)} examples"
        )

    actual_counts: dict[str, int] = {}
    for example in examples:
        actual_counts[example.task_type] = actual_counts.get(example.task_type, 0) + 1
    if actual_counts != manifest.task_type_counts:
        raise ConfigurationError(
            f"{dataset_path}: manifest task_type_counts={manifest.task_type_counts} "
            f"does not match actual counts={actual_counts}"
        )

    seen_ids: set[str] = set()
    for example in examples:
        if example.id in seen_ids:
            raise ConfigurationError(f"{dataset_path}: duplicate example id {example.id!r}")
        seen_ids.add(example.id)

        if example.task_type in ("qa", "math_reasoning") and not example.reference_answer:
            raise ConfigurationError(f"{example.id}: {example.task_type} needs reference_answer")
        if example.task_type == "structured_extraction" and not example.reference_structured:
            raise ConfigurationError(
                f"{example.id}: structured_extraction needs reference_structured"
            )
        if example.task_type == "coding" and not example.tests:
            raise ConfigurationError(f"{example.id}: coding needs tests")
        if example.task_type == "summarization" and not example.reference_summary:
            raise ConfigurationError(f"{example.id}: summarization needs reference_summary")
