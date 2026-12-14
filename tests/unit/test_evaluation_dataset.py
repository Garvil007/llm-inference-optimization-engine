"""Unit tests for loading/validating the Day 16 versioned evaluation dataset,
against small temp fixtures -- never the real data/eval/eval_v1.jsonl, so
these stay independent of that file's exact contents."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inference_optimizer.evaluation.dataset import load_eval_dataset
from inference_optimizer.exceptions import ConfigurationError

_EXAMPLE = {"id": "qa-001", "task_type": "qa", "prompt": "2+2?", "reference_answer": "4"}
_MANIFEST = {
    "version": "test-v1",
    "created_at": "2026-01-01",
    "example_count": 1,
    "task_type_counts": {"qa": 1},
    "description": "fixture",
}


def _write(tmp_path: Path, example=_EXAMPLE, manifest=_MANIFEST) -> Path:
    dataset_path = tmp_path / "eval_test.jsonl"
    dataset_path.write_text(json.dumps(example) + "\n", encoding="utf-8")
    (tmp_path / "eval_test.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return dataset_path


def test_load_eval_dataset_round_trips_a_valid_fixture(tmp_path: Path):
    examples, manifest = load_eval_dataset(_write(tmp_path))
    assert len(examples) == 1
    assert examples[0].id == "qa-001"
    assert manifest.version == "test-v1"


def test_load_eval_dataset_missing_file_raises(tmp_path: Path):
    with pytest.raises(ConfigurationError):
        load_eval_dataset(tmp_path / "does_not_exist.jsonl")


def test_load_eval_dataset_missing_manifest_raises(tmp_path: Path):
    dataset_path = tmp_path / "eval_test.jsonl"
    dataset_path.write_text(json.dumps(_EXAMPLE) + "\n", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_eval_dataset(dataset_path)


def test_load_eval_dataset_rejects_example_count_mismatch(tmp_path: Path):
    bad_manifest = {**_MANIFEST, "example_count": 2}
    with pytest.raises(ConfigurationError, match="example_count"):
        load_eval_dataset(_write(tmp_path, manifest=bad_manifest))


def test_load_eval_dataset_rejects_task_type_counts_mismatch(tmp_path: Path):
    bad_manifest = {**_MANIFEST, "task_type_counts": {"math_reasoning": 1}}
    with pytest.raises(ConfigurationError, match="task_type_counts"):
        load_eval_dataset(_write(tmp_path, manifest=bad_manifest))


def test_load_eval_dataset_rejects_qa_example_missing_reference_answer(tmp_path: Path):
    bad_example = {"id": "qa-001", "task_type": "qa", "prompt": "2+2?"}
    with pytest.raises(ConfigurationError, match="reference_answer"):
        load_eval_dataset(_write(tmp_path, example=bad_example))


def test_load_eval_dataset_rejects_duplicate_ids(tmp_path: Path):
    dataset_path = tmp_path / "eval_test.jsonl"
    dataset_path.write_text(
        json.dumps(_EXAMPLE) + "\n" + json.dumps(_EXAMPLE) + "\n", encoding="utf-8"
    )
    manifest = {**_MANIFEST, "example_count": 2, "task_type_counts": {"qa": 2}}
    (tmp_path / "eval_test.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="duplicate"):
        load_eval_dataset(dataset_path)


def test_load_eval_dataset_rejects_invalid_json_line(tmp_path: Path):
    dataset_path = tmp_path / "eval_test.jsonl"
    dataset_path.write_text("not json\n", encoding="utf-8")
    (tmp_path / "eval_test.manifest.json").write_text(json.dumps(_MANIFEST), encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_eval_dataset(dataset_path)
