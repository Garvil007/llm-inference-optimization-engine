"""Unit tests for LoadTestConfig YAML loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from inference_optimizer.exceptions import ConfigurationError
from inference_optimizer.loadtest.config import load_load_test_config


def _write(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "load_test.yaml"
    path.write_text(content, encoding="utf-8")
    return path


class TestLoadLoadTestConfig:
    def test_loads_valid_config(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            """
            base_url: http://127.0.0.1:9000
            concurrency_levels: [1, 2]
            arrival_rates_per_second: [1.0]
            """,
        )
        config = load_load_test_config(path)
        assert config.base_url == "http://127.0.0.1:9000"
        assert config.concurrency_levels == [1, 2]

    def test_missing_file_raises_configuration_error(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigurationError):
            load_load_test_config(tmp_path / "missing.yaml")

    def test_invalid_field_raises_configuration_error(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "concurrency_levels: not_a_list\n")
        with pytest.raises(ConfigurationError):
            load_load_test_config(path)
