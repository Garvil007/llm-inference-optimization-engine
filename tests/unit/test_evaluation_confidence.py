"""Unit tests for Day 16's confidence-interval helpers."""

from __future__ import annotations

import pytest

from inference_optimizer.evaluation.confidence import mean_confidence_interval, wilson_interval


def test_wilson_interval_point_estimate_matches_proportion():
    ci = wilson_interval(successes=3, n=4)
    assert ci.point_estimate == pytest.approx(0.75)
    assert ci.method == "wilson"
    assert ci.n == 4


def test_wilson_interval_bounds_contain_point_estimate_and_stay_in_unit_range():
    ci = wilson_interval(successes=3, n=4)
    assert 0.0 <= ci.lower <= ci.point_estimate <= ci.upper <= 1.0


def test_wilson_interval_all_correct_is_wide_not_a_point_mass():
    ci = wilson_interval(successes=4, n=4)
    assert ci.point_estimate == 1.0
    assert ci.lower < 1.0  # small-n all-correct is not proof of 100% true accuracy


def test_wilson_interval_rejects_non_positive_n():
    with pytest.raises(ValueError):
        wilson_interval(successes=0, n=0)


def test_mean_confidence_interval_point_estimate_is_mean():
    ci = mean_confidence_interval([0.8, 0.9, 1.0, 0.7])
    assert ci.point_estimate == pytest.approx(0.85)
    assert ci.method == "normal_approx"
    assert ci.n == 4


def test_mean_confidence_interval_single_value_has_zero_width():
    ci = mean_confidence_interval([0.5])
    assert ci.lower == ci.upper == ci.point_estimate == 0.5


def test_mean_confidence_interval_rejects_empty_list():
    with pytest.raises(ValueError):
        mean_confidence_interval([])
