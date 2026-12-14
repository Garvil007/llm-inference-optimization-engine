"""Unit tests for every Day 16 scoring function. All run on plain strings/
dicts (coding runs a real local subprocess sandbox; summarization is skipped
if the optional rouge-score dependency isn't installed, never faked)."""

from __future__ import annotations

import pytest

from inference_optimizer.evaluation.metrics import (
    coding_score,
    exact_match_score,
    extract_final_number,
    math_score,
    normalize_text,
    structured_score,
    summarization_score,
)


def test_normalize_text_drops_punctuation_case_and_articles():
    assert normalize_text("The Capital is, Paris!") == "capital is paris"


def test_exact_match_score_true_on_whitespace_and_case_difference():
    correct, _ = exact_match_score("Paris", "  paris  ")
    assert correct is True


def test_exact_match_score_true_when_single_word_answer_embedded_in_sentence():
    correct, _ = exact_match_score("Paris", "The capital of France is Paris.")
    assert correct is True


def test_exact_match_score_false_on_wrong_answer():
    correct, _ = exact_match_score("Paris", "London")
    assert correct is False


def test_extract_final_number_takes_last_number_in_text():
    assert extract_final_number("First 2, then 3, answer: 30") == 30.0


def test_extract_final_number_returns_none_with_no_digits():
    assert extract_final_number("no numbers here") is None


def test_math_score_correct_within_tolerance():
    correct, _ = math_score("30", "The answer is 30.0")
    assert correct is True


def test_math_score_incorrect():
    correct, _ = math_score("30", "The answer is 31")
    assert correct is False


def test_math_score_false_when_output_has_no_number():
    correct, detail = math_score("30", "I don't know")
    assert correct is False
    assert "no number found" in detail


def test_structured_score_exact_match():
    is_valid, is_exact, _ = structured_score(
        {"name": "Maria", "age": 29}, '{"name": "Maria", "age": 29}'
    )
    assert is_valid is True
    assert is_exact is True


def test_structured_score_valid_json_but_wrong_value():
    is_valid, is_exact, detail = structured_score(
        {"name": "Maria", "age": 29}, '{"name": "Maria", "age": 30}'
    )
    assert is_valid is True
    assert is_exact is False
    assert "age" in detail


def test_structured_score_invalid_json():
    is_valid, is_exact, _ = structured_score({"name": "Maria"}, "not json at all")
    assert is_valid is False
    assert is_exact is False


def test_structured_score_string_values_compare_case_insensitively():
    is_valid, is_exact, _ = structured_score({"city": "Paris"}, '{"city": "PARIS"}')
    assert is_valid is True
    assert is_exact is True


def test_coding_score_all_tests_pass():
    prediction = "```python\ndef solution(a, b):\n    return a + b\n```"
    tests = ["assert solution(2, 3) == 5", "assert solution(-1, 1) == 0"]
    pass_fraction, all_passed, detail = coding_score(tests, prediction)
    assert pass_fraction == 1.0
    assert all_passed is True
    assert "2/2" in detail


def test_coding_score_wrong_function_fails_all_tests():
    prediction = "```python\ndef solution(a, b):\n    return a * b\n```"
    tests = ["assert solution(2, 3) == 5", "assert solution(0, 0) == 0"]
    pass_fraction, all_passed, _ = coding_score(tests, prediction)
    assert pass_fraction == 0.5
    assert all_passed is False


def test_coding_score_syntax_error_scores_zero_not_unavailable():
    prediction = "```python\ndef solution(a, b)\n    return a + b\n```"
    tests = ["assert solution(2, 3) == 5"]
    pass_fraction, all_passed, detail = coding_score(tests, prediction)
    assert pass_fraction == 0.0
    assert all_passed is False
    assert detail


def test_coding_score_works_without_fenced_code_block():
    prediction = "def solution(a, b):\n    return a + b"
    tests = ["assert solution(2, 3) == 5"]
    pass_fraction, all_passed, _ = coding_score(tests, prediction)
    assert pass_fraction == 1.0
    assert all_passed is True


def test_coding_score_timeout_scores_zero():
    prediction = "```python\ndef solution():\n    while True:\n        pass\n```"
    tests = ["assert solution() == None"]
    pass_fraction, all_passed, detail = coding_score(tests, prediction, timeout_seconds=0.5)
    assert pass_fraction == 0.0
    assert all_passed is False
    assert "timed out" in detail


def test_summarization_score_available_and_high_for_near_identical_text():
    pytest.importorskip("rouge_score")
    available, score, _ = summarization_score(
        "The cat sat on the mat.", "The cat sat on the mat."
    )
    assert available is True
    assert score == pytest.approx(1.0)


def test_summarization_score_unavailable_without_dependency(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "rouge_score":
            raise ImportError("simulated: rouge-score not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    available, score, detail = summarization_score("reference", "prediction")
    assert available is False
    assert score is None
    assert "rouge-score" in detail
