"""Per-task-type scoring functions. Each returns the pieces an ExampleScore
needs (metric_available, score, correct, detail) -- never a fabricated score
when the metric genuinely can't be computed (e.g. rouge-score not installed,
or the model's output isn't parseable at all).
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

_ARTICLES = {"a", "an", "the"}
_NUMBER_RE = re.compile(r"-?\d+\.?\d*")
_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)

_CODING_SANDBOX_TIMEOUT_SECONDS_DEFAULT = 5.0


def normalize_text(text: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace, drop leading articles --
    standard QA-style normalization so trivial formatting differences ("Paris."
    vs "paris") don't register as wrong answers.
    """
    lowered = text.strip().lower()
    stripped_punct = re.sub(r"[^\w\s]", "", lowered)
    collapsed = re.sub(r"\s+", " ", stripped_punct).strip()
    words = [word for word in collapsed.split(" ") if word not in _ARTICLES]
    return " ".join(words)


def exact_match_score(reference: str, prediction: str) -> tuple[bool, str]:
    """Strict whole-string match after normalization, with one relaxation:
    a single-word expected answer (e.g. "Paris") also counts as correct if it
    appears as a standalone word inside a longer model sentence (e.g. "The
    capital of France is Paris.").
    """
    norm_ref = normalize_text(reference)
    norm_pred = normalize_text(prediction)
    correct = norm_ref == norm_pred or (
        len(norm_ref.split()) == 1 and norm_ref in norm_pred.split()
    )
    detail = f"expected={reference!r} normalized={norm_ref!r} vs output normalized={norm_pred!r}"
    return correct, detail


def extract_final_number(text: str) -> float | None:
    matches = _NUMBER_RE.findall(text)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def math_score(reference_answer: str, prediction: str) -> tuple[bool, str]:
    expected = extract_final_number(reference_answer)
    actual = extract_final_number(prediction)
    if expected is None:
        return False, f"reference answer {reference_answer!r} has no parseable number (dataset bug)"
    if actual is None:
        return False, f"no number found in model output: {prediction!r}"
    correct = math.isclose(expected, actual, rel_tol=1e-6, abs_tol=1e-6)
    return correct, f"expected={expected} actual={actual}"


def _extract_json_object(text: str) -> dict[str, object] | None:
    start = text.find("{")
    if start == -1:
        return None
    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _values_match(expected: object, actual: object) -> bool:
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().lower() == actual.strip().lower()
    if isinstance(expected, int | float) and isinstance(actual, int | float):
        return math.isclose(float(expected), float(actual), rel_tol=1e-6, abs_tol=1e-6)
    return expected == actual


def structured_score(reference: dict[str, object], prediction: str) -> tuple[bool, bool, str]:
    """Returns (is_valid_json_object, exact_match_on_expected_keys, detail)."""
    parsed = _extract_json_object(prediction)
    if parsed is None:
        return False, False, f"no valid JSON object found in output: {prediction!r}"

    mismatches = [
        key
        for key, expected_value in reference.items()
        if key not in parsed or not _values_match(expected_value, parsed[key])
    ]
    if mismatches:
        return (
            True,
            False,
            f"valid JSON but mismatched/missing keys {mismatches}: got {parsed!r}, "
            f"expected {reference!r}",
        )
    return True, True, f"valid JSON, exact match on {sorted(reference.keys())}"


def coding_score(
    tests: list[str],
    prediction: str,
    timeout_seconds: float = _CODING_SANDBOX_TIMEOUT_SECONDS_DEFAULT,
) -> tuple[float, bool, str]:
    """Extracts a ```python``` code block (or the whole output if none is
    fenced), then runs each `assert` test independently against it in a
    subprocess (`python -I`: isolated, no site/user-site, no implicit cwd
    import) in its own temp directory, with a hard wall-clock timeout. This
    executes model-generated code -- acceptable only because the model here
    is a small locally-run checkpoint evaluated offline, not untrusted
    third-party input; this is not a safe pattern for a multi-tenant service.

    Returns (pass_fraction, all_passed, detail). A subprocess crash/timeout
    counts every test in that run as failed, never as "unavailable" -- a
    crash on executing the model's own code is itself a real (0%) result.
    """
    match = _CODE_BLOCK_RE.search(prediction)
    code = match.group(1) if match else prediction

    harness_lines = [
        code,
        "import json",
        "_results = []",
        f"_tests = {tests!r}",
        "for _t in _tests:",
        "    try:",
        "        exec(_t, globals())",
        "        _results.append(True)",
        "    except Exception:",
        "        _results.append(False)",
        "print(json.dumps(_results))",
    ]
    harness_source = "\n".join(harness_lines)

    with tempfile.TemporaryDirectory() as tmp_dir:
        harness_path = Path(tmp_dir) / "harness.py"
        harness_path.write_text(harness_source, encoding="utf-8")
        try:
            result = subprocess.run(  # noqa: S603 - fixed interpreter, isolated flags
                [sys.executable, "-I", str(harness_path)],
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return 0.0, False, f"sandbox timed out after {timeout_seconds}s"

        if result.returncode != 0:
            return (
                0.0,
                False,
                f"sandbox exited {result.returncode} before producing results: "
                f"{result.stderr[-500:]}",
            )

        try:
            per_test_results: list[bool] = json.loads(result.stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            return 0.0, False, f"could not parse sandbox output: {result.stdout!r}"

        passed = sum(per_test_results)
        total = len(per_test_results)
        pass_fraction = passed / total if total else 0.0
        return (
            pass_fraction,
            passed == total and total > 0,
            f"{passed}/{total} tests passed",
        )


def summarization_score(reference_summary: str, prediction: str) -> tuple[bool, float | None, str]:
    """Returns (metric_available, rouge_l_f1_or_None, detail). Requires the
    optional `rouge-score` package (see pyproject.toml's `evaluation` extra);
    when it isn't installed this degrades to metric_available=False rather
    than approximating with a cheaper, undocumented substitute.
    """
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return False, None, "rouge-score not installed; pip install '.[evaluation]'"

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = scorer.score(reference_summary, prediction)
    f1 = scores["rougeL"].fmeasure
    return True, f1, f"ROUGE-L F1={f1:.4f}"
