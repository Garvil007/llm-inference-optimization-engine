"""build_length_targeted_prompt/build_shared_prefix_prompts tests against the
offline WhitespaceApproxCounter -- no network/tokenizer download, same
convention as other fast unit tests in this suite.
"""

from __future__ import annotations

from inference_optimizer.benchmark.token_counter import WhitespaceApproxCounter
from inference_optimizer.context_length.prompts import (
    build_length_targeted_prompt,
    build_shared_prefix_prompts,
)

_COUNTER = WhitespaceApproxCounter()


class TestBuildLengthTargetedPrompt:
    def test_measured_length_is_close_to_target(self) -> None:
        for target in (100, 300, 1000):
            _text, measured = build_length_targeted_prompt(_COUNTER, target)
            assert abs(measured - target) <= 5

    def test_different_subjects_produce_different_prompts(self) -> None:
        text_a, _ = build_length_targeted_prompt(_COUNTER, 50, question_subject="fact A")
        text_b, _ = build_length_targeted_prompt(_COUNTER, 50, question_subject="fact B")
        assert text_a != text_b


class TestBuildSharedPrefixPrompts:
    def test_all_prompts_share_the_same_prefix(self) -> None:
        prompts, prefix_text, _prefix_measured, _first_measured = build_shared_prefix_prompts(
            _COUNTER, target_tokens=100, count=4
        )
        assert len(prompts) == 4
        for prompt in prompts:
            assert prompt.startswith(prefix_text)

    def test_suffixes_are_never_byte_identical(self) -> None:
        prompts, prefix_text, _prefix_measured, _first_measured = build_shared_prefix_prompts(
            _COUNTER, target_tokens=100, count=4
        )
        suffixes = [prompt[len(prefix_text) :] for prompt in prompts]
        assert len(set(suffixes)) == len(suffixes)

    def test_prompts_are_not_fully_identical(self) -> None:
        prompts, _prefix_text, _prefix_measured, _first_measured = build_shared_prefix_prompts(
            _COUNTER, target_tokens=100, count=4
        )
        assert len(set(prompts)) == len(prompts)
