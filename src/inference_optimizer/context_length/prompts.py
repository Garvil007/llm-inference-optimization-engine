"""Builds prompts at an approximate target token length for Day 12's
context-length matrix. Deliberately separate from workload/generator.py's
Day 5 padding algorithm: that function is tightly coupled to the fixed
5-category/3-tier dataset table and only supports 128/512/2048 input tiers,
whereas this day needs arbitrary targets (128/512/1024/2048/4096) and two
extra prompt shapes (identical-repeat, shared-prefix/unique-suffix) that the
Day 5 schema has no room for. The whole-paragraph-then-sentence padding
technique is the same idea, reimplemented small and self-contained here.

All filler text below is original (written for this project), same policy as
workload/generator.py.
"""

from __future__ import annotations

from inference_optimizer.benchmark.token_counter import TokenCounter

_HEADER = (
    "You are given background context below, followed by a question. Read "
    "the context, then answer the question concisely."
)
_FILLER_PARAGRAPH = (
    "Background note (fictional, for length padding only): the archived "
    "engineering log for the Meridian subsystem records that its scheduled "
    "integrity check passed, resource utilization stayed within expected "
    "bounds, and no anomalies were logged during the observation window. "
    "The on-call rotation handled one unrelated paging alert during the "
    "same period, traced to a misconfigured retry policy in a downstream "
    "service rather than the subsystem itself."
)
_FILLER_SENTENCE = "No further anomalies were logged this period."
_FOOTER_TEMPLATE = "Question: What is {question_subject}?\nAnswer:"
_MAX_PARAGRAPH_UNITS = 2000  # guard against a pathological target/filler ratio


def _pad_to_target(
    tokenizer: TokenCounter, header: str, footer: str, target_tokens: int
) -> tuple[str, int]:
    """Pads header+footer with whole _FILLER_PARAGRAPH units (coarse), then
    tops up with repeated _FILLER_SENTENCE (fine), without exceeding
    target_tokens -- same two-pass policy as workload/generator.py's
    _build_padded_prompt, never trims header or footer."""
    header_tokens = tokenizer.count(header) or 0
    footer_tokens = tokenizer.count(footer) or 0
    budget = max(target_tokens - header_tokens - footer_tokens, 0)

    def body_count(parts: list[str]) -> int:
        return tokenizer.count("\n\n".join(parts)) or 0

    body_parts: list[str] = []
    while body_count(body_parts) < budget:
        body_parts.append(_FILLER_PARAGRAPH)
        if len(body_parts) > _MAX_PARAGRAPH_UNITS:
            break
    while len(body_parts) > 1 and body_count(body_parts) > budget:
        body_parts.pop()

    guard = 0
    while body_count(body_parts) < budget and guard < 500:
        candidate = [*body_parts, _FILLER_SENTENCE]
        if body_count(candidate) > budget:
            break
        body_parts = candidate
        guard += 1

    body_text = "\n\n".join(body_parts)
    prompt = f"{header}\n\n{body_text}\n\n{footer}" if body_text else f"{header}\n\n{footer}"
    measured = tokenizer.count(prompt) or 0
    return prompt, measured


def build_length_targeted_prompt(
    tokenizer: TokenCounter, target_tokens: int, question_subject: str = "the capital of France"
) -> tuple[str, int]:
    """One prompt padded to approximately target_tokens, with a unique
    question_subject -- pass a distinct subject per call (e.g. including a
    request index) to get genuinely unique, non-cacheable prompts."""
    footer = _FOOTER_TEMPLATE.format(question_subject=question_subject)
    return _pad_to_target(tokenizer, _HEADER, footer, target_tokens)


def build_shared_prefix_prompts(
    tokenizer: TokenCounter, target_tokens: int, count: int, suffix_tokens: int = 24
) -> tuple[list[str], str, int, int]:
    """Builds `count` prompts that all share one long prefix (padded to
    target_tokens - suffix_tokens) but end in distinct, non-identical
    suffixes -- genuine prefix reuse, never a byte-identical repeat.
    Returns (prompts, shared_prefix_text, shared_prefix_measured_tokens,
    first_prompt_measured_tokens)."""
    prefix_target = max(target_tokens - suffix_tokens, 0)
    prefix_text, prefix_measured = _pad_to_target(tokenizer, _HEADER, "", prefix_target)
    # _pad_to_target with an empty footer leaves a trailing blank section; strip it.
    prefix_text = prefix_text.rstrip("\n")

    subjects = [
        "the capital of France",
        "the boiling point of water in Celsius",
        "the number of continents on Earth",
        "the chemical symbol for gold",
        "the author of Romeo and Juliet",
        "the largest planet in the solar system",
        "the speed of light's approximate value in km/s",
        "the currency used in Japan",
    ]
    prompts: list[str] = []
    for index in range(count):
        subject = subjects[index % len(subjects)]
        footer = _FOOTER_TEMPLATE.format(question_subject=f"{subject} (variant {index})")
        prompts.append(f"{prefix_text}\n\n{footer}")

    first_measured = tokenizer.count(prompts[0]) or 0 if prompts else prefix_measured
    return prompts, prefix_text, prefix_measured, first_measured
