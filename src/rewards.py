"""Rule-based reward functions for RLVR/GRPO experiments."""

from __future__ import annotations

import re

from src.verifier import verify_answer


ANSWER_TAG_RE = re.compile(r"<answer>\s*.+?\s*</answer>", re.IGNORECASE | re.DOTALL)


def correctness_reward(completions: list[str], gold_answers: list[str]) -> list[float]:
    """Return +1.0 when the verifier marks an answer correct, else 0.0."""

    _validate_parallel_inputs(completions, gold_answers)
    rewards = []
    for completion, gold_answer in zip(completions, gold_answers, strict=True):
        result = verify_answer(completion, gold_answer)
        rewards.append(1.0 if result["is_correct"] else 0.0)
    return rewards


def format_reward(completions: list[str]) -> list[float]:
    """Reward completions that include an explicit answer tag."""

    return [0.2 if ANSWER_TAG_RE.search(str(completion)) else 0.0 for completion in completions]


def length_penalty(completions: list[str], max_chars: int = 1200) -> list[float]:
    """Apply a small negative penalty to empty or excessively long completions."""

    penalties = []
    for completion in completions:
        text = "" if completion is None else str(completion)
        if not text.strip():
            penalties.append(-0.2)
        elif len(text) > max_chars:
            overflow = len(text) - max_chars
            penalties.append(max(-0.5, -0.1 - overflow / max(max_chars, 1) * 0.1))
        else:
            penalties.append(0.0)
    return penalties


def total_reward(completions: list[str], gold_answers: list[str]) -> list[float]:
    """Combine correctness, format, and length rewards."""

    _validate_parallel_inputs(completions, gold_answers)
    correctness = correctness_reward(completions, gold_answers)
    formatting = format_reward(completions)
    length = length_penalty(completions)
    return [
        correctness_score + format_score + length_score
        for correctness_score, format_score, length_score in zip(
            correctness, formatting, length, strict=True
        )
    ]


def _validate_parallel_inputs(completions: list[str], gold_answers: list[str]) -> None:
    if len(completions) != len(gold_answers):
        raise ValueError("completions and gold_answers must have the same length")
