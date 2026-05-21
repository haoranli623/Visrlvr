"""Rule-based reward functions for RLVR/GRPO experiments."""

from __future__ import annotations

import re
from typing import Any

from src.verifier import extract_final_answer, verify_answer
from src.verifier import _to_float as verifier_to_float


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


def numeric_closeness_reward(pred_answer: Any, gold_answer: Any) -> float:
    """Give a small partial reward for incorrect numeric near-misses."""

    if pred_answer is None or gold_answer is None:
        return 0.0
    if verify_answer(str(pred_answer), str(gold_answer))["is_correct"]:
        return 0.0

    pred_value = verifier_to_float(str(pred_answer))
    gold_value = verifier_to_float(str(gold_answer))
    if pred_value is None or gold_value is None:
        return 0.0

    abs_error = abs(pred_value - gold_value)
    scale = max(abs(gold_value), 1.0)
    rel_error = abs_error / scale
    normalized_error = min(abs_error / 10.0, rel_error)
    score = 0.2 * max(0.0, 1.0 - normalized_error / 0.25)
    return min(0.2, max(0.0, score))


def total_reward_v2(completion: str, gold_answer: str) -> dict[str, Any]:
    """Return structured v2 reward fields for offline RLVR reward analysis."""

    verifier_result = verify_answer(completion, gold_answer)
    pred_answer = verifier_result["pred_answer"]
    if pred_answer is None:
        pred_answer = extract_final_answer(str(completion))

    correctness = 1.0 if verifier_result["is_correct"] else 0.0
    formatting = format_reward([completion])[0]
    closeness = 0.0
    if not verifier_result["is_correct"]:
        closeness = numeric_closeness_reward(pred_answer, gold_answer)
    length = length_penalty([completion])[0]
    total = correctness + formatting + closeness + length
    return {
        "reward": total,
        "correctness_reward": correctness,
        "format_reward": formatting,
        "numeric_closeness_reward": closeness,
        "length_penalty": length,
        "pred_answer": pred_answer,
        "is_correct": verifier_result["is_correct"],
        "match_type": verifier_result["match_type"],
        "verifier_error": verifier_result["error"],
    }


def _validate_parallel_inputs(completions: list[str], gold_answers: list[str]) -> None:
    if len(completions) != len(gold_answers):
        raise ValueError("completions and gold_answers must have the same length")
