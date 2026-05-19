from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.rewards import (  # noqa: E402
    correctness_reward,
    format_reward,
    length_penalty,
    total_reward,
)


@pytest.mark.parametrize(
    ("completion", "gold", "expected"),
    [
        ("<answer>40</answer>", "40.0", 1.0),
        ("The answer is 40°.", "40", 1.0),
        ("Reasoning 10 then 20 then 30", "30.0", 1.0),
        ("故选:B", "B", 1.0),
        ("<answer>\\frac{1}{2}</answer>", "0.5", 1.0),
        ("<answer>41</answer>", "40", 0.0),
        ("", "40", 0.0),
        ("invalid", "40", 0.0),
    ],
)
def test_correctness_reward(completion: str, gold: str, expected: float) -> None:
    assert correctness_reward([completion], [gold]) == [expected]


def test_correctness_reward_batch() -> None:
    completions = ["<answer>1</answer>", "<answer>2</answer>", "<answer>bad</answer>"]
    gold_answers = ["1.0", "3.0", "4.0"]
    assert correctness_reward(completions, gold_answers) == [1.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        ("<answer>40</answer>", 0.2),
        ("Reasoning <answer> 0.5 </answer>", 0.2),
        ("<ANSWER>yes</ANSWER>", 0.2),
        ("answer 40", 0.0),
        ("<answer></answer>", 0.0),
        ("", 0.0),
    ],
)
def test_format_reward(completion: str, expected: float) -> None:
    assert format_reward([completion]) == [expected]


@pytest.mark.parametrize(
    ("completion", "max_chars", "expected"),
    [
        ("short answer", 1200, 0.0),
        ("", 1200, -0.2),
        ("   ", 1200, -0.2),
        ("x" * 20, 10, -0.2),
        ("x" * 10000, 100, -0.5),
    ],
)
def test_length_penalty(completion: str, max_chars: int, expected: float) -> None:
    assert length_penalty([completion], max_chars=max_chars) == [expected]


@pytest.mark.parametrize(
    ("completion", "gold", "expected"),
    [
        ("<answer>40</answer>", "40.0", 1.2),
        ("answer is 40", "40", 1.0),
        ("<answer>41</answer>", "40", 0.2),
        ("", "40", -0.2),
        ("x" * 1300, "1", -0.10833333333333334),
    ],
)
def test_total_reward(completion: str, gold: str, expected: float) -> None:
    assert total_reward([completion], [gold]) == pytest.approx([expected])


def test_total_reward_batch() -> None:
    completions = ["<answer>1</answer>", "<answer>2</answer>", ""]
    gold_answers = ["1", "3", "4"]
    assert total_reward(completions, gold_answers) == pytest.approx([1.2, 0.2, -0.2])


def test_reward_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        correctness_reward(["one"], ["1", "2"])
    with pytest.raises(ValueError):
        total_reward(["one"], ["1", "2"])
