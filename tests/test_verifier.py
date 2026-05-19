from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.verifier import (  # noqa: E402
    extract_final_answer,
    normalize_answer,
    numeric_match,
    symbolic_match,
    verify_answer,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<answer>60</answer>", "60"),
        ("Reasoning here. <answer> 40.0 </answer>", "40.0"),
        ("The answer is 42.", "42"),
        ("After solving, therefore 35°.", "35°"),
        ("答案：76°。", "76°"),
        ("故选:B", "B"),
        ("first 10, then 20, final 30", "30"),
        ("No numeric answer here", None),
    ],
)
def test_extract_final_answer(text: str, expected: str | None) -> None:
    assert extract_final_answer(text) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (" 40 ", "40"),
        ("40.0", "40.0"),
        ("40°", "40"),
        ("40^{°}", "40"),
        ("１２", "１２"),
        ("答案：40°。", "答案:40"),
        ("50%", "0.5"),
        (" 1 / 2 ", "1/2"),
        ("\\frac{1}{2}", "\\frac{1}{2}"),
        ("3，000", "3,000"),
    ],
)
def test_normalize_answer(raw: str, expected: str) -> None:
    assert normalize_answer(raw) == expected


@pytest.mark.parametrize(
    ("pred", "gold"),
    [
        ("40", "40.0"),
        ("40.0", "40"),
        ("40°", "40.0"),
        ("40^{°}", "40"),
        ("0.5000", "0.5"),
        ("\\frac{1}{2}", "0.5"),
        ("1/2", "0.5"),
        ("50%", "0.5"),
        ("3,000", "3000"),
        ("1.0004", "1.0"),
    ],
)
def test_numeric_match_positive(pred: str, gold: str) -> None:
    assert numeric_match(pred, gold)


@pytest.mark.parametrize(
    ("pred", "gold"),
    [
        ("41", "40"),
        ("0.6", "0.5"),
        ("A", "40"),
        ("", "0"),
        ("not a number", "1"),
    ],
)
def test_numeric_match_negative(pred: str, gold: str) -> None:
    assert not numeric_match(pred, gold)


@pytest.mark.parametrize(
    ("pred", "gold"),
    [
        ("x + x", "2*x"),
        ("a*b + b*a", "2*a*b"),
        ("\\frac{1}{2}", "0.5"),
        ("sqrt(4)", "2"),
        ("(x+1)^2", "x**2 + 2*x + 1"),
    ],
)
def test_symbolic_match_positive(pred: str, gold: str) -> None:
    assert symbolic_match(pred, gold)


@pytest.mark.parametrize(
    ("pred", "gold"),
    [
        ("x + 1", "x + 2"),
        ("sin(x)", "cos(x)"),
        ("abc", "def"),
    ],
)
def test_symbolic_match_negative(pred: str, gold: str) -> None:
    assert not symbolic_match(pred, gold)


@pytest.mark.parametrize(
    ("pred_text", "gold", "match_type", "pred_answer"),
    [
        ("<answer>60</answer>", "60.0", "numeric", "60"),
        ("The answer is 40°.", "40.0", "numeric", "40"),
        ("答案为76°。", "76.0", "numeric", "76"),
        ("The expression is <answer>\\frac{1}{2}</answer>", "0.5", "numeric", "\\frac{1}{2}"),
        ("x=10, y=20, therefore 30", "30", "numeric", "30"),
        ("Step 1 gives 10. Step 2 gives 20. Final is 40", "40", "numeric", "40"),
        ("∠C=40°.故选:B", "40.0", "numeric", "40"),
        ("故选:B", "B", "symbolic", "B"),
        ("<answer>x+x</answer>", "2*x", "symbolic", "x+x"),
        ("No valid output", "1", "none", None),
    ],
)
def test_verify_answer_cases(
    pred_text: str,
    gold: str,
    match_type: str,
    pred_answer: str | None,
) -> None:
    result = verify_answer(pred_text, gold)
    assert result["match_type"] == match_type
    assert result["pred_answer"] == pred_answer
    assert result["is_correct"] == (match_type != "none")
    assert result["error"] is None


@pytest.mark.parametrize(
    ("pred_text", "gold"),
    [
        ("", "40"),
        ("   ", "40"),
        ("I refuse to answer.", "40"),
        ("<answer></answer>", "40"),
        ("The answer is not available.", "40"),
        ("The answer is 39.", "40"),
    ],
)
def test_verify_answer_invalid_outputs(pred_text: str, gold: str) -> None:
    result = verify_answer(pred_text, gold)
    assert not result["is_correct"]
    assert result["match_type"] == "none"


def test_verify_answer_returns_expected_keys() -> None:
    result = verify_answer("<answer>40</answer>", "40.0")
    assert set(result) == {"is_correct", "pred_answer", "gold_answer", "match_type", "error"}
