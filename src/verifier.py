"""Answer parsing and verification utilities for rule-based RLVR rewards."""

from __future__ import annotations

import math
import re
from typing import Any


ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?\s*%?")
COMMON_PATTERNS = [
    re.compile(r"(?:answer\s+is|final\s+answer\s+is|therefore|thus)\s*[:：]?\s*([^。\n\r,，;；]+)", re.IGNORECASE),
    re.compile(r"(?:答案|答)\s*(?:是|为|:|：)?\s*([^。\n\r,，;；]+)"),
    re.compile(r"故选\s*[:：]?\s*([A-Fa-f])"),
]

CHINESE_PUNCTUATION = str.maketrans(
    {
        "，": ",",
        "。": ".",
        "：": ":",
        "；": ";",
        "（": "(",
        "）": ")",
        "【": "[",
        "】": "]",
        "＋": "+",
        "－": "-",
        "×": "*",
        "÷": "/",
        "＝": "=",
    }
)


def extract_final_answer(text: str) -> str | None:
    """Extract a likely final answer from free-form model output or solution text."""

    if text is None:
        return None

    raw_text = str(text).strip()
    if not raw_text:
        return None

    tag_match = ANSWER_TAG_RE.search(raw_text)
    if tag_match:
        candidate = clean_extracted_candidate(tag_match.group(1))
        return candidate or None

    for pattern in COMMON_PATTERNS:
        matches = list(pattern.finditer(raw_text))
        if matches:
            candidate = clean_extracted_candidate(matches[-1].group(1))
            return candidate or None

    return extract_last_numeric_value(raw_text)


def extract_last_numeric_value(text: str) -> str | None:
    matches = list(NUMBER_RE.finditer(str(text)))
    if not matches:
        return None
    return matches[-1].group(0).strip()


def clean_extracted_candidate(value: str) -> str:
    return str(value).strip().strip("。.,，;；:：")


def normalize_answer(ans: str) -> str:
    """Normalize answer text for matching while preserving simple expressions."""

    if ans is None:
        return ""

    value = str(ans).strip().translate(CHINESE_PUNCTUATION)
    value = value.replace("\\left", "").replace("\\right", "")
    value = re.sub(r"\^\{?\s*°\s*\}?", "", value)
    value = value.replace("°", "")
    value = value.replace("度", "")
    value = re.sub(r"\s+", "", value)
    value = value.strip("。.,，;；:：")

    if value.endswith("%"):
        try:
            return str(float(value[:-1].replace(",", "")) / 100.0)
        except ValueError:
            return value

    return value


def numeric_match(pred: Any, gold: Any, abs_tol: float = 1e-3, rel_tol: float = 1e-3) -> bool:
    pred_value = _to_float(normalize_answer(str(pred)))
    gold_value = _to_float(normalize_answer(str(gold)))
    if pred_value is None or gold_value is None:
        return False
    return math.isclose(pred_value, gold_value, abs_tol=abs_tol, rel_tol=rel_tol)


def symbolic_match(pred: Any, gold: Any) -> bool:
    pred_norm = normalize_answer(str(pred))
    gold_norm = normalize_answer(str(gold))
    if not pred_norm or not gold_norm:
        return False
    if pred_norm == gold_norm:
        return True

    try:
        import sympy as sp
    except Exception:
        return False

    try:
        pred_expr = _parse_symbolic_expr(pred_norm, sp)
        gold_expr = _parse_symbolic_expr(gold_norm, sp)
        return bool(sp.simplify(pred_expr - gold_expr) == 0)
    except Exception:
        return False


def verify_answer(pred_text: str, gold_answer: str) -> dict[str, Any]:
    """Verify a predicted completion against a gold answer."""

    gold_norm = normalize_answer(str(gold_answer))
    try:
        candidates = _candidate_answers(pred_text)
        for candidate in candidates:
            if numeric_match(candidate, gold_norm):
                return {
                    "is_correct": True,
                    "pred_answer": normalize_answer(candidate),
                    "gold_answer": gold_norm,
                    "match_type": "numeric",
                    "error": None,
                }

        for candidate in candidates:
            if symbolic_match(candidate, gold_norm):
                return {
                    "is_correct": True,
                    "pred_answer": normalize_answer(candidate),
                    "gold_answer": gold_norm,
                    "match_type": "symbolic",
                    "error": None,
                }

        return {
            "is_correct": False,
            "pred_answer": normalize_answer(candidates[0]) if candidates else None,
            "gold_answer": gold_norm,
            "match_type": "none",
            "error": None,
        }
    except Exception as exc:
        return {
            "is_correct": False,
            "pred_answer": None,
            "gold_answer": gold_norm,
            "match_type": "none",
            "error": repr(exc),
        }


def _candidate_answers(text: str) -> list[str]:
    candidates = []
    final_answer = extract_final_answer(text)
    if final_answer is not None:
        candidates.append(final_answer)

    last_number = extract_last_numeric_value(text)
    if last_number is not None and last_number not in candidates:
        candidates.append(last_number)

    return candidates


def _to_float(value: str) -> float | None:
    text = normalize_answer(value) if value is not None else ""
    if not text:
        return None

    if text.endswith("%"):
        inner = text[:-1]
        try:
            return float(inner.replace(",", "")) / 100.0
        except ValueError:
            return None

    converted = _latex_to_sympy_text(text)
    try:
        return float(converted.replace(",", ""))
    except ValueError:
        pass

    try:
        import sympy as sp

        expr = sp.sympify(converted)
        if expr.is_number:
            return float(expr.evalf())
    except Exception:
        return None

    return None


def _latex_to_sympy_text(value: str) -> str:
    text = value
    text = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", text)
    text = text.replace("^", "**")
    text = text.replace("\\pi", "pi")
    text = text.replace("\\", "")
    return text


def _parse_symbolic_expr(value: str, sympy_module: Any) -> Any:
    text = _latex_to_sympy_text(value)
    locals_map = {
        "sqrt": sympy_module.sqrt,
        "pi": sympy_module.pi,
    }
    return sympy_module.sympify(text, locals=locals_map)
