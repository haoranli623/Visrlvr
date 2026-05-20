"""Offline error analysis helpers for zero-shot evaluation outputs."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.verifier import numeric_match


ANSWER_LETTER_RE = re.compile(r"^[A-Da-d]$")


def read_predictions(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")

    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    return records


def analyze_zero_shot_errors(records: list[dict[str, Any]], max_examples_per_category: int = 8) -> dict[str, Any]:
    correct_records = [record for record in records if record.get("is_correct")]
    incorrect_records = [record for record in records if not record.get("is_correct")]

    category_counts = Counter(categorize_error(record) for record in incorrect_records)
    match_type_counts = Counter(record.get("match_type", "unknown") for record in records)

    summary = {
        "total": len(records),
        "correct": len(correct_records),
        "incorrect": len(incorrect_records),
        "accuracy": safe_divide(len(correct_records), len(records)),
        "format_rate": {
            "correct": rate_with_answer_tag(correct_records),
            "incorrect": rate_with_answer_tag(incorrect_records),
        },
        "avg_output_chars": {
            "correct": average_output_chars(correct_records),
            "incorrect": average_output_chars(incorrect_records),
        },
        "answer_tag_missing_rate_among_incorrect": safe_divide(
            sum(not record.get("has_answer_tag", False) for record in incorrect_records),
            len(incorrect_records),
        ),
        "match_type_distribution": dict(sorted(match_type_counts.items())),
        "error_category_distribution": dict(sorted(category_counts.items())),
        "examples_per_category": collect_examples_by_category(
            incorrect_records,
            max_examples_per_category=max_examples_per_category,
        ),
    }
    return summary


def analyze_prediction_errors(
    records: list[dict[str, Any]],
    max_examples_per_category: int = 8,
) -> dict[str, Any]:
    correct_records = [record for record in records if record.get("is_correct")]
    incorrect_records = [record for record in records if not record.get("is_correct")]
    category_counts = Counter(categorize_error(record) for record in incorrect_records)

    return {
        "total": len(records),
        "correct": len(correct_records),
        "incorrect": len(incorrect_records),
        "accuracy": safe_divide(len(correct_records), len(records)),
        "format_rate": rate_with_answer_tag(records),
        "parse_rate": safe_divide(
            sum(record.get("pred_answer") is not None for record in records),
            len(records),
        ),
        "avg_output_chars": average_output_chars(records),
        "error_category_distribution": dict(sorted(category_counts.items())),
        "examples_per_category": collect_examples_by_category(
            incorrect_records,
            max_examples_per_category=max_examples_per_category,
        ),
    }


def categorize_error(record: dict[str, Any]) -> str:
    if record.get("inference_error") is not None:
        return "inference_error"
    if record.get("pred_answer") is None:
        return "parse_failed"
    if is_choice_letter(record.get("pred_answer")):
        return "choice_letter_output"
    if not record.get("has_answer_tag", False):
        return "missing_answer_tag"
    if numeric_match(record.get("pred_answer"), record.get("gold_answer")) is False:
        return "numeric_wrong"
    return "numeric_wrong"


def is_choice_letter(value: Any) -> bool:
    return bool(ANSWER_LETTER_RE.fullmatch(str(value).strip())) if value is not None else False


def rate_with_answer_tag(records: list[dict[str, Any]]) -> float:
    return safe_divide(sum(record.get("has_answer_tag", False) for record in records), len(records))


def average_output_chars(records: list[dict[str, Any]]) -> float:
    return safe_divide(sum(int(record.get("output_chars", 0) or 0) for record in records), len(records))


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def collect_examples_by_category(
    incorrect_records: list[dict[str, Any]],
    max_examples_per_category: int,
) -> dict[str, list[dict[str, Any]]]:
    examples: dict[str, list[dict[str, Any]]] = {}
    for record in incorrect_records:
        category = categorize_error(record)
        examples.setdefault(category, [])
        if len(examples[category]) < max_examples_per_category:
            examples[category].append(format_example(record, category))
    return examples


def format_example(record: dict[str, Any], category: str) -> dict[str, Any]:
    return {
        "id": record.get("id"),
        "question": record.get("question"),
        "choices": record.get("choices"),
        "gold_answer": record.get("gold_answer"),
        "pred_answer": record.get("pred_answer"),
        "prediction": record.get("prediction"),
        "category": category,
    }


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def write_examples_jsonl(path: Path, incorrect_records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in incorrect_records:
            category = categorize_error(record)
            handle.write(json.dumps(format_example(record, category), ensure_ascii=False) + "\n")


def write_examples_markdown(
    path: Path,
    summary: dict[str, Any],
    max_examples_per_category: int = 8,
) -> None:
    lines = [
        "# Zero-Shot GeoQA Error Examples",
        "",
        f"- total: {summary['total']}",
        f"- correct: {summary['correct']}",
        f"- incorrect: {summary['incorrect']}",
        f"- accuracy: {summary['accuracy']:.4f}",
        "",
        "## Error Category Counts",
        "",
    ]
    for category, count in summary["error_category_distribution"].items():
        lines.append(f"- {category}: {count}")

    for category, examples in summary["examples_per_category"].items():
        lines.extend(["", f"## {category}", ""])
        for example in examples[:max_examples_per_category]:
            lines.extend(
                [
                    f"### {example['id']}",
                    "",
                    f"- category: `{example['category']}`",
                    f"- gold_answer: `{example['gold_answer']}`",
                    f"- pred_answer: `{example['pred_answer']}`",
                    f"- choices: {example['choices']}",
                    "",
                    "**Question**",
                    "",
                    str(example["question"]),
                    "",
                    "**Prediction**",
                    "",
                    "```text",
                    str(example["prediction"]),
                    "```",
                    "",
                ]
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
