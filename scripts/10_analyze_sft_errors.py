#!/usr/bin/env python
"""Analyze SFT full GeoQA dev errors and compare them with zero-shot dev."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.error_analysis import analyze_prediction_errors, categorize_error, read_predictions


DEFAULT_SFT_PATH = ROOT_DIR / "outputs" / "zero_shot_geoqa_dev_predictions_v1_sft_full_merged.jsonl"
ZERO_SHOT_CANDIDATES = [
    ROOT_DIR / "outputs" / "zero_shot_geoqa_dev_predictions_v1_merged.jsonl",
    ROOT_DIR / "outputs" / "zero_shot_geoqa_dev_predictions_v1.jsonl",
    ROOT_DIR / "outputs" / "zero_shot_geoqa_dev_predictions.jsonl",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft_predictions", type=Path, default=DEFAULT_SFT_PATH)
    parser.add_argument("--zero_shot_predictions", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=ROOT_DIR / "outputs")
    parser.add_argument("--max_examples_per_category", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sft_path = resolve_path(args.sft_predictions)
    sft_records = read_predictions(sft_path)
    zero_shot_path = resolve_zero_shot_path(args.zero_shot_predictions)
    zero_shot_records = read_predictions(zero_shot_path) if zero_shot_path else None

    summary = analyze_prediction_errors(
        sft_records,
        max_examples_per_category=args.max_examples_per_category,
    )
    summary.update(
        {
            "prediction_file": display_path(sft_path),
            "zero_shot_prediction_file": display_path(zero_shot_path) if zero_shot_path else None,
            "comparison": compare_with_zero_shot(zero_shot_records, sft_records)
            if zero_shot_records
            else None,
        }
    )

    examples = build_sft_error_examples(
        sft_records=sft_records,
        zero_shot_records=zero_shot_records,
    )

    summary_path = output_dir / "sft_error_summary.json"
    markdown_path = output_dir / "sft_error_examples.md"
    jsonl_path = output_dir / "sft_error_examples.jsonl"

    write_summary(summary_path, summary)
    write_examples_jsonl(jsonl_path, examples)
    write_examples_markdown(
        markdown_path,
        summary=summary,
        examples=examples,
        max_examples_per_category=args.max_examples_per_category,
    )

    print(json.dumps(summary_without_examples(summary), indent=2, ensure_ascii=False))
    print(f"Wrote summary to {display_path(summary_path)}")
    print(f"Wrote markdown examples to {display_path(markdown_path)}")
    print(f"Wrote JSONL examples to {display_path(jsonl_path)}")
    return 0


def resolve_zero_shot_path(path: Path | None) -> Path | None:
    if path is not None:
        resolved = resolve_path(path)
        return resolved if resolved.exists() else None
    for candidate in ZERO_SHOT_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def compare_with_zero_shot(
    zero_shot_records: list[dict[str, Any]] | None,
    sft_records: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if zero_shot_records is None:
        return None

    zero_by_id = {record.get("id"): record for record in zero_shot_records}
    counts = Counter()
    missing_zero_shot_ids = []

    for sft_record in sft_records:
        record_id = sft_record.get("id")
        zero_record = zero_by_id.get(record_id)
        if zero_record is None:
            missing_zero_shot_ids.append(record_id)
            continue

        zero_correct = bool(zero_record.get("is_correct"))
        sft_correct = bool(sft_record.get("is_correct"))
        if not zero_correct and sft_correct:
            counts["zero_shot_wrong_sft_correct"] += 1
        elif zero_correct and not sft_correct:
            counts["zero_shot_correct_sft_wrong"] += 1
        elif not zero_correct and not sft_correct:
            counts["both_wrong"] += 1
        else:
            counts["both_correct"] += 1

    compared_total = sum(counts.values())
    return {
        "compared_total": compared_total,
        "zero_shot_wrong_sft_correct": counts["zero_shot_wrong_sft_correct"],
        "zero_shot_correct_sft_wrong": counts["zero_shot_correct_sft_wrong"],
        "both_wrong": counts["both_wrong"],
        "both_correct": counts["both_correct"],
        "missing_zero_shot_count": len(missing_zero_shot_ids),
        "missing_zero_shot_ids_preview": missing_zero_shot_ids[:20],
    }


def build_sft_error_examples(
    sft_records: list[dict[str, Any]],
    zero_shot_records: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    zero_by_id = {record.get("id"): record for record in zero_shot_records or []}
    examples = []
    for sft_record in sft_records:
        if sft_record.get("is_correct"):
            continue
        zero_record = zero_by_id.get(sft_record.get("id"))
        category = categorize_error(sft_record)
        examples.append(
            {
                "id": sft_record.get("id"),
                "question": sft_record.get("question"),
                "choices": sft_record.get("choices"),
                "gold_answer": sft_record.get("gold_answer"),
                "zero_shot_pred_answer": zero_record.get("pred_answer") if zero_record else None,
                "zero_shot_prediction": zero_record.get("prediction") if zero_record else None,
                "sft_pred_answer": sft_record.get("pred_answer"),
                "sft_prediction": sft_record.get("prediction"),
                "category": category,
            }
        )
    return examples


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def write_examples_jsonl(path: Path, examples: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")


def write_examples_markdown(
    path: Path,
    summary: dict[str, Any],
    examples: list[dict[str, Any]],
    max_examples_per_category: int,
) -> None:
    lines = [
        "# SFT GeoQA Dev Error Examples",
        "",
        f"- total: {summary['total']}",
        f"- correct: {summary['correct']}",
        f"- incorrect: {summary['incorrect']}",
        f"- accuracy: {summary['accuracy']:.4f}",
        f"- format_rate: {summary['format_rate']:.4f}",
        f"- parse_rate: {summary['parse_rate']:.4f}",
        f"- avg_output_chars: {summary['avg_output_chars']:.2f}",
        "",
        "## Error Category Counts",
        "",
    ]
    for category, count in summary["error_category_distribution"].items():
        lines.append(f"- {category}: {count}")

    if summary.get("comparison"):
        lines.extend(["", "## Zero-Shot Comparison", ""])
        for key, value in summary["comparison"].items():
            if key != "missing_zero_shot_ids_preview":
                lines.append(f"- {key}: {value}")

    examples_by_category: dict[str, list[dict[str, Any]]] = {}
    for example in examples:
        examples_by_category.setdefault(example["category"], [])
        if len(examples_by_category[example["category"]]) < max_examples_per_category:
            examples_by_category[example["category"]].append(example)

    for category, category_examples in examples_by_category.items():
        lines.extend(["", f"## {category}", ""])
        for example in category_examples:
            lines.extend(
                [
                    f"### {example['id']}",
                    "",
                    f"- category: `{example['category']}`",
                    f"- gold_answer: `{example['gold_answer']}`",
                    f"- zero_shot_pred_answer: `{example['zero_shot_pred_answer']}`",
                    f"- sft_pred_answer: `{example['sft_pred_answer']}`",
                    f"- choices: {example['choices']}",
                    "",
                    "**Question**",
                    "",
                    str(example["question"]),
                    "",
                    "**Zero-Shot Prediction**",
                    "",
                    "```text",
                    str(example["zero_shot_prediction"]),
                    "```",
                    "",
                    "**SFT Prediction**",
                    "",
                    "```text",
                    str(example["sft_prediction"]),
                    "```",
                    "",
                ]
            )

    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def summary_without_examples(summary: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in summary.items() if key != "examples_per_category"}


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
