#!/usr/bin/env python
"""Analyze zero-shot GeoQA dev prediction errors."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.error_analysis import (
    analyze_zero_shot_errors,
    read_predictions,
    write_examples_jsonl,
    write_examples_markdown,
    write_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=ROOT_DIR / "outputs" / "zero_shot_geoqa_dev_predictions.jsonl",
    )
    parser.add_argument("--output_dir", type=Path, default=ROOT_DIR / "outputs")
    parser.add_argument("--max_examples_per_category", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    predictions_path = resolve_path(args.predictions)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = read_predictions(predictions_path)
    correct_records = [record for record in records if record.get("is_correct")]
    incorrect_records = [record for record in records if not record.get("is_correct")]
    summary = analyze_zero_shot_errors(
        records,
        max_examples_per_category=args.max_examples_per_category,
    )

    summary_path = output_dir / "zero_shot_error_summary.json"
    markdown_path = output_dir / "zero_shot_error_examples.md"
    jsonl_path = output_dir / "zero_shot_error_examples.jsonl"

    write_summary(summary_path, summary)
    write_examples_markdown(
        markdown_path,
        summary,
        max_examples_per_category=args.max_examples_per_category,
    )
    write_examples_jsonl(jsonl_path, incorrect_records)

    print(json.dumps(summary_without_examples(summary), indent=2, ensure_ascii=False))
    print(f"Correct: {len(correct_records)}")
    print(f"Incorrect: {len(incorrect_records)}")
    print(f"Wrote summary to {display_path(summary_path)}")
    print(f"Wrote markdown examples to {display_path(markdown_path)}")
    print(f"Wrote JSONL examples to {display_path(jsonl_path)}")
    return 0


def summary_without_examples(summary: dict) -> dict:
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
