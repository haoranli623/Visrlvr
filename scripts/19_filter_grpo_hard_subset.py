#!/usr/bin/env python
"""Filter a cleaner train-only GRPO hard subset from mined GeoQA rollouts."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.verifier import _to_float as verifier_to_float


DEFAULT_ROLLOUTS = ROOT_DIR / "outputs" / "grpo_hard_mining_train1000_rollouts_merged.jsonl"
DEFAULT_INPUT_SUBSET = ROOT_DIR / "data" / "processed" / "grpo_geoqa_train_hard_1000_merged.jsonl"
DEFAULT_OUTPUT_SUBSET = (
    ROOT_DIR / "data" / "processed" / "grpo_geoqa_train_hard_1000_filtered.jsonl"
)
DEFAULT_OUTPUT_SUMMARY = ROOT_DIR / "outputs" / "grpo_hard_1000_filter_summary.json"
DEFAULT_OUTPUT_EXAMPLES = ROOT_DIR / "outputs" / "grpo_hard_1000_filter_examples.md"
STRUCTURAL_CATEGORIES = ("option_confusion", "half_double_error", "complement_angle_error")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, default=DEFAULT_ROLLOUTS)
    parser.add_argument("--input_subset", type=Path, default=DEFAULT_INPUT_SUBSET)
    parser.add_argument("--output_subset", type=Path, default=DEFAULT_OUTPUT_SUBSET)
    parser.add_argument("--output_summary", type=Path, default=DEFAULT_OUTPUT_SUMMARY)
    parser.add_argument("--output_examples", type=Path, default=DEFAULT_OUTPUT_EXAMPLES)
    parser.add_argument("--min_group_correct_rate", type=float, default=0.25)
    parser.add_argument("--max_group_correct_rate", type=float, default=0.75)
    parser.add_argument("--min_group_reward_std", type=float, default=0.25)
    parser.add_argument("--max_avg_completion_chars", type=float, default=180.0)
    parser.add_argument(
        "--min_structural_errors",
        type=int,
        default=2,
        help="Exclude groups with at least this many detectable structural wrong completions.",
    )
    parser.add_argument("--max_examples", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.min_group_correct_rate > args.max_group_correct_rate:
        raise ValueError("--min_group_correct_rate must be <= --max_group_correct_rate")
    if args.min_structural_errors < 1:
        raise ValueError("--min_structural_errors must be >= 1")

    rollouts = read_jsonl(resolve_path(args.rollouts))
    hard_subset = read_jsonl(resolve_path(args.input_subset))
    require_train_records(rollouts, "rollout")
    require_train_records(hard_subset, "hard subset")
    rollout_by_id = index_by_id(rollouts, "rollout")
    index_by_id(hard_subset, "hard subset")

    filtered, rejected, summary = filter_subset(
        hard_subset=hard_subset,
        rollout_by_id=rollout_by_id,
        args=args,
    )
    filtered = sort_subset(filtered)

    write_jsonl(resolve_path(args.output_subset), filtered)
    write_json(resolve_path(args.output_summary), summary)
    write_examples_markdown(
        path=resolve_path(args.output_examples),
        summary=summary,
        filtered=filtered,
        rejected=rejected,
        max_examples=args.max_examples,
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote filtered subset to {display_path(resolve_path(args.output_subset))}")
    print(f"Wrote filter summary to {display_path(resolve_path(args.output_summary))}")
    print(f"Wrote filter examples to {display_path(resolve_path(args.output_examples))}")
    return 0


def filter_subset(
    hard_subset: list[dict[str, Any]],
    rollout_by_id: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    filtered = []
    rejected = []
    exclusion_reasons: Counter[str] = Counter()
    detected_input_categories: Counter[str] = Counter()
    detected_input_category_groups: Counter[str] = Counter()
    excluded_noisy_categories: Counter[str] = Counter()
    excluded_noisy_category_groups: Counter[str] = Counter()
    candidate_analyses = []
    kept_analyses = []

    for record in hard_subset:
        record_id = str(record["id"])
        rollout = rollout_by_id.get(record_id)
        if rollout is None:
            exclusion_reasons["missing_rollout"] += 1
            rejected.append({"record": record, "reasons": ["missing_rollout"], "analysis": None})
            continue

        analysis = analyze_rollout(rollout)
        candidate_analyses.append(analysis)
        add_category_counts(
            analysis["structural_category_counts"],
            completion_counts=detected_input_categories,
            group_counts=detected_input_category_groups,
        )

        reasons = apply_filter_criteria(analysis, args)
        for reason in reasons:
            exclusion_reasons[reason] += 1
        if reasons:
            if "high_structural_noise" in reasons:
                add_category_counts(
                    analysis["structural_category_counts"],
                    completion_counts=excluded_noisy_categories,
                    group_counts=excluded_noisy_category_groups,
                )
            rejected.append({"record": record, "reasons": reasons, "analysis": analysis})
            continue

        filtered.append(add_filter_metadata(record, analysis, args))
        kept_analyses.append(analysis)

    summary = build_summary(
        hard_subset=hard_subset,
        filtered=filtered,
        rejected=rejected,
        candidate_analyses=candidate_analyses,
        kept_analyses=kept_analyses,
        exclusion_reasons=exclusion_reasons,
        detected_input_categories=detected_input_categories,
        detected_input_category_groups=detected_input_category_groups,
        excluded_noisy_categories=excluded_noisy_categories,
        excluded_noisy_category_groups=excluded_noisy_category_groups,
        args=args,
    )
    return filtered, rejected, summary


def apply_filter_criteria(analysis: dict[str, Any], args: argparse.Namespace) -> list[str]:
    reasons = []
    if not args.min_group_correct_rate <= analysis["group_correct_rate"] <= args.max_group_correct_rate:
        reasons.append("group_correct_rate_outside_range")
    if analysis["group_reward_std"] < args.min_group_reward_std:
        reasons.append("group_reward_std_below_min")
    if analysis["avg_completion_chars"] > args.max_avg_completion_chars:
        reasons.append("avg_completion_chars_above_max")
    if analysis["structural_error_count"] >= args.min_structural_errors:
        reasons.append("high_structural_noise")
    return reasons


def analyze_rollout(rollout: dict[str, Any]) -> dict[str, Any]:
    category_counts: Counter[str] = Counter()
    completion_rows = []
    gold_answer = str(rollout.get("gold_answer", ""))
    for completion in rollout.get("completions", []):
        is_correct = bool(completion.get("is_correct"))
        category = None
        if not is_correct:
            category = classify_numeric_error(
                pred_answer=completion.get("pred_answer"),
                gold_answer=gold_answer,
                choices=rollout.get("choices"),
            )
            if category in STRUCTURAL_CATEGORIES:
                category_counts[category] += 1

        completion_rows.append(
            {
                "pred_answer": completion.get("pred_answer"),
                "is_correct": is_correct,
                "category": category,
                "reward": completion.get("reward"),
                "completion_chars": completion.get("completion_chars"),
            }
        )

    return {
        "id": rollout.get("id"),
        "original_index": rollout.get("original_index"),
        "question": rollout.get("question"),
        "choices": rollout.get("choices"),
        "gold_answer": gold_answer,
        "group_correct_rate": float(rollout.get("group_correct_rate", 0.0) or 0.0),
        "group_reward_std": float(rollout.get("group_reward_std", 0.0) or 0.0),
        "group_reward_mean": float(rollout.get("group_reward_mean", 0.0) or 0.0),
        "avg_completion_chars": float(rollout.get("avg_completion_chars", 0.0) or 0.0),
        "structural_error_count": sum(category_counts.values()),
        "structural_category_counts": dict(category_counts),
        "completion_rows": completion_rows,
    }


def classify_numeric_error(
    pred_answer: Any,
    gold_answer: Any,
    choices: list[str] | None,
) -> str | None:
    pred_value = parse_numeric(pred_answer)
    gold_value = parse_numeric(gold_answer)
    if pred_value is None or gold_value is None:
        return None
    if close(pred_value, gold_value / 2.0) or close(pred_value, gold_value * 2.0):
        return "half_double_error"
    if close(pred_value, 180.0 - gold_value):
        return "complement_angle_error"
    if is_option_confusion(pred_value, gold_value, choices):
        return "option_confusion"
    return "numeric_other"


def add_filter_metadata(
    record: dict[str, Any],
    analysis: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    output = dict(record)
    metadata = dict(record.get("metadata") or {})
    metadata.update(
        {
            "hard_filter_name": "hard_1000_filtered_v1",
            "hard_filter_group_correct_rate": analysis["group_correct_rate"],
            "hard_filter_group_reward_std": analysis["group_reward_std"],
            "hard_filter_avg_completion_chars": analysis["avg_completion_chars"],
            "hard_filter_structural_error_count": analysis["structural_error_count"],
            "hard_filter_structural_category_counts": analysis["structural_category_counts"],
            "hard_filter_min_group_correct_rate": args.min_group_correct_rate,
            "hard_filter_max_group_correct_rate": args.max_group_correct_rate,
            "hard_filter_min_group_reward_std": args.min_group_reward_std,
            "hard_filter_max_avg_completion_chars": args.max_avg_completion_chars,
            "hard_filter_min_structural_errors": args.min_structural_errors,
        }
    )
    output["metadata"] = metadata
    return output


def build_summary(
    hard_subset: list[dict[str, Any]],
    filtered: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    candidate_analyses: list[dict[str, Any]],
    kept_analyses: list[dict[str, Any]],
    exclusion_reasons: Counter[str],
    detected_input_categories: Counter[str],
    detected_input_category_groups: Counter[str],
    excluded_noisy_categories: Counter[str],
    excluded_noisy_category_groups: Counter[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    input_count = len(hard_subset)
    kept_count = len(filtered)
    return {
        "split": "train",
        "input_hard_samples": input_count,
        "kept_samples": kept_count,
        "rejected_samples": len(rejected),
        "keep_rate": kept_count / input_count if input_count else 0.0,
        "avg_group_correct_rate": mean([row["group_correct_rate"] for row in kept_analyses]),
        "avg_group_reward_std": mean([row["group_reward_std"] for row in kept_analyses]),
        "avg_completion_chars": mean([row["avg_completion_chars"] for row in kept_analyses]),
        "input_hard_stats": summarize_analyses(candidate_analyses),
        "kept_stats": summarize_analyses(kept_analyses),
        "criteria": {
            "min_group_correct_rate": args.min_group_correct_rate,
            "max_group_correct_rate": args.max_group_correct_rate,
            "min_group_reward_std": args.min_group_reward_std,
            "max_avg_completion_chars": args.max_avg_completion_chars,
            "min_detectable_structural_errors_for_exclusion": args.min_structural_errors,
            "structural_categories": list(STRUCTURAL_CATEGORIES),
        },
        "exclusion_reason_counts": dict(sorted(exclusion_reasons.items())),
        "estimated_detected_noisy_categories_in_input": category_summary(
            detected_input_categories,
            detected_input_category_groups,
        ),
        "estimated_excluded_noisy_categories": category_summary(
            excluded_noisy_categories,
            excluded_noisy_category_groups,
        ),
    }


def summarize_analyses(analyses: list[dict[str, Any]]) -> dict[str, float | int]:
    return {
        "samples": len(analyses),
        "avg_group_correct_rate": mean([row["group_correct_rate"] for row in analyses]),
        "avg_group_reward_std": mean([row["group_reward_std"] for row in analyses]),
        "avg_group_reward_mean": mean([row["group_reward_mean"] for row in analyses]),
        "avg_completion_chars": mean([row["avg_completion_chars"] for row in analyses]),
        "avg_structural_error_count": mean([row["structural_error_count"] for row in analyses]),
    }


def category_summary(completion_counts: Counter[str], group_counts: Counter[str]) -> dict[str, Any]:
    return {
        category: {
            "completion_count": int(completion_counts.get(category, 0)),
            "group_count": int(group_counts.get(category, 0)),
        }
        for category in STRUCTURAL_CATEGORIES
    }


def add_category_counts(
    category_counts: dict[str, int],
    completion_counts: Counter[str],
    group_counts: Counter[str],
) -> None:
    for category in STRUCTURAL_CATEGORIES:
        count = int(category_counts.get(category, 0) or 0)
        if count:
            completion_counts[category] += count
            group_counts[category] += 1


def write_examples_markdown(
    path: Path,
    summary: dict[str, Any],
    filtered: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    max_examples: int,
) -> None:
    lines = [
        "# GRPO Hard 1000 Filter Examples",
        "",
        "This report filters train-only hard-mining outputs. It does not use dev/test data or start training.",
        "",
        "## Summary",
        "",
        f"- input_hard_samples: {summary['input_hard_samples']}",
        f"- kept_samples: {summary['kept_samples']}",
        f"- keep_rate: {summary['keep_rate']:.4f}",
        f"- avg_group_correct_rate: {summary['avg_group_correct_rate']:.4f}",
        f"- avg_group_reward_std: {summary['avg_group_reward_std']:.4f}",
        f"- avg_completion_chars: {summary['avg_completion_chars']:.2f}",
        "",
        "## Criteria",
        "",
    ]
    for key, value in summary["criteria"].items():
        lines.append(f"- {key}: {value}")

    lines.extend(["", "## Exclusion Reasons", ""])
    for reason, count in summary["exclusion_reason_counts"].items():
        lines.append(f"- {reason}: {count}")

    lines.extend(["", "## Estimated Excluded Noisy Categories", ""])
    append_category_summary(lines, summary["estimated_excluded_noisy_categories"])

    lines.extend(["", "## Kept Signal Examples", ""])
    for record in filtered[:max_examples]:
        append_kept_example(lines, record)

    lines.extend(["", "## Excluded Structural Noise Examples", ""])
    noisy_rejected = [
        row for row in rejected if "high_structural_noise" in row["reasons"] and row["analysis"]
    ]
    for row in noisy_rejected[:max_examples]:
        append_rejected_example(lines, row)

    lines.extend(["", "## Excluded Length Or Signal Examples", ""])
    threshold_rejected = [
        row for row in rejected if "high_structural_noise" not in row["reasons"] and row["analysis"]
    ]
    for row in threshold_rejected[:max_examples]:
        append_rejected_example(lines, row)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def append_category_summary(lines: list[str], categories: dict[str, dict[str, int]]) -> None:
    for category in STRUCTURAL_CATEGORIES:
        stats = categories[category]
        lines.append(
            f"- {category}: groups={stats['group_count']}, completions={stats['completion_count']}"
        )


def append_kept_example(lines: list[str], record: dict[str, Any]) -> None:
    metadata = record.get("metadata") or {}
    lines.extend(
        [
            f"### {record.get('id')}",
            "",
            f"- group_correct_rate: {metadata.get('hard_filter_group_correct_rate')}",
            f"- group_reward_std: {metadata.get('hard_filter_group_reward_std')}",
            f"- avg_completion_chars: {metadata.get('hard_filter_avg_completion_chars')}",
            f"- structural_error_count: {metadata.get('hard_filter_structural_error_count')}",
            f"- choices: {record.get('choices')}",
            "",
            str(record.get("question", "")),
            "",
        ]
    )


def append_rejected_example(lines: list[str], row: dict[str, Any]) -> None:
    record = row["record"]
    analysis = row["analysis"]
    lines.extend(
        [
            f"### {record.get('id')}",
            "",
            f"- reasons: {row['reasons']}",
            f"- group_correct_rate: {analysis['group_correct_rate']:.4f}",
            f"- group_reward_std: {analysis['group_reward_std']:.4f}",
            f"- avg_completion_chars: {analysis['avg_completion_chars']:.2f}",
            f"- structural_category_counts: {analysis['structural_category_counts']}",
            f"- choices: {record.get('choices')}",
            "",
            str(record.get("question", "")),
            "",
            "Completion outcomes:",
            "",
        ]
    )
    for completion in analysis["completion_rows"]:
        lines.append(
            f"- pred={completion['pred_answer']!r}, correct={completion['is_correct']}, "
            f"category={completion['category']}, chars={completion['completion_chars']}"
        )
    lines.append("")


def require_train_records(records: list[dict[str, Any]], label: str) -> None:
    non_train_ids = [str(record.get("id")) for record in records if record.get("split") != "train"]
    if non_train_ids:
        raise ValueError(
            f"{label} input must contain train records only; found non-train ids {non_train_ids[:10]}"
        )


def index_by_id(records: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    indexed = {}
    duplicates = []
    for record in records:
        record_id = str(record.get("id"))
        if record_id in indexed:
            duplicates.append(record_id)
        indexed[record_id] = record
    if duplicates:
        raise ValueError(f"Duplicate {label} ids found: {duplicates[:10]}")
    return indexed


def sort_subset(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        records,
        key=lambda record: int((record.get("metadata") or {}).get("original_index", 10**12)),
    )


def is_option_confusion(pred_value: float, gold_value: float, choices: list[str] | None) -> bool:
    if not choices:
        return False
    choice_values = [value for value in (parse_numeric(choice) for choice in choices) if value is not None]
    return any(close(pred_value, value) for value in choice_values) and not close(
        pred_value,
        gold_value,
    )


def parse_numeric(value: Any) -> float | None:
    if value is None:
        return None
    parsed = verifier_to_float(str(value))
    if parsed is not None:
        return parsed
    cleaned = re.sub(r"[^\d.\-+eE]", "", str(value))
    try:
        return float(cleaned)
    except ValueError:
        return None


def close(left: float, right: float, abs_tol: float = 1e-3, rel_tol: float = 1e-3) -> bool:
    return math.isclose(left, right, abs_tol=abs_tol, rel_tol=rel_tol)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing JSONL file: {path}")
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


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def mean(values: list[float | int]) -> float:
    return sum(values) / len(values) if values else 0.0


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
