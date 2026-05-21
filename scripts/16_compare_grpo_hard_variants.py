#!/usr/bin/env python
"""Compare SFT, GRPO hard-small, and GRPO hard-1000 dev predictions offline."""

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


DEFAULT_SFT = ROOT_DIR / "outputs" / "zero_shot_geoqa_dev_predictions_v1_sft_full_merged.jsonl"
DEFAULT_HARD_SMALL = ROOT_DIR / "outputs" / "zero_shot_geoqa_dev_predictions_v1_grpo_hard_pilot_merged.jsonl"
DEFAULT_HARD_1000 = (
    ROOT_DIR / "outputs" / "zero_shot_geoqa_dev_predictions_v1_grpo_hard_1000_pilot_merged.jsonl"
)
DEFAULT_MINING_SMALL = ROOT_DIR / "outputs" / "grpo_hard_mining_summary.json"
DEFAULT_MINING_1000 = ROOT_DIR / "outputs" / "grpo_hard_mining_train1000_summary_merged.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft", type=Path, default=DEFAULT_SFT)
    parser.add_argument("--hard_small", type=Path, default=DEFAULT_HARD_SMALL)
    parser.add_argument("--hard_1000", type=Path, default=DEFAULT_HARD_1000)
    parser.add_argument("--mining_small", type=Path, default=DEFAULT_MINING_SMALL)
    parser.add_argument("--mining_1000", type=Path, default=DEFAULT_MINING_1000)
    parser.add_argument(
        "--output_summary",
        type=Path,
        default=ROOT_DIR / "outputs" / "grpo_hard_variant_comparison_summary.json",
    )
    parser.add_argument(
        "--output_report",
        type=Path,
        default=ROOT_DIR / "outputs" / "grpo_hard_variant_comparison_report.md",
    )
    parser.add_argument(
        "--output_examples",
        type=Path,
        default=ROOT_DIR / "outputs" / "grpo_hard_variant_comparison_examples.jsonl",
    )
    parser.add_argument("--max_examples", type=int, default=10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sft = read_jsonl(resolve_path(args.sft))
    hard_small = read_jsonl(resolve_path(args.hard_small))
    hard_1000 = read_jsonl(resolve_path(args.hard_1000))
    mining_small = read_json(resolve_path(args.mining_small))
    mining_1000 = read_json(resolve_path(args.mining_1000))

    aligned = align_records(sft=sft, hard_small=hard_small, hard_1000=hard_1000)
    comparison = compare_aligned(aligned=aligned, max_examples=args.max_examples)
    mining = compare_mining_summaries(mining_small=mining_small, mining_1000=mining_1000)
    recommendations = build_recommendations(comparison=comparison, mining=mining)

    summary = {
        "inputs": {
            "sft": display_path(resolve_path(args.sft)),
            "hard_small": display_path(resolve_path(args.hard_small)),
            "hard_1000": display_path(resolve_path(args.hard_1000)),
            "mining_small": display_path(resolve_path(args.mining_small)),
            "mining_1000": display_path(resolve_path(args.mining_1000)),
        },
        "accuracy": {
            "sft": accuracy([row["sft"] for row in aligned]),
            "hard_small": accuracy([row["hard_small"] for row in aligned]),
            "hard_1000": accuracy([row["hard_1000"] for row in aligned]),
        },
        "pairwise": comparison["pairwise"],
        "three_way": comparison["three_way"],
        "hard_small_vs_hard_1000_categories": comparison["hard_small_vs_hard_1000_categories"],
        "mining_comparison": mining,
        "recommendations": recommendations,
        "examples": comparison["examples"],
    }

    write_json(resolve_path(args.output_summary), summary)
    write_examples_jsonl(resolve_path(args.output_examples), comparison["flat_examples"])
    write_report(resolve_path(args.output_report), summary, max_examples=args.max_examples)

    print(json.dumps(compact_summary(summary), indent=2, ensure_ascii=False))
    print(f"Wrote summary to {display_path(resolve_path(args.output_summary))}")
    print(f"Wrote report to {display_path(resolve_path(args.output_report))}")
    print(f"Wrote examples to {display_path(resolve_path(args.output_examples))}")
    return 0


def align_records(
    sft: list[dict[str, Any]],
    hard_small: list[dict[str, Any]],
    hard_1000: list[dict[str, Any]],
) -> list[dict[str, dict[str, Any]]]:
    sft_by_id = {record["id"]: record for record in sft}
    small_by_id = {record["id"]: record for record in hard_small}
    large_by_id = {record["id"]: record for record in hard_1000}
    common_ids = sorted(
        set(sft_by_id).intersection(small_by_id).intersection(large_by_id),
        key=lambda record_id: int(sft_by_id[record_id].get("original_index", 10**12)),
    )
    return [
        {
            "sft": sft_by_id[record_id],
            "hard_small": small_by_id[record_id],
            "hard_1000": large_by_id[record_id],
        }
        for record_id in common_ids
    ]


def compare_aligned(aligned: list[dict[str, dict[str, Any]]], max_examples: int) -> dict[str, Any]:
    pairwise = {
        "sft_to_hard_small": pairwise_compare(aligned, "sft", "hard_small"),
        "sft_to_hard_1000": pairwise_compare(aligned, "sft", "hard_1000"),
        "hard_small_to_hard_1000": pairwise_compare(aligned, "hard_small", "hard_1000"),
    }
    three_way_counts = Counter()
    small_correct_large_wrong = []
    small_wrong_large_correct = []
    all_wrong = []
    all_correct = []

    for row in aligned:
        sft_correct = is_correct(row["sft"])
        small_correct = is_correct(row["hard_small"])
        large_correct = is_correct(row["hard_1000"])
        if sft_correct and small_correct and large_correct:
            three_way_counts["all_three_correct"] += 1
            all_correct.append(row)
        elif not sft_correct and not small_correct and not large_correct:
            three_way_counts["all_three_wrong"] += 1
            all_wrong.append(row)
        if small_correct and not large_correct:
            small_correct_large_wrong.append(row)
        if not small_correct and large_correct:
            small_wrong_large_correct.append(row)

    regression_examples = [
        build_variant_example(row, "hard_small_correct_hard_1000_wrong")
        for row in small_correct_large_wrong
    ]
    improvement_examples = [
        build_variant_example(row, "hard_small_wrong_hard_1000_correct")
        for row in small_wrong_large_correct
    ]
    both_wrong_examples = [build_variant_example(row, "all_three_wrong") for row in all_wrong]

    regression_categories = Counter(example["category"] for example in regression_examples)
    improvement_categories = Counter(example["category"] for example in improvement_examples)
    flat_examples = [
        *regression_examples,
        *improvement_examples,
        *both_wrong_examples,
    ]

    return {
        "pairwise": pairwise,
        "three_way": {
            "total_aligned": len(aligned),
            "all_three_correct": three_way_counts["all_three_correct"],
            "all_three_wrong": three_way_counts["all_three_wrong"],
            "hard_small_correct_but_hard_1000_wrong": len(small_correct_large_wrong),
            "hard_small_wrong_but_hard_1000_correct": len(small_wrong_large_correct),
        },
        "hard_small_vs_hard_1000_categories": {
            "regression": dict(sorted(regression_categories.items())),
            "improvement": dict(sorted(improvement_categories.items())),
        },
        "examples": {
            "hard_small_correct_hard_1000_wrong": regression_examples[:max_examples],
            "hard_small_wrong_hard_1000_correct": improvement_examples[:max_examples],
            "all_three_wrong": both_wrong_examples[:max_examples],
        },
        "flat_examples": flat_examples,
    }


def pairwise_compare(aligned: list[dict[str, dict[str, Any]]], before: str, after: str) -> dict[str, Any]:
    improved = 0
    regressed = 0
    both_correct = 0
    both_wrong = 0
    for row in aligned:
        before_correct = is_correct(row[before])
        after_correct = is_correct(row[after])
        if not before_correct and after_correct:
            improved += 1
        elif before_correct and not after_correct:
            regressed += 1
        elif before_correct and after_correct:
            both_correct += 1
        else:
            both_wrong += 1
    return {
        "improved": improved,
        "regressed": regressed,
        "net": improved - regressed,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "net_accuracy_points": safe_divide(improved - regressed, len(aligned)),
    }


def build_variant_example(row: dict[str, dict[str, Any]], transition: str) -> dict[str, Any]:
    sft = row["sft"]
    hard_small = row["hard_small"]
    hard_1000 = row["hard_1000"]
    target = hard_1000 if transition != "hard_small_wrong_hard_1000_correct" else hard_1000
    category = categorize_numeric_change(
        pred_answer=target.get("pred_answer"),
        gold_answer=target.get("gold_answer"),
        choices=target.get("choices"),
        has_answer_tag=bool(target.get("has_answer_tag")),
    )
    return {
        "id": target.get("id"),
        "transition": transition,
        "category": category,
        "question": target.get("question"),
        "choices": target.get("choices"),
        "gold_answer": target.get("gold_answer"),
        "sft_pred_answer": sft.get("pred_answer"),
        "hard_small_pred_answer": hard_small.get("pred_answer"),
        "hard_1000_pred_answer": hard_1000.get("pred_answer"),
        "sft_is_correct": sft.get("is_correct"),
        "hard_small_is_correct": hard_small.get("is_correct"),
        "hard_1000_is_correct": hard_1000.get("is_correct"),
        "sft_prediction": sft.get("prediction"),
        "hard_small_prediction": hard_small.get("prediction"),
        "hard_1000_prediction": hard_1000.get("prediction"),
    }


def categorize_numeric_change(
    pred_answer: Any,
    gold_answer: Any,
    choices: list[str] | None,
    has_answer_tag: bool,
) -> str:
    if pred_answer is None or not has_answer_tag:
        return "parse_or_format_issue"
    pred = parse_float(pred_answer)
    gold = parse_float(gold_answer)
    if pred is None or gold is None:
        return "parse_or_format_issue"
    if close(pred, 180.0 - gold):
        return "complement_angle_error"
    if close(pred, gold / 2.0) or close(pred, gold * 2.0):
        return "half_double_error"
    if is_option_confusion(pred, gold, choices):
        return "option_confusion"
    return "numeric_other"


def compare_mining_summaries(mining_small: dict[str, Any], mining_1000: dict[str, Any]) -> dict[str, Any]:
    keys = ["keep_rate", "avg_group_correct_rate", "avg_group_reward_std", "avg_completion_chars"]
    comparison = {}
    for key in keys:
        small_value = float(mining_small.get(key, 0.0) or 0.0)
        large_value = float(mining_1000.get(key, 0.0) or 0.0)
        comparison[key] = {
            "small_200": small_value,
            "hard_1000": large_value,
            "delta_1000_minus_200": large_value - small_value,
        }
    return {
        "small_200": mining_small,
        "hard_1000": mining_1000,
        "key_deltas": comparison,
        "interpretation": (
            "The 1000-sample mining run has similar signal density to the first-200 run, "
            "but it likely adds more heterogeneous or noisier samples because keep_rate and "
            "reward_std are slightly lower while the subset is much larger."
        ),
    }


def build_recommendations(comparison: dict[str, Any], mining: dict[str, Any]) -> list[dict[str, str]]:
    hard_1000_net = comparison["pairwise"]["hard_small_to_hard_1000"]["net"]
    return [
        {
            "priority": "1",
            "recommendation": "Use the hard_small checkpoint as the current best dev checkpoint unless hard_1000 improves with more filtering.",
            "reason": f"hard_small -> hard_1000 net is {hard_1000_net}, so hard_1000 did not dominate hard_small.",
        },
        {
            "priority": "2",
            "recommendation": "Create a filtered hard_1000 subset with stricter criteria: 0.25 <= group_correct_rate <= 0.75, group_reward_std >= 0.25, avg_completion_chars <= 180.",
            "reason": "The broader 1000 subset has similar aggregate signal but may include noisier or less stable groups.",
        },
        {
            "priority": "3",
            "recommendation": "Do reward v2 offline analysis next, especially numeric closeness and near-miss bins.",
            "reason": "Regressions and improvements are both mostly numeric answer changes; binary reward is likely too coarse.",
        },
        {
            "priority": "4",
            "recommendation": "Do not continue hard_1000 training blindly without filtering or reward diagnostics.",
            "reason": "The 300-step hard_1000 result regressed relative to hard_small on dev.",
        },
    ]


def write_report(path: Path, summary: dict[str, Any], max_examples: int) -> None:
    lines = [
        "# GRPO Hard Variant Comparison",
        "",
        "This report compares SFT full, GRPO hard-small, and GRPO hard-1000 on the same dev ids. It does not train, load a model, or inspect test errors.",
        "",
        "## Accuracy",
        "",
    ]
    for name, value in summary["accuracy"].items():
        lines.append(f"- {name}: {value:.4f}")

    lines.extend(["", "## Pairwise Changes", ""])
    for name, stats in summary["pairwise"].items():
        lines.append(
            f"- {name}: improved={stats['improved']}, regressed={stats['regressed']}, "
            f"net={stats['net']} ({stats['net_accuracy_points'] * 100:.2f} pp)"
        )

    three_way = summary["three_way"]
    lines.extend(
        [
            "",
            "## Three-Way Counts",
            "",
            f"- all three correct: {three_way['all_three_correct']}",
            f"- all three wrong: {three_way['all_three_wrong']}",
            f"- hard_small correct but hard_1000 wrong: {three_way['hard_small_correct_but_hard_1000_wrong']}",
            f"- hard_small wrong but hard_1000 correct: {three_way['hard_small_wrong_but_hard_1000_correct']}",
            "",
            "## Regression Categories",
            "",
            f"- hard_small correct -> hard_1000 wrong: {summary['hard_small_vs_hard_1000_categories']['regression']}",
            f"- hard_small wrong -> hard_1000 correct: {summary['hard_small_vs_hard_1000_categories']['improvement']}",
            "",
            "## Mining Summary Comparison",
            "",
        ]
    )
    for key, values in summary["mining_comparison"]["key_deltas"].items():
        lines.append(
            f"- {key}: small_200={values['small_200']:.4f}, "
            f"hard_1000={values['hard_1000']:.4f}, delta={values['delta_1000_minus_200']:.4f}"
        )
    lines.extend(["", summary["mining_comparison"]["interpretation"], "", "## Recommendations", ""])
    for item in summary["recommendations"]:
        lines.append(f"{item['priority']}. {item['recommendation']}  ")
        lines.append(f"   Reason: {item['reason']}")

    append_examples(
        lines,
        "hard_small correct but hard_1000 wrong",
        summary["examples"]["hard_small_correct_hard_1000_wrong"],
        max_examples,
    )
    append_examples(
        lines,
        "hard_small wrong but hard_1000 correct",
        summary["examples"]["hard_small_wrong_hard_1000_correct"],
        max_examples,
    )
    append_examples(lines, "all three wrong", summary["examples"]["all_three_wrong"], max_examples)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def append_examples(lines: list[str], title: str, examples: list[dict[str, Any]], max_examples: int) -> None:
    lines.extend(["", f"## Examples: {title}", ""])
    for example in examples[:max_examples]:
        lines.extend(
            [
                f"### {example['id']}",
                "",
                f"- category: `{example['category']}`",
                f"- gold_answer: `{example['gold_answer']}`",
                f"- SFT pred: `{example['sft_pred_answer']}`",
                f"- hard_small pred: `{example['hard_small_pred_answer']}`",
                f"- hard_1000 pred: `{example['hard_1000_pred_answer']}`",
                f"- choices: {example['choices']}",
                "",
                "**Question**",
                "",
                str(example["question"]),
                "",
                "**SFT Prediction**",
                "",
                "```text",
                str(example["sft_prediction"]),
                "```",
                "",
                "**hard_small Prediction**",
                "",
                "```text",
                str(example["hard_small_prediction"]),
                "```",
                "",
                "**hard_1000 Prediction**",
                "",
                "```text",
                str(example["hard_1000_prediction"]),
                "```",
                "",
            ]
        )


def accuracy(records: list[dict[str, Any]]) -> float:
    return safe_divide(sum(is_correct(record) for record in records), len(records))


def is_correct(record: dict[str, Any]) -> bool:
    return bool(record.get("is_correct"))


def is_option_confusion(pred: float, gold: float, choices: list[str] | None) -> bool:
    if not choices:
        return False
    choice_values = [value for value in (parse_float(choice) for choice in choices) if value is not None]
    return any(close(pred, value) for value in choice_values) and not close(pred, gold)


def parse_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    text = text.replace("°", "").replace(",", "")
    text = re.sub(r"[^\d.\-+eE]", "", text)
    if text in {"", ".", "-", "+", "+.", "-."}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def close(left: float, right: float, abs_tol: float = 1e-3, rel_tol: float = 1e-3) -> bool:
    return math.isclose(left, right, abs_tol=abs_tol, rel_tol=rel_tol)


def compact_summary(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "accuracy": summary["accuracy"],
        "pairwise": summary["pairwise"],
        "three_way": summary["three_way"],
        "hard_small_vs_hard_1000_categories": summary["hard_small_vs_hard_1000_categories"],
        "mining_key_deltas": summary["mining_comparison"]["key_deltas"],
        "top_recommendation": summary["recommendations"][0],
    }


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


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing JSON file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def write_examples_jsonl(path: Path, examples: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
