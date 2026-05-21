#!/usr/bin/env python
"""Diagnose why GRPO improves only slightly over SFT using offline artifacts."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))


DEFAULT_SFT_DEV = ROOT_DIR / "outputs" / "zero_shot_geoqa_dev_predictions_v1_sft_full_merged.jsonl"
DEFAULT_GRPO_HARD_DEV = (
    ROOT_DIR / "outputs" / "zero_shot_geoqa_dev_predictions_v1_grpo_hard_pilot_merged.jsonl"
)
DEFAULT_GRPO_PILOT_DEV = ROOT_DIR / "outputs" / "zero_shot_geoqa_dev_predictions_v1_grpo_pilot_merged.jsonl"
DEFAULT_MINING_ROLLOUTS = ROOT_DIR / "outputs" / "grpo_hard_mining_train_rollouts.jsonl"
DEFAULT_MINING_SUMMARY = ROOT_DIR / "outputs" / "grpo_hard_mining_summary.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft_dev", type=Path, default=DEFAULT_SFT_DEV)
    parser.add_argument("--grpo_hard_dev", type=Path, default=DEFAULT_GRPO_HARD_DEV)
    parser.add_argument("--grpo_pilot_dev", type=Path, default=DEFAULT_GRPO_PILOT_DEV)
    parser.add_argument("--mining_rollouts", type=Path, default=DEFAULT_MINING_ROLLOUTS)
    parser.add_argument("--mining_summary", type=Path, default=DEFAULT_MINING_SUMMARY)
    parser.add_argument("--output_summary", type=Path, default=ROOT_DIR / "outputs" / "grpo_diagnosis_summary.json")
    parser.add_argument("--output_report", type=Path, default=ROOT_DIR / "outputs" / "grpo_diagnosis_report.md")
    parser.add_argument("--max_examples", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sft_records = read_jsonl(resolve_path(args.sft_dev))
    grpo_hard_records = read_jsonl(resolve_path(args.grpo_hard_dev))
    grpo_pilot_records = read_optional_jsonl(resolve_path(args.grpo_pilot_dev))
    mining_rollouts = read_jsonl(resolve_path(args.mining_rollouts))
    mining_summary = read_json(resolve_path(args.mining_summary))

    comparison = compare_predictions(
        sft_records=sft_records,
        grpo_records=grpo_hard_records,
        max_examples=args.max_examples,
    )
    mining_analysis = analyze_mining_rollouts(mining_rollouts=mining_rollouts, mining_summary=mining_summary)
    optional_pilot = summarize_predictions(grpo_pilot_records) if grpo_pilot_records else None
    sft_summary = summarize_predictions(sft_records)
    grpo_hard_summary = summarize_predictions(grpo_hard_records)
    diagnosis = build_diagnosis(
        comparison=comparison,
        mining_analysis=mining_analysis,
        sft_summary=sft_summary,
        grpo_hard_summary=grpo_hard_summary,
    )

    summary = {
        "inputs": {
            "sft_dev": display_path(resolve_path(args.sft_dev)),
            "grpo_hard_dev": display_path(resolve_path(args.grpo_hard_dev)),
            "grpo_pilot_dev": display_path(resolve_path(args.grpo_pilot_dev))
            if resolve_path(args.grpo_pilot_dev).exists()
            else None,
            "mining_rollouts": display_path(resolve_path(args.mining_rollouts)),
            "mining_summary": display_path(resolve_path(args.mining_summary)),
        },
        "sft_full_dev": sft_summary,
        "grpo_hard_pilot_dev": grpo_hard_summary,
        "grpo_pilot_dev": optional_pilot,
        "sft_vs_grpo_hard": comparison,
        "hard_mining": mining_analysis,
        "diagnosis": diagnosis,
        "recommendations": build_recommendations(),
    }

    write_json(resolve_path(args.output_summary), summary)
    write_report(resolve_path(args.output_report), summary)
    print(json.dumps(compact_summary(summary), indent=2, ensure_ascii=False))
    print(f"Wrote diagnosis summary to {display_path(resolve_path(args.output_summary))}")
    print(f"Wrote diagnosis report to {display_path(resolve_path(args.output_report))}")
    return 0


def compare_predictions(
    sft_records: list[dict[str, Any]],
    grpo_records: list[dict[str, Any]],
    max_examples: int,
) -> dict[str, Any]:
    sft_by_id = {record["id"]: record for record in sft_records}
    counts = Counter()
    improved = []
    regressed = []
    both_wrong = []
    both_correct = []

    for grpo_record in grpo_records:
        sft_record = sft_by_id.get(grpo_record["id"])
        if sft_record is None:
            continue
        sft_correct = bool(sft_record.get("is_correct"))
        grpo_correct = bool(grpo_record.get("is_correct"))
        if sft_correct and grpo_correct:
            counts["sft_correct_grpo_correct"] += 1
            both_correct.append(build_example(sft_record, grpo_record, "both_correct"))
        elif not sft_correct and grpo_correct:
            counts["sft_wrong_grpo_correct"] += 1
            improved.append(build_example(sft_record, grpo_record, "grpo_improved"))
        elif sft_correct and not grpo_correct:
            counts["sft_correct_grpo_wrong"] += 1
            regressed.append(build_example(sft_record, grpo_record, "grpo_regressed"))
        else:
            counts["both_wrong"] += 1
            both_wrong.append(build_example(sft_record, grpo_record, "both_wrong"))

    total = sum(counts.values())
    net_gain = counts["sft_wrong_grpo_correct"] - counts["sft_correct_grpo_wrong"]
    sft_accuracy = safe_divide(
        counts["sft_correct_grpo_correct"] + counts["sft_correct_grpo_wrong"],
        total,
    )
    grpo_accuracy = safe_divide(
        counts["sft_correct_grpo_correct"] + counts["sft_wrong_grpo_correct"],
        total,
    )

    return {
        "total_compared": total,
        "sft_correct_grpo_correct": counts["sft_correct_grpo_correct"],
        "sft_wrong_grpo_correct": counts["sft_wrong_grpo_correct"],
        "sft_correct_grpo_wrong": counts["sft_correct_grpo_wrong"],
        "both_wrong": counts["both_wrong"],
        "net_gain_count": net_gain,
        "net_gain_accuracy_points": grpo_accuracy - sft_accuracy,
        "sft_accuracy": sft_accuracy,
        "grpo_accuracy": grpo_accuracy,
        "output_shift": analyze_output_shift(sft_records, grpo_records),
        "improved_pred_answer_categories": Counter(
            example["grpo_pred_answer_type"] for example in improved
        ),
        "regressed_pred_answer_categories": Counter(
            example["grpo_pred_answer_type"] for example in regressed
        ),
        "examples": {
            "grpo_improved": improved[:max_examples],
            "grpo_regressed": regressed[:max_examples],
            "both_wrong": both_wrong[:max_examples],
        },
    }


def analyze_output_shift(
    sft_records: list[dict[str, Any]],
    grpo_records: list[dict[str, Any]],
) -> dict[str, Any]:
    sft_by_id = {record["id"]: record for record in sft_records}
    paired = [(sft_by_id[record["id"]], record) for record in grpo_records if record["id"] in sft_by_id]
    if not paired:
        return {}

    format_changes = Counter()
    char_deltas = []
    for sft_record, grpo_record in paired:
        sft_format = bool(sft_record.get("has_answer_tag"))
        grpo_format = bool(grpo_record.get("has_answer_tag"))
        if sft_format and grpo_format:
            format_changes["format_preserved"] += 1
        elif not sft_format and grpo_format:
            format_changes["format_fixed"] += 1
        elif sft_format and not grpo_format:
            format_changes["format_regressed"] += 1
        else:
            format_changes["format_missing_both"] += 1
        char_deltas.append(
            int(grpo_record.get("output_chars", 0) or 0) - int(sft_record.get("output_chars", 0) or 0)
        )

    return {
        "format_changes": dict(format_changes),
        "avg_grpo_minus_sft_output_chars": mean(char_deltas),
        "median_grpo_minus_sft_output_chars": median(char_deltas),
        "shorter_count": sum(delta < 0 for delta in char_deltas),
        "longer_count": sum(delta > 0 for delta in char_deltas),
    }


def analyze_mining_rollouts(
    mining_rollouts: list[dict[str, Any]],
    mining_summary: dict[str, Any],
) -> dict[str, Any]:
    correct_rates = [float(row["group_correct_rate"]) for row in mining_rollouts]
    reward_stds = [float(row["group_reward_std"]) for row in mining_rollouts]
    group_counts = Counter()
    for rate in correct_rates:
        if rate == 1.0:
            group_counts["all_correct"] += 1
        elif rate == 0.0:
            group_counts["all_wrong"] += 1
        else:
            group_counts["mixed"] += 1

    return {
        "summary_file": mining_summary,
        "total_rollout_groups": len(mining_rollouts),
        "group_correct_rate_distribution": {
            "exact_counts": dict(sorted(Counter(correct_rates).items())),
            "bins": bin_values(correct_rates, [0.0, 0.25, 0.5, 0.75, 1.0]),
            "mean": mean(correct_rates),
            "median": median(correct_rates),
        },
        "group_reward_std_distribution": {
            "bins": bin_values(reward_stds, [0.0, 0.05, 0.25, 0.5, 1.0]),
            "mean": mean(reward_stds),
            "median": median(reward_stds),
            "positive_count": sum(value > 0 for value in reward_stds),
        },
        "group_type_counts": dict(group_counts),
        "useful_signal_estimate": {
            "mixed_group_count": group_counts["mixed"],
            "positive_reward_std_count": sum(value > 0 for value in reward_stds),
            "mixed_group_rate": safe_divide(group_counts["mixed"], len(mining_rollouts)),
            "positive_reward_std_rate": safe_divide(sum(value > 0 for value in reward_stds), len(mining_rollouts)),
        },
    }


def build_diagnosis(
    comparison: dict[str, Any],
    mining_analysis: dict[str, Any],
    sft_summary: dict[str, Any],
    grpo_hard_summary: dict[str, Any],
) -> dict[str, Any]:
    net_gain_pp = comparison["net_gain_accuracy_points"] * 100
    output_shift = comparison["output_shift"]
    mining_signal_rate = mining_analysis["useful_signal_estimate"]["mixed_group_rate"]
    bottlenecks = [
        "binary_reward_too_coarse",
        "hard_subset_too_small",
        "full_train_hard_mining_not_done_yet",
        "possible_distribution_mismatch",
        "rl_update_too_short_or_too_conservative",
        "reward_does_not_distinguish_near_miss_numeric_answers",
    ]
    return {
        "headline": (
            "GRPO hard pilot improves dev accuracy, but the gain is modest because it fixes some "
            "SFT numeric errors while also introducing regressions, and the current mined subset "
            "covers only the first 200 train samples."
        ),
        "net_gain_points": net_gain_pp,
        "sft_accuracy": sft_summary["accuracy"],
        "grpo_hard_accuracy": grpo_hard_summary["accuracy"],
        "likely_gain_source": {
            "fixing_numeric_answers": comparison["sft_wrong_grpo_correct"],
            "format_preserved": output_shift.get("format_changes", {}).get("format_preserved", 0),
            "avg_output_char_delta": output_shift.get("avg_grpo_minus_sft_output_chars"),
            "shorter_outputs": output_shift.get("shorter_count"),
            "longer_outputs": output_shift.get("longer_count"),
            "regressions": comparison["sft_correct_grpo_wrong"],
        },
        "useful_signal_rate_in_mined_train_smoke": mining_signal_rate,
        "bottlenecks": bottlenecks,
    }


def build_recommendations() -> list[dict[str, str]]:
    return [
        {
            "priority": "1",
            "experiment": "Expand hard mining to 1000 samples, then full train if signal remains dense.",
            "reason": "Current hard subset is only 139 examples from the first 200 train samples.",
        },
        {
            "priority": "2",
            "experiment": "Run reward v2 offline analysis with numeric closeness and near-miss bins.",
            "reason": "Remaining SFT and GRPO errors are mostly numeric_wrong; binary reward gives no gradient among wrong numeric answers.",
        },
        {
            "priority": "3",
            "experiment": "Run GRPO hard pilot for 300 steps on the expanded train-only hard subset.",
            "reason": "The 100-step hard pilot is promising but likely conservative and data-limited.",
        },
        {
            "priority": "4",
            "experiment": "Only after dev-stable gains, run test evaluation once.",
            "reason": "Avoid tuning on test errors and keep test as the final OOD/generalization check.",
        },
    ]


def build_example(sft_record: dict[str, Any], grpo_record: dict[str, Any], category: str) -> dict[str, Any]:
    return {
        "id": grpo_record.get("id"),
        "category": category,
        "question": grpo_record.get("question"),
        "choices": grpo_record.get("choices"),
        "gold_answer": grpo_record.get("gold_answer"),
        "sft_pred_answer": sft_record.get("pred_answer"),
        "grpo_pred_answer": grpo_record.get("pred_answer"),
        "sft_is_correct": sft_record.get("is_correct"),
        "grpo_is_correct": grpo_record.get("is_correct"),
        "sft_output_chars": sft_record.get("output_chars"),
        "grpo_output_chars": grpo_record.get("output_chars"),
        "sft_has_answer_tag": sft_record.get("has_answer_tag"),
        "grpo_has_answer_tag": grpo_record.get("has_answer_tag"),
        "sft_prediction": sft_record.get("prediction"),
        "grpo_prediction": grpo_record.get("prediction"),
        "grpo_pred_answer_type": classify_pred_answer(grpo_record.get("pred_answer")),
    }


def summarize_predictions(records: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    if records is None:
        return None
    total = len(records)
    correct = sum(bool(record.get("is_correct")) for record in records)
    parsed = sum(record.get("pred_answer") is not None for record in records)
    formatted = sum(bool(record.get("has_answer_tag")) for record in records)
    chars = [int(record.get("output_chars", 0) or 0) for record in records]
    return {
        "total": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy": safe_divide(correct, total),
        "parse_rate": safe_divide(parsed, total),
        "format_rate": safe_divide(formatted, total),
        "avg_output_chars": mean(chars),
        "median_output_chars": median(chars),
    }


def classify_pred_answer(value: Any) -> str:
    if value is None:
        return "parse_failed"
    text = str(value).strip()
    if text.upper() in {"A", "B", "C", "D"}:
        return "choice_letter"
    try:
        float(text.replace("%", ""))
        return "numeric"
    except ValueError:
        return "other"


def write_report(path: Path, summary: dict[str, Any]) -> None:
    comparison = summary["sft_vs_grpo_hard"]
    mining = summary["hard_mining"]
    diagnosis = summary["diagnosis"]
    lines = [
        "# GRPO vs SFT Diagnosis",
        "",
        "This report uses existing dev predictions and train-only hard-mining rollouts. It does not load a model, train, or inspect test errors.",
        "",
        "## Headline",
        "",
        diagnosis["headline"],
        "",
        "## Dev Comparison",
        "",
        f"- SFT full accuracy: {summary['sft_full_dev']['accuracy']:.4f}",
        f"- GRPO hard pilot accuracy: {summary['grpo_hard_pilot_dev']['accuracy']:.4f}",
        f"- net gain: {comparison['net_gain_accuracy_points'] * 100:.2f} pp",
        f"- SFT correct / GRPO correct: {comparison['sft_correct_grpo_correct']}",
        f"- SFT wrong / GRPO correct: {comparison['sft_wrong_grpo_correct']}",
        f"- SFT correct / GRPO wrong: {comparison['sft_correct_grpo_wrong']}",
        f"- both wrong: {comparison['both_wrong']}",
        "",
        "## Output Behavior",
        "",
        f"- format changes: {comparison['output_shift']['format_changes']}",
        f"- average GRPO minus SFT output chars: {comparison['output_shift']['avg_grpo_minus_sft_output_chars']:.2f}",
        f"- shorter outputs: {comparison['output_shift']['shorter_count']}",
        f"- longer outputs: {comparison['output_shift']['longer_count']}",
        "",
        "The gains are mainly numeric-answer fixes because SFT already has near-perfect parsing and answer-tag format on dev.",
        "",
        "## Hard Mining Signal",
        "",
        f"- mined groups: {mining['total_rollout_groups']}",
        f"- all-correct groups: {mining['group_type_counts'].get('all_correct', 0)}",
        f"- all-wrong groups: {mining['group_type_counts'].get('all_wrong', 0)}",
        f"- mixed groups: {mining['group_type_counts'].get('mixed', 0)}",
        f"- positive reward std count: {mining['useful_signal_estimate']['positive_reward_std_count']}",
        f"- mixed group rate: {mining['useful_signal_estimate']['mixed_group_rate']:.4f}",
        f"- positive reward std rate: {mining['useful_signal_estimate']['positive_reward_std_rate']:.4f}",
        "",
        "## Likely Bottlenecks",
        "",
    ]
    for bottleneck in diagnosis["bottlenecks"]:
        lines.append(f"- {bottleneck}")

    lines.extend(["", "## Recommended Next Experiments", ""])
    for item in summary["recommendations"]:
        lines.append(f"{item['priority']}. {item['experiment']}  ")
        lines.append(f"   Reason: {item['reason']}")

    append_examples(lines, "GRPO Improved Cases", comparison["examples"]["grpo_improved"])
    append_examples(lines, "GRPO Regressed Cases", comparison["examples"]["grpo_regressed"])
    append_examples(lines, "Both Wrong Cases", comparison["examples"]["both_wrong"])

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def append_examples(lines: list[str], title: str, examples: list[dict[str, Any]]) -> None:
    lines.extend(["", f"## {title}", ""])
    for example in examples:
        lines.extend(
            [
                f"### {example['id']}",
                "",
                f"- gold_answer: `{example['gold_answer']}`",
                f"- SFT pred: `{example['sft_pred_answer']}`",
                f"- GRPO pred: `{example['grpo_pred_answer']}`",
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
                "**GRPO Prediction**",
                "",
                "```text",
                str(example["grpo_prediction"]),
                "```",
                "",
            ]
        )


def bin_values(values: list[float], cutpoints: list[float]) -> dict[str, int]:
    counts = Counter()
    for value in values:
        placed = False
        for low, high in zip(cutpoints, cutpoints[1:], strict=False):
            if low <= value < high:
                counts[f"[{low}, {high})"] += 1
                placed = True
                break
        if not placed:
            if value == cutpoints[-1]:
                counts[f"[{cutpoints[-2]}, {cutpoints[-1]}]"] += 1
            else:
                counts[f">= {cutpoints[-1]}"] += 1
    return dict(counts)


def compact_summary(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "sft_full_dev": summary["sft_full_dev"],
        "grpo_hard_pilot_dev": summary["grpo_hard_pilot_dev"],
        "comparison_counts": {
            key: summary["sft_vs_grpo_hard"][key]
            for key in [
                "sft_correct_grpo_correct",
                "sft_wrong_grpo_correct",
                "sft_correct_grpo_wrong",
                "both_wrong",
                "net_gain_count",
                "net_gain_accuracy_points",
            ]
        },
        "hard_mining_signal": summary["hard_mining"]["useful_signal_estimate"],
        "diagnosis_headline": summary["diagnosis"]["headline"],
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


def read_optional_jsonl(path: Path) -> list[dict[str, Any]] | None:
    return read_jsonl(path) if path.exists() else None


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


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    middle = len(sorted_values) // 2
    if len(sorted_values) % 2:
        return sorted_values[middle]
    return (sorted_values[middle - 1] + sorted_values[middle]) / 2


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
