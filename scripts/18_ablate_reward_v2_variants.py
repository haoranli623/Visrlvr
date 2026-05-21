#!/usr/bin/env python
"""Offline ablation for conservative reward v2 numeric-closeness variants."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.rewards import format_reward, length_penalty, numeric_closeness_reward, total_reward
from src.verifier import _to_float as verifier_to_float
from src.verifier import extract_final_answer, verify_answer


DEFAULT_ROLLOUTS = ROOT_DIR / "outputs" / "grpo_hard_mining_train1000_rollouts_merged.jsonl"
DEFAULT_SUMMARY = ROOT_DIR / "outputs" / "reward_v2_ablation_summary.json"
DEFAULT_REPORT = ROOT_DIR / "outputs" / "reward_v2_ablation_report.md"
RISKY_CATEGORIES = {"half_double_error", "complement_angle_error", "option_confusion"}


@dataclass(frozen=True)
class Variant:
    name: str
    max_closeness: float
    strict: bool = False
    strict_relative_only: bool = False
    gate_half_double: bool = False
    gate_complement: bool = False
    gate_option_confusion: bool = False
    option_confusion_rel_allowance: float | None = None
    use_current_v2: bool = False


VARIANTS = [
    Variant("v2_original", max_closeness=0.2, use_current_v2=True),
    Variant("v2_lowmax", max_closeness=0.1),
    Variant("v2_strict", max_closeness=0.1, strict=True),
    Variant("v2_gated", max_closeness=0.1, gate_half_double=True, gate_complement=True),
    Variant(
        "v2_strict_gated",
        max_closeness=0.1,
        strict=True,
        strict_relative_only=True,
        gate_half_double=True,
        gate_complement=True,
        gate_option_confusion=True,
        option_confusion_rel_allowance=0.02,
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, default=DEFAULT_ROLLOUTS)
    parser.add_argument("--output_summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--output_report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--max_examples", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rollouts = read_jsonl(resolve_path(args.rollouts))
    analyzed_groups = analyze_rollouts(rollouts)
    variant_summaries = {
        variant.name: summarize_variant(variant, analyzed_groups)
        for variant in VARIANTS
    }
    best_variant = choose_best_variant(variant_summaries)
    examples = collect_best_variant_examples(
        analyzed_groups,
        best_variant=best_variant,
        max_examples=args.max_examples,
    )
    summary = {
        "input_rollout_file": display_path(resolve_path(args.rollouts)),
        "input_rollout_groups": len(rollouts),
        "variants": variant_summaries,
        "recommended_variant": best_variant,
        "recommendation_reason": build_recommendation_reason(variant_summaries, best_variant),
        "best_variant_examples": examples,
    }

    write_json(resolve_path(args.output_summary), summary)
    write_report(resolve_path(args.output_report), summary)

    print(json.dumps(strip_examples(summary), indent=2, ensure_ascii=False))
    print(f"Wrote reward v2 ablation summary to {display_path(resolve_path(args.output_summary))}")
    print(f"Wrote reward v2 ablation report to {display_path(resolve_path(args.output_report))}")
    return 0


def analyze_rollouts(rollouts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = []
    for group in rollouts:
        completions = [item.get("completion", "") for item in group.get("completions", [])]
        gold_answer = str(group.get("gold_answer", ""))
        v1_rewards = total_reward(completions, [gold_answer] * len(completions))
        completion_rows = []
        for completion_index, (completion_item, v1_reward) in enumerate(
            zip(group.get("completions", []), v1_rewards, strict=False)
        ):
            completion = completion_item.get("completion", "")
            verifier_result = verify_answer(completion, gold_answer)
            pred_answer = verifier_result["pred_answer"] or extract_final_answer(completion)
            pred_value = parse_numeric(pred_answer)
            gold_value = parse_numeric(gold_answer)
            category = None
            abs_error = None
            relative_error = None
            if not verifier_result["is_correct"] and pred_value is not None and gold_value is not None:
                abs_error = abs(pred_value - gold_value)
                relative_error = abs_error / max(abs(gold_value), 1.0)
                category = categorize_numeric_error(pred_value, gold_value, group.get("choices"))

            completion_rows.append(
                {
                    "id": group.get("id"),
                    "completion_index": completion_index,
                    "question": group.get("question"),
                    "choices": group.get("choices"),
                    "gold_answer": gold_answer,
                    "pred_answer": pred_answer,
                    "pred_value": pred_value,
                    "gold_value": gold_value,
                    "is_correct": verifier_result["is_correct"],
                    "match_type": verifier_result["match_type"],
                    "format_reward": format_reward([completion])[0],
                    "length_penalty": length_penalty([completion])[0],
                    "reward_v1": v1_reward,
                    "category": category,
                    "abs_error": abs_error,
                    "relative_error": relative_error,
                    "completion": completion,
                }
            )
        groups.append(
            {
                "id": group.get("id"),
                "original_index": group.get("original_index"),
                "completions": completion_rows,
                "reward_v1": v1_rewards,
            }
        )
    return groups


def summarize_variant(variant: Variant, groups: list[dict[str, Any]]) -> dict[str, Any]:
    group_reward_stds = []
    group_reward_means = []
    all_rewards = []
    zero_std_group_count = 0
    groups_increase_std_vs_v1 = 0
    groups_wrong_answer_separation = 0
    incorrect_numeric_with_closeness = 0
    risky_structural_count = 0
    category_counts = defaultdict(int)

    for group in groups:
        variant_rewards = []
        wrong_v1_rewards = []
        wrong_variant_rewards = []
        wrong_numeric_closeness = []
        for row in group["completions"]:
            closeness = variant_closeness_reward(row, variant)
            reward = (
                (1.0 if row["is_correct"] else 0.0)
                + row["format_reward"]
                + row["length_penalty"]
                + closeness
            )
            variant_rewards.append(reward)
            all_rewards.append(reward)

            if not row["is_correct"]:
                wrong_v1_rewards.append(row["reward_v1"])
                wrong_variant_rewards.append(reward)
            if is_incorrect_numeric(row) and closeness > 0:
                incorrect_numeric_with_closeness += 1
                category_counts[row["category"]] += 1
                if row["category"] in RISKY_CATEGORIES:
                    risky_structural_count += 1
                wrong_numeric_closeness.append(closeness)

        std = population_std(variant_rewards)
        group_reward_stds.append(std)
        group_reward_means.append(mean(variant_rewards))
        if std == 0:
            zero_std_group_count += 1
        if std > population_std(group["reward_v1"]) + 1e-12:
            groups_increase_std_vs_v1 += 1
        if wrong_numeric_closeness and population_std(wrong_variant_rewards) > population_std(wrong_v1_rewards):
            groups_wrong_answer_separation += 1

    risky_rate = (
        risky_structural_count / incorrect_numeric_with_closeness
        if incorrect_numeric_with_closeness
        else 0.0
    )
    return {
        "avg_group_reward_std": mean(group_reward_stds),
        "zero_std_group_count": zero_std_group_count,
        "avg_reward": mean(all_rewards),
        "groups_where_variant_increases_std_vs_v1": groups_increase_std_vs_v1,
        "groups_where_variant_creates_wrong_answer_separation": groups_wrong_answer_separation,
        "incorrect_numeric_with_closeness_count": incorrect_numeric_with_closeness,
        "risky_structural_count": risky_structural_count,
        "risky_rate": risky_rate,
        "near_miss_small_error_count": category_counts["near_miss_small_error"],
        "half_double_error_count": category_counts["half_double_error"],
        "complement_angle_error_count": category_counts["complement_angle_error"],
        "option_confusion_count": category_counts["option_confusion"],
        "numeric_other_count": category_counts["numeric_other"],
    }


def variant_closeness_reward(row: dict[str, Any], variant: Variant) -> float:
    if row["is_correct"] or not is_incorrect_numeric(row):
        return 0.0
    if variant.use_current_v2:
        return numeric_closeness_reward(row["pred_answer"], row["gold_answer"])

    relative_error = row["relative_error"]
    abs_error = row["abs_error"]
    if relative_error is None or abs_error is None:
        return 0.0

    category = row["category"]
    if variant.gate_half_double and category == "half_double_error":
        return 0.0
    if variant.gate_complement and category == "complement_angle_error":
        return 0.0
    if variant.gate_option_confusion and category == "option_confusion":
        if variant.option_confusion_rel_allowance is None:
            return 0.0
        if relative_error > variant.option_confusion_rel_allowance:
            return 0.0

    if variant.strict:
        if variant.strict_relative_only:
            if relative_error > 0.05:
                return 0.0
        elif relative_error > 0.05 and abs_error > 1e-3:
            return 0.0

    normalized_error = min(abs_error / 10.0, relative_error)
    score = variant.max_closeness * max(0.0, 1.0 - normalized_error / 0.25)
    return min(variant.max_closeness, max(0.0, score))


def choose_best_variant(variant_summaries: dict[str, dict[str, Any]]) -> str:
    scored = []
    baseline_zero_std = variant_summaries["v2_original"]["zero_std_group_count"]
    for name, stats in variant_summaries.items():
        if name == "v2_original":
            continue
        zero_std_gain = baseline_zero_std - stats["zero_std_group_count"]
        separation = stats["groups_where_variant_creates_wrong_answer_separation"]
        risky = stats["risky_structural_count"]
        option_confusion = stats["option_confusion_count"]
        signal = stats["incorrect_numeric_with_closeness_count"]
        score = (
            zero_std_gain * 1.0
            + separation * 0.25
            + signal * 0.05
            - risky * 0.8
            - option_confusion * 0.4
        )
        scored.append((score, name))
    scored.sort(reverse=True)
    return scored[0][1]


def build_recommendation_reason(
    variant_summaries: dict[str, dict[str, Any]],
    best_variant: str,
) -> str:
    stats = variant_summaries[best_variant]
    original = variant_summaries["v2_original"]
    return (
        f"{best_variant} keeps {stats['groups_where_variant_creates_wrong_answer_separation']} "
        "wrong-answer separation groups while reducing risky structural rewards from "
        f"{original['risky_structural_count']} to {stats['risky_structural_count']} and "
        f"option-confusion rewards from {original['option_confusion_count']} to "
        f"{stats['option_confusion_count']}."
    )


def collect_best_variant_examples(
    groups: list[dict[str, Any]],
    best_variant: str,
    max_examples: int,
) -> dict[str, list[dict[str, Any]]]:
    variant = next(item for item in VARIANTS if item.name == best_variant)
    examples = {
        "safe_near_miss_examples": [],
        "risky_examples_now_gated_out": [],
        "remaining_risky_examples": [],
    }
    for group in groups:
        for row in group["completions"]:
            if not is_incorrect_numeric(row):
                continue
            original_closeness = variant_closeness_reward(row, VARIANTS[0])
            best_closeness = variant_closeness_reward(row, variant)
            example = make_example(row, original_closeness, best_closeness)

            if (
                row["category"] == "near_miss_small_error"
                and best_closeness > 0
                and len(examples["safe_near_miss_examples"]) < max_examples
            ):
                examples["safe_near_miss_examples"].append(example)
            elif (
                row["category"] in RISKY_CATEGORIES
                and original_closeness > 0
                and best_closeness == 0
                and len(examples["risky_examples_now_gated_out"]) < max_examples
            ):
                examples["risky_examples_now_gated_out"].append(example)
            elif (
                row["category"] in RISKY_CATEGORIES
                and best_closeness > 0
                and len(examples["remaining_risky_examples"]) < max_examples
            ):
                examples["remaining_risky_examples"].append(example)
    return examples


def make_example(row: dict[str, Any], original_closeness: float, best_closeness: float) -> dict[str, Any]:
    return {
        "id": row["id"],
        "completion_index": row["completion_index"],
        "category": row["category"],
        "question": row["question"],
        "choices": row["choices"],
        "gold_answer": row["gold_answer"],
        "pred_answer": row["pred_answer"],
        "abs_error": row["abs_error"],
        "relative_error": row["relative_error"],
        "original_closeness_reward": original_closeness,
        "best_variant_closeness_reward": best_closeness,
        "completion": row["completion"],
    }


def categorize_numeric_error(pred_value: float, gold_value: float, choices: list[str] | None) -> str:
    if close(pred_value, gold_value / 2.0) or close(pred_value, gold_value * 2.0):
        return "half_double_error"
    if close(pred_value, 180.0 - gold_value):
        return "complement_angle_error"
    if is_option_confusion(pred_value, gold_value, choices):
        return "option_confusion"

    abs_error = abs(pred_value - gold_value)
    relative_error = abs_error / max(abs(gold_value), 1.0)
    if relative_error <= 0.05 or abs_error <= 2.0:
        return "near_miss_small_error"
    return "numeric_other"


def is_incorrect_numeric(row: dict[str, Any]) -> bool:
    return (
        not row["is_correct"]
        and row["pred_value"] is not None
        and row["gold_value"] is not None
        and row["category"] is not None
    )


def is_option_confusion(pred_value: float, gold_value: float, choices: list[str] | None) -> bool:
    if not choices:
        return False
    choice_values = [value for value in (parse_numeric(choice) for choice in choices) if value is not None]
    return any(close(pred_value, value) for value in choice_values) and not close(pred_value, gold_value)


def parse_numeric(value: Any) -> float | None:
    if value is None:
        return None
    parsed = verifier_to_float(str(value))
    if parsed is not None:
        return parsed
    text = re.sub(r"[^\d.\-+eE]", "", str(value))
    try:
        return float(text)
    except ValueError:
        return None


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Reward V2 Variant Ablation",
        "",
        "This report uses train-only hard-mining rollouts. It does not train, change the GRPO reward, or inspect dev/test errors.",
        "",
        "## Recommendation",
        "",
        f"- recommended_variant: `{summary['recommended_variant']}`",
        f"- reason: {summary['recommendation_reason']}",
        "",
        "## Variant Summary",
        "",
        "| variant | avg_std | zero_std | avg_reward | std_up_vs_v1 | wrong_sep | closeness_count | risky_count | risky_rate | near_miss | half_double | complement | option_confusion |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, stats in summary["variants"].items():
        lines.append(
            f"| {name} | {stats['avg_group_reward_std']:.4f} | "
            f"{stats['zero_std_group_count']} | {stats['avg_reward']:.4f} | "
            f"{stats['groups_where_variant_increases_std_vs_v1']} | "
            f"{stats['groups_where_variant_creates_wrong_answer_separation']} | "
            f"{stats['incorrect_numeric_with_closeness_count']} | "
            f"{stats['risky_structural_count']} | {stats['risky_rate']:.4f} | "
            f"{stats['near_miss_small_error_count']} | {stats['half_double_error_count']} | "
            f"{stats['complement_angle_error_count']} | {stats['option_confusion_count']} |"
        )

    lines.extend(
        [
            "",
            "## Best Variant Examples",
            "",
            "### Safe Near-Miss Examples",
            "",
        ]
    )
    append_examples(lines, summary["best_variant_examples"]["safe_near_miss_examples"])
    lines.extend(["", "### Risky Examples Now Gated Out", ""])
    append_examples(lines, summary["best_variant_examples"]["risky_examples_now_gated_out"])
    lines.extend(["", "### Remaining Risky Examples", ""])
    append_examples(lines, summary["best_variant_examples"]["remaining_risky_examples"])

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def append_examples(lines: list[str], examples: list[dict[str, Any]]) -> None:
    if not examples:
        lines.append("_None found._")
        return
    for example in examples:
        lines.extend(
            [
                f"#### {example['id']} completion {example['completion_index']}",
                "",
                f"- category: `{example['category']}`",
                f"- gold_answer: `{example['gold_answer']}`",
                f"- pred_answer: `{example['pred_answer']}`",
                f"- abs_error: {example['abs_error']:.4f}",
                f"- relative_error: {example['relative_error']:.4f}",
                f"- original_closeness_reward: {example['original_closeness_reward']:.4f}",
                f"- best_variant_closeness_reward: {example['best_variant_closeness_reward']:.4f}",
                f"- choices: {example['choices']}",
                "",
                "**Question**",
                "",
                str(example["question"]),
                "",
                "**Completion**",
                "",
                "```text",
                str(example["completion"]),
                "```",
                "",
            ]
        )


def strip_examples(summary: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in summary.items() if key != "best_variant_examples"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing rollout JSONL file: {path}")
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


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def close(left: float, right: float, abs_tol: float = 1e-3, rel_tol: float = 1e-3) -> bool:
    return math.isclose(left, right, abs_tol=abs_tol, rel_tol=rel_tol)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def population_std(values: list[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
