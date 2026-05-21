#!/usr/bin/env python
"""Diagnose risks in reward v2 numeric closeness on train-only rollouts."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.rewards import total_reward, total_reward_v2
from src.verifier import _to_float as verifier_to_float


DEFAULT_ROLLOUTS = ROOT_DIR / "outputs" / "grpo_hard_mining_train1000_rollouts_merged.jsonl"
RISKY_CATEGORIES = {"half_double_error", "complement_angle_error", "option_confusion"}
NONTRIVIAL_CLOSENESS = 0.05


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, default=DEFAULT_ROLLOUTS)
    parser.add_argument(
        "--output_summary",
        type=Path,
        default=ROOT_DIR / "outputs" / "reward_v2_risk_summary.json",
    )
    parser.add_argument(
        "--output_examples",
        type=Path,
        default=ROOT_DIR / "outputs" / "reward_v2_risk_examples.md",
    )
    parser.add_argument("--max_examples_per_category", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rollouts = read_jsonl(resolve_path(args.rollouts))
    risk_rows = collect_risk_rows(rollouts)
    summary = build_summary(risk_rows, rollouts, max_examples=args.max_examples_per_category)

    write_json(resolve_path(args.output_summary), summary)
    write_examples_markdown(resolve_path(args.output_examples), summary)

    print(json.dumps(strip_examples(summary), indent=2, ensure_ascii=False))
    print(f"Wrote reward v2 risk summary to {display_path(resolve_path(args.output_summary))}")
    print(f"Wrote reward v2 risk examples to {display_path(resolve_path(args.output_examples))}")
    return 0


def collect_risk_rows(rollouts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for group in rollouts:
        completions = [item.get("completion", "") for item in group.get("completions", [])]
        gold_answer = str(group.get("gold_answer", ""))
        reward_v1 = total_reward(completions, [gold_answer] * len(completions))
        for completion_index, (completion_item, v1_score) in enumerate(
            zip(group.get("completions", []), reward_v1, strict=False)
        ):
            completion_text = completion_item.get("completion", "")
            v2 = total_reward_v2(completion_text, gold_answer)
            closeness = float(v2["numeric_closeness_reward"])
            if v2["is_correct"] or closeness <= 0:
                continue

            pred_value = parse_numeric(v2["pred_answer"])
            gold_value = parse_numeric(gold_answer)
            if pred_value is None or gold_value is None:
                continue

            category = categorize_risk(
                pred_value=pred_value,
                gold_value=gold_value,
                choices=group.get("choices"),
            )
            rows.append(
                {
                    "id": group.get("id"),
                    "completion_index": completion_index,
                    "category": category,
                    "is_risky_category": category in RISKY_CATEGORIES,
                    "nontrivial_closeness": closeness >= NONTRIVIAL_CLOSENESS,
                    "question": group.get("question"),
                    "choices": group.get("choices"),
                    "gold_answer": gold_answer,
                    "pred_answer": v2["pred_answer"],
                    "pred_value": pred_value,
                    "gold_value": gold_value,
                    "abs_error": abs(pred_value - gold_value),
                    "relative_error": abs(pred_value - gold_value) / max(abs(gold_value), 1.0),
                    "reward_v1": v1_score,
                    "reward_v2": v2["reward"],
                    "numeric_closeness_reward": closeness,
                    "format_reward": v2["format_reward"],
                    "length_penalty": v2["length_penalty"],
                    "completion": completion_text,
                }
            )
    return rows


def categorize_risk(pred_value: float, gold_value: float, choices: list[str] | None) -> str:
    if close(pred_value, gold_value / 2.0) or close(pred_value, gold_value * 2.0):
        return "half_double_error"
    if close(pred_value, 180.0 - gold_value):
        return "complement_angle_error"
    if is_option_confusion(pred_value, gold_value, choices):
        return "option_confusion"

    relative_error = abs(pred_value - gold_value) / max(abs(gold_value), 1.0)
    absolute_error = abs(pred_value - gold_value)
    if relative_error <= 0.05 or absolute_error <= 2.0:
        return "near_miss_small_error"
    return "numeric_other"


def build_summary(
    risk_rows: list[dict[str, Any]],
    rollouts: list[dict[str, Any]],
    max_examples: int,
) -> dict[str, Any]:
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in risk_rows:
        by_category[row["category"]].append(row)

    categories = {}
    for category in [
        "near_miss_small_error",
        "half_double_error",
        "complement_angle_error",
        "option_confusion",
        "numeric_other",
    ]:
        rows = by_category.get(category, [])
        categories[category] = {
            "count": len(rows),
            "avg_closeness_reward": mean([row["numeric_closeness_reward"] for row in rows]),
            "max_closeness_reward": max([row["numeric_closeness_reward"] for row in rows], default=0.0),
            "examples": rows[:max_examples],
        }

    risky_rows = [
        row
        for row in risk_rows
        if row["is_risky_category"] and row["nontrivial_closeness"]
    ]
    return {
        "input_rollout_groups": len(rollouts),
        "incorrect_numeric_with_closeness_count": len(risk_rows),
        "nontrivial_closeness_threshold": NONTRIVIAL_CLOSENESS,
        "risky_nontrivial_count": len(risky_rows),
        "risky_nontrivial_rate_among_closeness": len(risky_rows) / len(risk_rows) if risk_rows else 0.0,
        "categories": categories,
        "recommendations": build_recommendations(categories, risky_rows),
        "risky_nontrivial_examples": risky_rows[:max_examples],
    }


def build_recommendations(
    categories: dict[str, dict[str, Any]],
    risky_rows: list[dict[str, Any]],
) -> list[dict[str, str]]:
    risky_count = len(risky_rows)
    near_miss_count = categories["near_miss_small_error"]["count"]
    numeric_other_count = categories["numeric_other"]["count"]
    return [
        {
            "option": "keep_v2_as_is",
            "recommendation": "Not recommended yet.",
            "reason": (
                f"Reward v2 gives nontrivial closeness to {risky_count} structural-risk cases "
                "before any gating."
            ),
        },
        {
            "option": "lower_max_closeness_from_0.2_to_0.1",
            "recommendation": "Reasonable conservative next test.",
            "reason": "It preserves near-miss signal while reducing the chance that wrong branches compete with correct answers.",
        },
        {
            "option": "only_reward_very_small_relative_error",
            "recommendation": "Recommended for the next offline ablation.",
            "reason": (
                f"Clear small near-misses exist ({near_miss_count}), while broader numeric_other cases "
                f"({numeric_other_count}) may be less trustworthy."
            ),
        },
        {
            "option": "gate_out_half_double_complement_errors",
            "recommendation": "Recommended before training with v2.",
            "reason": "Half/double and complement mistakes are known GeoQA failure modes and should not receive closeness credit.",
        },
    ]


def write_examples_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Reward V2 Risk Diagnosis",
        "",
        "This report analyzes train-only hard-mining rollouts. It does not train, modify GRPO training, or inspect dev/test errors.",
        "",
        "## Summary",
        "",
        f"- input_rollout_groups: {summary['input_rollout_groups']}",
        f"- incorrect_numeric_with_closeness_count: {summary['incorrect_numeric_with_closeness_count']}",
        f"- risky_nontrivial_count: {summary['risky_nontrivial_count']}",
        f"- risky_nontrivial_rate_among_closeness: {summary['risky_nontrivial_rate_among_closeness']:.4f}",
        "",
        "## Category Counts",
        "",
    ]
    for category, stats in summary["categories"].items():
        lines.append(
            f"- {category}: count={stats['count']}, "
            f"avg={stats['avg_closeness_reward']:.4f}, max={stats['max_closeness_reward']:.4f}"
        )

    lines.extend(["", "## Recommendations", ""])
    for item in summary["recommendations"]:
        lines.append(f"- {item['option']}: {item['recommendation']}  ")
        lines.append(f"  Reason: {item['reason']}")

    for category, stats in summary["categories"].items():
        lines.extend(["", f"## {category}", ""])
        for example in stats["examples"]:
            append_example(lines, example)

    lines.extend(["", "## Risky Nontrivial Structural Cases", ""])
    for example in summary["risky_nontrivial_examples"]:
        append_example(lines, example)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def append_example(lines: list[str], example: dict[str, Any]) -> None:
    lines.extend(
        [
            f"### {example['id']} completion {example['completion_index']}",
            "",
            f"- category: `{example['category']}`",
            f"- gold_answer: `{example['gold_answer']}`",
            f"- pred_answer: `{example['pred_answer']}`",
            f"- abs_error: {example['abs_error']:.4f}",
            f"- relative_error: {example['relative_error']:.4f}",
            f"- numeric_closeness_reward: {example['numeric_closeness_reward']:.4f}",
            f"- reward_v1: {example['reward_v1']:.4f}",
            f"- reward_v2: {example['reward_v2']:.4f}",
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
    stripped_categories = {}
    for category, stats in summary["categories"].items():
        stripped_categories[category] = {
            key: value for key, value in stats.items() if key != "examples"
        }
    return {
        key: value
        for key, value in summary.items()
        if key not in {"categories", "risky_nontrivial_examples"}
    } | {"categories": stripped_categories}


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


def close(left: float, right: float, abs_tol: float = 1e-3, rel_tol: float = 1e-3) -> bool:
    return math.isclose(left, right, abs_tol=abs_tol, rel_tol=rel_tol)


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


def mean(values: list[float]) -> float:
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
