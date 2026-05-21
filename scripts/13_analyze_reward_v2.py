#!/usr/bin/env python
"""Offline analysis for reward v2 on GRPO hard-mining rollouts."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.rewards import total_reward, total_reward_v2


DEFAULT_ROLLOUTS = ROOT_DIR / "outputs" / "grpo_hard_mining_train1000_rollouts_merged.jsonl"
DEFAULT_OPTIONAL_ROLLOUTS = ROOT_DIR / "outputs" / "grpo_hard_mining_train_rollouts.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, default=DEFAULT_ROLLOUTS)
    parser.add_argument("--optional_rollouts", type=Path, default=DEFAULT_OPTIONAL_ROLLOUTS)
    parser.add_argument(
        "--output_summary",
        type=Path,
        default=ROOT_DIR / "outputs" / "reward_v2_analysis_summary.json",
    )
    parser.add_argument(
        "--output_examples",
        type=Path,
        default=ROOT_DIR / "outputs" / "reward_v2_analysis_examples.md",
    )
    parser.add_argument("--max_examples", type=int, default=12)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    primary_rollouts = read_jsonl(resolve_path(args.rollouts))
    optional_rollouts = read_jsonl(resolve_path(args.optional_rollouts)) if resolve_path(args.optional_rollouts).exists() else None

    primary_analysis = analyze_rollout_file(
        records=primary_rollouts,
        label="train1000",
        max_examples=args.max_examples,
    )
    optional_analysis = (
        analyze_rollout_file(records=optional_rollouts, label="train200", max_examples=args.max_examples)
        if optional_rollouts is not None
        else None
    )

    summary = {
        "inputs": {
            "rollouts": display_path(resolve_path(args.rollouts)),
            "optional_rollouts": display_path(resolve_path(args.optional_rollouts))
            if optional_rollouts is not None
            else None,
        },
        "primary": strip_examples(primary_analysis),
        "optional": strip_examples(optional_analysis) if optional_analysis else None,
        "interpretation": build_interpretation(primary_analysis),
    }

    write_json(resolve_path(args.output_summary), summary)
    write_examples_markdown(resolve_path(args.output_examples), primary_analysis, optional_analysis)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote reward v2 summary to {display_path(resolve_path(args.output_summary))}")
    print(f"Wrote reward v2 examples to {display_path(resolve_path(args.output_examples))}")
    return 0


def analyze_rollout_file(
    records: list[dict[str, Any]],
    label: str,
    max_examples: int,
) -> dict[str, Any]:
    group_rows = []
    near_miss_examples = []
    wrong_separation_examples = []

    for record in records:
        group = analyze_group(record)
        group_rows.append(group)
        if group["v2_increases_std"]:
            wrong_separation_examples.append(group)
        if group["wrong_answer_v2_separation"]:
            near_miss_examples.append(group)

    std_v1 = [row["group_reward_std_v1"] for row in group_rows]
    std_v2 = [row["group_reward_std_v2"] for row in group_rows]
    mean_v1 = [row["group_reward_mean_v1"] for row in group_rows]
    mean_v2 = [row["group_reward_mean_v2"] for row in group_rows]

    return {
        "label": label,
        "total_groups": len(group_rows),
        "avg_group_reward_std_v1": mean(std_v1),
        "avg_group_reward_std_v2": mean(std_v2),
        "zero_std_group_count_v1": sum(row["zero_std_v1"] for row in group_rows),
        "zero_std_group_count_v2": sum(row["zero_std_v2"] for row in group_rows),
        "avg_reward_v1": mean(mean_v1),
        "avg_reward_v2": mean(mean_v2),
        "groups_where_v2_increases_std": sum(row["v2_increases_std"] for row in group_rows),
        "groups_where_v2_decreases_std": sum(row["group_reward_std_v2"] < row["group_reward_std_v1"] for row in group_rows),
        "groups_where_v2_creates_wrong_answer_separation": sum(
            row["wrong_answer_v2_separation"] for row in group_rows
        ),
        "wrong_answer_near_miss_completion_count": sum(
            completion["numeric_closeness_reward"] > 0
            for row in group_rows
            for completion in row["completion_scores"]
            if not completion["is_correct"]
        ),
        "examples_v2_increases_std": format_group_examples(
            wrong_separation_examples,
            max_examples=max_examples,
        ),
        "examples_wrong_answer_near_miss_separation": format_group_examples(
            near_miss_examples,
            max_examples=max_examples,
        ),
    }


def analyze_group(record: dict[str, Any]) -> dict[str, Any]:
    completions = [item.get("completion", "") for item in record.get("completions", [])]
    gold_answer = str(record.get("gold_answer", ""))
    reward_v1 = total_reward(completions, [gold_answer] * len(completions))
    v2_rows = [total_reward_v2(completion, gold_answer) for completion in completions]
    reward_v2 = [row["reward"] for row in v2_rows]

    completion_scores = []
    for item, v1_score, v2_row in zip(record.get("completions", []), reward_v1, v2_rows, strict=True):
        completion_scores.append(
            {
                "completion": item.get("completion", ""),
                "pred_answer": v2_row["pred_answer"],
                "is_correct": v2_row["is_correct"],
                "reward_v1": v1_score,
                "reward_v2": v2_row["reward"],
                "correctness_reward": v2_row["correctness_reward"],
                "format_reward": v2_row["format_reward"],
                "numeric_closeness_reward": v2_row["numeric_closeness_reward"],
                "length_penalty": v2_row["length_penalty"],
            }
        )

    wrong_v1 = [row["reward_v1"] for row in completion_scores if not row["is_correct"]]
    wrong_v2 = [row["reward_v2"] for row in completion_scores if not row["is_correct"]]
    wrong_closeness = [
        row["numeric_closeness_reward"]
        for row in completion_scores
        if not row["is_correct"] and row["numeric_closeness_reward"] > 0
    ]
    return {
        "id": record.get("id"),
        "question": record.get("question"),
        "choices": record.get("choices"),
        "gold_answer": gold_answer,
        "reward_v1": reward_v1,
        "reward_v2": reward_v2,
        "group_reward_std_v1": population_std(reward_v1),
        "group_reward_std_v2": population_std(reward_v2),
        "group_reward_mean_v1": mean(reward_v1),
        "group_reward_mean_v2": mean(reward_v2),
        "zero_std_v1": population_std(reward_v1) == 0.0,
        "zero_std_v2": population_std(reward_v2) == 0.0,
        "v2_increases_std": population_std(reward_v2) > population_std(reward_v1),
        "wrong_answer_v2_separation": bool(wrong_closeness)
        and population_std(wrong_v2) > population_std(wrong_v1),
        "completion_scores": completion_scores,
    }


def format_group_examples(group_rows: list[dict[str, Any]], max_examples: int) -> list[dict[str, Any]]:
    examples = []
    for row in group_rows[:max_examples]:
        wrong_near_misses = [
            completion
            for completion in row["completion_scores"]
            if not completion["is_correct"] and completion["numeric_closeness_reward"] > 0
        ]
        examples.append(
            {
                "id": row["id"],
                "question": row["question"],
                "choices": row["choices"],
                "gold_answer": row["gold_answer"],
                "group_reward_std_v1": row["group_reward_std_v1"],
                "group_reward_std_v2": row["group_reward_std_v2"],
                "reward_v1": row["reward_v1"],
                "reward_v2": row["reward_v2"],
                "wrong_near_misses": wrong_near_misses,
                "completion_scores": row["completion_scores"],
            }
        )
    return examples


def write_examples_markdown(
    path: Path,
    primary: dict[str, Any],
    optional: dict[str, Any] | None,
) -> None:
    lines = [
        "# Reward V2 Offline Analysis Examples",
        "",
        "This analysis recomputes rewards on train-only hard-mining rollouts. It does not train, load a model, or inspect test errors.",
        "",
        "## Summary",
        "",
    ]
    append_summary_lines(lines, primary)
    if optional is not None:
        lines.extend(["", "## Optional 200-Sample Rollouts", ""])
        append_summary_lines(lines, optional)

    lines.extend(["", "## Wrong-Answer Near-Miss Separation Examples", ""])
    for example in primary["examples_wrong_answer_near_miss_separation"]:
        append_example(lines, example)

    lines.extend(["", "## Groups Where V2 Increases Std", ""])
    for example in primary["examples_v2_increases_std"]:
        append_example(lines, example)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def append_summary_lines(lines: list[str], analysis: dict[str, Any]) -> None:
    lines.extend(
        [
            f"- label: {analysis['label']}",
            f"- total_groups: {analysis['total_groups']}",
            f"- avg_group_reward_std_v1: {analysis['avg_group_reward_std_v1']:.4f}",
            f"- avg_group_reward_std_v2: {analysis['avg_group_reward_std_v2']:.4f}",
            f"- zero_std_group_count_v1: {analysis['zero_std_group_count_v1']}",
            f"- zero_std_group_count_v2: {analysis['zero_std_group_count_v2']}",
            f"- avg_reward_v1: {analysis['avg_reward_v1']:.4f}",
            f"- avg_reward_v2: {analysis['avg_reward_v2']:.4f}",
            f"- groups_where_v2_increases_std: {analysis['groups_where_v2_increases_std']}",
            f"- groups_where_v2_creates_wrong_answer_separation: {analysis['groups_where_v2_creates_wrong_answer_separation']}",
            f"- wrong_answer_near_miss_completion_count: {analysis['wrong_answer_near_miss_completion_count']}",
        ]
    )


def append_example(lines: list[str], example: dict[str, Any]) -> None:
    lines.extend(
        [
            f"### {example['id']}",
            "",
            f"- gold_answer: `{example['gold_answer']}`",
            f"- group_reward_std_v1: {example['group_reward_std_v1']:.4f}",
            f"- group_reward_std_v2: {example['group_reward_std_v2']:.4f}",
            f"- choices: {example['choices']}",
            "",
            "**Question**",
            "",
            str(example["question"]),
            "",
            "**Completion Scores**",
            "",
        ]
    )
    for index, completion in enumerate(example["completion_scores"], start=1):
        lines.extend(
            [
                f"{index}. pred=`{completion['pred_answer']}`, correct={completion['is_correct']}, "
                f"v1={completion['reward_v1']:.4f}, v2={completion['reward_v2']:.4f}, "
                f"closeness={completion['numeric_closeness_reward']:.4f}",
                "",
                "```text",
                str(completion["completion"]),
                "```",
                "",
            ]
        )


def build_interpretation(primary: dict[str, Any]) -> dict[str, Any]:
    std_delta = primary["avg_group_reward_std_v2"] - primary["avg_group_reward_std_v1"]
    zero_delta = primary["zero_std_group_count_v2"] - primary["zero_std_group_count_v1"]
    separation_count = primary["groups_where_v2_creates_wrong_answer_separation"]
    if std_delta > 0:
        headline = (
            "Reward v2 increases average group reward std and creates wrong-answer near-miss separation. "
            "This suggests stronger GRPO ranking signal, pending training validation."
        )
    elif zero_delta < 0 and separation_count > 0:
        headline = (
            "Reward v2 reduces zero-std groups and separates many wrong numeric near-misses, but average group std "
            "does not increase because partial credit can move near-misses closer to correct answers. This is useful "
            "for reward diagnostics, but should be tested carefully before training."
        )
    else:
        headline = (
            "Reward v2 does not clearly improve group-level reward separation on these rollouts. Revisit the closeness "
            "scale before using it for GRPO."
        )
    return {
        "std_delta_v2_minus_v1": std_delta,
        "zero_std_delta_v2_minus_v1": zero_delta,
        "wrong_answer_separation_groups": separation_count,
        "headline": headline,
    }


def strip_examples(analysis: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in analysis.items()
        if key not in {"examples_v2_increases_std", "examples_wrong_answer_near_miss_separation"}
    }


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


def population_std(values: list[float]) -> float:
    if not values:
        return 0.0
    value_mean = mean(values)
    return math.sqrt(sum((value - value_mean) ** 2 for value in values) / len(values))


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
