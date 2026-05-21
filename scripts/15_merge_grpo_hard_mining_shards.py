#!/usr/bin/env python
"""Merge GRPO hard-mining shards and recompute train-only mining summary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_shards", type=int, required=True)
    parser.add_argument("--rollout_prefix", type=Path, required=True)
    parser.add_argument("--subset_prefix", type=Path, required=True)
    parser.add_argument("--summary_prefix", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")

    rollout_prefix = resolve_path(args.rollout_prefix)
    subset_prefix = resolve_path(args.subset_prefix)
    summary_prefix = resolve_path(args.summary_prefix)

    rollout_records: list[dict[str, Any]] = []
    subset_records: list[dict[str, Any]] = []
    shard_summaries: list[dict[str, Any]] = []

    for shard_id in range(args.num_shards):
        shard_tag = f"shard{shard_id}of{args.num_shards}"
        rollout_path = prefixed_path(rollout_prefix, shard_tag, ".jsonl")
        subset_path = prefixed_path(subset_prefix, shard_tag, ".jsonl")
        summary_path = prefixed_path(summary_prefix, shard_tag, ".json")

        shard_rollouts = read_jsonl(rollout_path)
        shard_subset = read_jsonl(subset_path)
        shard_summary = read_json(summary_path)

        rollout_records.extend(shard_rollouts)
        subset_records.extend(shard_subset)
        shard_summaries.append(shard_summary)
        print(
            f"Read shard {shard_id}/{args.num_shards}: "
            f"{len(shard_rollouts)} rollouts, {len(shard_subset)} hard samples"
        )

    check_duplicate_ids(rollout_records, "rollout")
    check_duplicate_ids(subset_records, "subset")
    rollout_records = sort_rollouts(rollout_records)
    subset_records = sort_subset(subset_records)

    merged_rollout_path = prefixed_path(rollout_prefix, "merged", ".jsonl")
    merged_subset_path = prefixed_path(subset_prefix, "merged", ".jsonl")
    merged_summary_path = prefixed_path(summary_prefix, "merged", ".json")

    write_jsonl(merged_rollout_path, rollout_records)
    write_jsonl(merged_subset_path, subset_records)
    summary = build_merged_summary(rollout_records, subset_records, shard_summaries, args.num_shards)
    write_json(merged_summary_path, summary)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote merged rollouts to {display_path(merged_rollout_path)}")
    print(f"Wrote merged subset to {display_path(merged_subset_path)}")
    print(f"Wrote merged summary to {display_path(merged_summary_path)}")
    return 0


def build_merged_summary(
    rollout_records: list[dict[str, Any]],
    subset_records: list[dict[str, Any]],
    shard_summaries: list[dict[str, Any]],
    num_shards: int,
) -> dict[str, Any]:
    total = len(rollout_records)
    kept = len(subset_records)
    first_summary = shard_summaries[0] if shard_summaries else {}
    return {
        "split": first_summary.get("split", "train"),
        "merged": True,
        "num_shards": num_shards,
        "original_total_samples": max(
            [int(summary.get("original_total_samples", 0) or 0) for summary in shard_summaries]
            or [total]
        ),
        "total_samples": total,
        "kept_samples": kept,
        "keep_rate": kept / total if total else 0.0,
        "num_generations": int(
            first_summary.get("num_generations")
            or (len(rollout_records[0].get("reward_list", [])) if rollout_records else 0)
        ),
        "temperature": float(first_summary.get("temperature", 0.0) or 0.0),
        "avg_group_reward_mean": mean(
            [float(record.get("group_reward_mean", 0.0) or 0.0) for record in rollout_records]
        ),
        "avg_group_reward_std": mean(
            [float(record.get("group_reward_std", 0.0) or 0.0) for record in rollout_records]
        ),
        "avg_group_correct_rate": mean(
            [float(record.get("group_correct_rate", 0.0) or 0.0) for record in rollout_records]
        ),
        "avg_completion_chars": mean(
            [float(record.get("avg_completion_chars", 0.0) or 0.0) for record in rollout_records]
        ),
    }


def prefixed_path(prefix: Path, tag: str, suffix: str) -> Path:
    if prefix.suffix:
        return prefix.with_name(f"{prefix.stem}_{tag}{prefix.suffix}")
    return prefix.with_name(f"{prefix.name}_{tag}{suffix}")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing shard JSONL file: {path}")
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
        raise FileNotFoundError(f"Missing shard summary file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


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


def check_duplicate_ids(records: list[dict[str, Any]], label: str) -> None:
    seen = set()
    duplicates = []
    for record in records:
        record_id = record.get("id")
        if record_id in seen:
            duplicates.append(record_id)
        seen.add(record_id)
    if duplicates:
        raise ValueError(f"Duplicate {label} ids found: {duplicates[:20]}")


def sort_rollouts(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(records, key=lambda record: int(record.get("original_index", 10**12)))


def sort_subset(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        records,
        key=lambda record: int((record.get("metadata") or {}).get("original_index", 10**12)),
    )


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
