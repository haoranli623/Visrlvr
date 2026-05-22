#!/usr/bin/env python
"""Merge zero-shot GeoQA prediction shards and recompute metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.eval_zero_shot import build_predictions_filename


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--prompt_version", choices=["v1", "v2"], required=True)
    parser.add_argument("--num_shards", type=int, required=True)
    parser.add_argument("--adapter_tag", type=str, default=None)
    parser.add_argument(
        "--ablation_mode",
        choices=["normal", "text_only", "image_shuffled"],
        default="normal",
    )
    parser.add_argument("--shuffle_seed", type=int, default=42)
    parser.add_argument("--output_dir", type=Path, default=ROOT_DIR / "outputs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")

    output_dir = resolve_path(args.output_dir)
    records = []
    for shard_id in range(args.num_shards):
        shard_path = output_dir / build_predictions_filename(
            split=args.split,
            prompt_version=args.prompt_version,
            num_shards=args.num_shards,
            shard_id=shard_id,
            output_suffix=args.adapter_tag,
            ablation_mode=args.ablation_mode,
            shuffle_seed=args.shuffle_seed,
        )
        shard_records = read_jsonl(shard_path)
        for record in shard_records:
            record["source_shard_id"] = shard_id
        records.extend(shard_records)
        print(f"Read {len(shard_records)} records from {display_path(shard_path)}")

    check_duplicate_ids(records)
    records = sort_records(records)

    merged_suffix = build_merged_suffix(
        prompt_version=args.prompt_version,
        adapter_tag=args.adapter_tag,
        ablation_mode=args.ablation_mode,
        shuffle_seed=args.shuffle_seed,
    )
    predictions_path = output_dir / (
        f"zero_shot_geoqa_{args.split}_predictions_{merged_suffix}.jsonl"
    )
    metrics_path = output_dir / f"zero_shot_geoqa_metrics_{merged_suffix}.json"

    write_jsonl(predictions_path, records)
    metrics = build_merged_metrics(
        records=records,
        split=args.split,
        prompt_version=args.prompt_version,
        num_shards=args.num_shards,
        adapter_tag=args.adapter_tag,
        ablation_mode=args.ablation_mode,
        shuffle_seed=args.shuffle_seed,
    )
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Wrote merged predictions to {display_path(predictions_path)}")
    print(f"Wrote merged metrics to {display_path(metrics_path)}")
    return 0


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing shard prediction file: {path}")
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


def check_duplicate_ids(records: list[dict[str, Any]]) -> None:
    seen = set()
    duplicates = []
    for record in records:
        record_id = record.get("id")
        if record_id in seen:
            duplicates.append(record_id)
        seen.add(record_id)
    if duplicates:
        raise ValueError(f"Duplicate prediction ids found: {duplicates[:20]}")


def sort_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if records and all(isinstance(record.get("original_index"), int) for record in records):
        return sorted(records, key=lambda record: record["original_index"])
    return sorted(records, key=lambda record: str(record.get("id", "")))


def build_merged_metrics(
    records: list[dict[str, Any]],
    split: str,
    prompt_version: str,
    num_shards: int,
    adapter_tag: str | None,
    ablation_mode: str,
    shuffle_seed: int,
) -> dict[str, Any]:
    total = len(records)
    correct = sum(bool(record.get("is_correct")) for record in records)
    parsed = sum(record.get("pred_answer") is not None for record in records)
    formatted = sum(bool(record.get("has_answer_tag")) for record in records)
    output_chars = sum(int(record.get("output_chars", 0) or 0) for record in records)
    failed = sum(record.get("inference_error") is not None for record in records)

    split_metrics = {
        "split": split,
        "original_split": split,
        "num_shards": num_shards,
        "adapter_tag": adapter_tag,
        "ablation_mode": ablation_mode,
        "shuffle_seed": shuffle_seed if ablation_mode == "image_shuffled" else None,
        "merged": True,
        "total_samples": total,
        "accuracy": safe_divide(correct, total),
        "parse_rate": safe_divide(parsed, total),
        "format_rate": safe_divide(formatted, total),
        "avg_output_chars": safe_divide(output_chars, total),
        "failed_inference_count": failed,
    }
    return {
        "prompt_version": prompt_version,
        "num_shards": num_shards,
        "adapter_tag": adapter_tag,
        "ablation_mode": ablation_mode,
        "shuffle_seed": shuffle_seed if ablation_mode == "image_shuffled" else None,
        "merged": True,
        "splits": {split: split_metrics},
        "overall": {
            "total_samples": total,
            "accuracy": split_metrics["accuracy"],
            "parse_rate": split_metrics["parse_rate"],
            "format_rate": split_metrics["format_rate"],
            "avg_output_chars": split_metrics["avg_output_chars"],
            "failed_inference_count": failed,
            "ablation_mode": ablation_mode,
            "shuffle_seed": shuffle_seed if ablation_mode == "image_shuffled" else None,
        },
    }


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def build_merged_suffix(
    prompt_version: str,
    adapter_tag: str | None,
    ablation_mode: str,
    shuffle_seed: int,
) -> str:
    parts = [prompt_version]
    if adapter_tag:
        parts.append(adapter_tag)
    if ablation_mode != "normal":
        parts.append(ablation_mode)
        if ablation_mode == "image_shuffled":
            parts.append(f"seed{shuffle_seed}")
    parts.append("merged")
    return "_".join(parts)


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
