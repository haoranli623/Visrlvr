#!/usr/bin/env python
"""Build Qwen2.5-VL SFT JSONL data from processed GeoQA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.sft_data import build_sft_dataset, read_jsonl, write_sft_preview


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "sft_data.yaml")
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_dev_samples", type=int, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_yaml(resolve_path(args.config))
    output_dir = resolve_path(args.output_dir or Path(config["output_dir"]))
    outputs_dir = resolve_path(Path(config["outputs_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    train_output = output_dir / "sft_geoqa_train.jsonl"
    dev_output = output_dir / "sft_geoqa_dev.jsonl"

    stats = {
        "train": build_sft_dataset(
            input_path=resolve_path(Path(config["inputs"]["train"])),
            output_path=train_output,
            max_samples=args.max_train_samples,
        ),
        "dev": build_sft_dataset(
            input_path=resolve_path(Path(config["inputs"]["dev"])),
            output_path=dev_output,
            max_samples=args.max_dev_samples,
        ),
    }
    stats["total_samples"] = stats["train"]["num_samples"] + stats["dev"]["num_samples"]

    stats_path = outputs_dir / "sft_data_stats.json"
    with stats_path.open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    preview_samples = read_jsonl(train_output)[:2] + read_jsonl(dev_output)[:1]
    preview_path = outputs_dir / "sft_data_preview.md"
    write_sft_preview(preview_path, preview_samples, limit=3)

    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"Wrote train SFT data to {display_path(train_output)}")
    print(f"Wrote dev SFT data to {display_path(dev_output)}")
    print(f"Wrote stats to {display_path(stats_path)}")
    print(f"Wrote preview to {display_path(preview_path)}")
    return 0


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
