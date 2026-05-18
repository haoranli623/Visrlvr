#!/usr/bin/env python
"""Prepare GeoQA raw files into the VisRLVR unified JSONL schema."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.data_utils import load_config, prepare_dataset


def main() -> int:
    config = load_config(ROOT_DIR / "configs" / "data.yaml")
    geoqa_config = config["datasets"]["geoqa"]

    prepare_dataset(
        dataset="geoqa",
        raw_dir=ROOT_DIR / geoqa_config["raw_dir"],
        processed_dir=ROOT_DIR / config["processed_dir"],
        outputs_dir=ROOT_DIR / config["outputs_dir"],
        expected_splits=tuple(geoqa_config["output_splits"]),
        default_split="train",
        stats_path=ROOT_DIR / config["outputs_dir"] / "data_stats_geoqa.csv",
        preview_path=ROOT_DIR / config["outputs_dir"] / "data_preview.md",
        image_root=ROOT_DIR / geoqa_config.get("image_dir", geoqa_config["raw_dir"]),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
