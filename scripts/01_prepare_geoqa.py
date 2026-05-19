#!/usr/bin/env python
"""Prepare GeoQA raw files into the VisRLVR unified JSONL schema."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.data_utils import load_config, prepare_dataset, prepare_official_geoqa_pk_dataset


def main() -> int:
    config = load_config(ROOT_DIR / "configs" / "data.yaml")
    geoqa_config = config["datasets"]["geoqa"]
    processed_dir = ROOT_DIR / config["processed_dir"]
    outputs_dir = ROOT_DIR / config["outputs_dir"]
    stats_path = outputs_dir / "data_stats_geoqa.csv"
    preview_path = outputs_dir / "data_preview.md"

    official_geoqa_dir = ROOT_DIR / "data" / "raw" / "geoqa" / "GeoQA" / "GeoQA3"
    if prepare_official_geoqa_pk_dataset(
        official_dir=official_geoqa_dir,
        processed_dir=processed_dir,
        outputs_dir=outputs_dir,
        stats_path=stats_path,
        preview_path=preview_path,
    ):
        return 0

    prepare_dataset(
        dataset="geoqa",
        raw_dir=ROOT_DIR / geoqa_config["raw_dir"],
        processed_dir=processed_dir,
        outputs_dir=outputs_dir,
        expected_splits=tuple(geoqa_config["output_splits"]),
        default_split="train",
        stats_path=stats_path,
        preview_path=preview_path,
        image_root=ROOT_DIR / geoqa_config.get("image_dir", geoqa_config["raw_dir"]),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
