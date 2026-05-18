#!/usr/bin/env python
"""Prepare MathVista raw files into the VisRLVR unified OOD JSONL schema."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.data_utils import load_config, prepare_dataset


def main() -> int:
    config = load_config(ROOT_DIR / "configs" / "data.yaml")
    mathvista_config = config["datasets"]["mathvista"]

    prepare_dataset(
        dataset="mathvista",
        raw_dir=ROOT_DIR / mathvista_config["raw_dir"],
        processed_dir=ROOT_DIR / config["processed_dir"],
        outputs_dir=ROOT_DIR / config["outputs_dir"],
        expected_splits=tuple(mathvista_config["output_splits"]),
        default_split="ood",
        stats_path=ROOT_DIR / config["outputs_dir"] / "data_stats_mathvista.csv",
        preview_path=ROOT_DIR / config["outputs_dir"] / "data_preview.md",
        image_root=ROOT_DIR / mathvista_config.get("image_dir", mathvista_config["raw_dir"]),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
