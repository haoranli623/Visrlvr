#!/usr/bin/env python
"""Run Qwen2.5-VL GRPO/RLVR smoke training on GeoQA."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.train_grpo import run_grpo_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config if args.config.is_absolute() else ROOT_DIR / args.config
    run_grpo_training(config_path=config_path, root_dir=ROOT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
