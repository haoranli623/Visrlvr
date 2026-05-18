#!/usr/bin/env python
"""Inspect processed VisRLVR JSONL files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.data_utils import inspect_processed_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Processed JSONL files to inspect. Defaults to data/processed/*.jsonl.",
    )
    parser.add_argument("--preview-limit", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = args.paths or sorted((ROOT_DIR / "data" / "processed").glob("*.jsonl"))
    resolved_paths = [path if path.is_absolute() else ROOT_DIR / path for path in paths]

    if not resolved_paths:
        print("No processed JSONL files found under data/processed/.")
        print("Run scripts/01_prepare_geoqa.py or scripts/02_prepare_mathvista.py first.")
        return 0

    inspect_processed_files(resolved_paths, preview_limit=args.preview_limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
