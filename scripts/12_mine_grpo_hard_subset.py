#!/usr/bin/env python
"""Mine train-only GeoQA hard samples for GRPO/RLVR."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.mine_hard_grpo import run_hard_subset_mining


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--num_shards", type=int, default=None)
    parser.add_argument("--shard_id", type=int, default=None)
    parser.add_argument("--output_suffix", type=str, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config if args.config.is_absolute() else ROOT_DIR / args.config
    run_hard_subset_mining(
        config_path=config_path,
        root_dir=ROOT_DIR,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
        output_suffix=args.output_suffix,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
