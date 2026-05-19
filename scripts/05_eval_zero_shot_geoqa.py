#!/usr/bin/env python
"""Run zero-shot Qwen2.5-VL evaluation on GeoQA dev/test."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.eval_zero_shot import main


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
