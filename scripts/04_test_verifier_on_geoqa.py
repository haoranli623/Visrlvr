#!/usr/bin/env python
"""Evaluate the rule-based verifier on processed GeoQA solution texts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.verifier import verify_answer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-failures", type=int, default=100)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        print(f"Missing processed GeoQA file: {path}")
        return []
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def main() -> int:
    args = parse_args()
    processed_dir = ROOT_DIR / "data" / "processed"
    outputs_dir = ROOT_DIR / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    split_paths = {
        "train": processed_dir / "geoqa_train.jsonl",
        "dev": processed_dir / "geoqa_dev.jsonl",
        "test": processed_dir / "geoqa_test.jsonl",
    }

    report = {"splits": {}, "overall": {}}
    failures = []
    total = 0
    correct = 0

    for split, path in split_paths.items():
        records = read_jsonl(path)
        split_total = 0
        split_correct = 0
        for record in records:
            result = verify_answer(record.get("solution") or "", record["answer"])
            split_total += 1
            total += 1
            if result["is_correct"]:
                split_correct += 1
                correct += 1
            elif len(failures) < args.max_failures:
                failures.append(
                    {
                        "id": record["id"],
                        "split": split,
                        "question": record["question"],
                        "solution": record.get("solution"),
                        "gold_answer": record["answer"],
                        "verifier": result,
                    }
                )

        report["splits"][split] = {
            "total": split_total,
            "correct": split_correct,
            "success_rate": split_correct / split_total if split_total else 0.0,
        }

    report["overall"] = {
        "total": total,
        "correct": correct,
        "success_rate": correct / total if total else 0.0,
        "failure_examples_written": len(failures),
    }

    report_path = outputs_dir / "verifier_geoqa_report.json"
    failures_path = outputs_dir / "verifier_geoqa_failures.jsonl"

    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    with failures_path.open("w", encoding="utf-8") as handle:
        for failure in failures:
            handle.write(json.dumps(failure, ensure_ascii=False) + "\n")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Wrote report to {report_path.relative_to(ROOT_DIR)}")
    print(f"Wrote failures to {failures_path.relative_to(ROOT_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
