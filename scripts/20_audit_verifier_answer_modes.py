#!/usr/bin/env python
"""Audit GeoQA answer modes and the verifier's lightweight scalar normalization."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.verifier import _to_float as verifier_to_float
from src.verifier import numeric_match, symbolic_match, verify_answer


DEFAULT_SPLIT_PATHS = {
    "train": ROOT_DIR / "data" / "processed" / "geoqa_train.jsonl",
    "dev": ROOT_DIR / "data" / "processed" / "geoqa_dev.jsonl",
    "test": ROOT_DIR / "data" / "processed" / "geoqa_test.jsonl",
}
DEFAULT_SFT_DEV_PATH = ROOT_DIR / "data" / "processed" / "sft_geoqa_dev.jsonl"
DEFAULT_JSON_OUTPUT = ROOT_DIR / "outputs" / "verifier_answer_mode_audit.json"
DEFAULT_MD_OUTPUT = ROOT_DIR / "outputs" / "verifier_symbolic_examples.md"

SYMBOLIC_LOOKING_RE = re.compile(
    r"(?:\\(?:frac|sqrt|pi)|sqrt|pi|[A-Za-z]\s*[*^+/=-]|[*^/()])",
    re.IGNORECASE,
)
FRACTION_LIKE_RE = re.compile(r"(?:\\frac\s*\{|(?<!\d)\d+\s*/\s*\d+(?!\d))")
DEGREE_RE = re.compile(r"(?:°|度)")
UNIT_RE = re.compile(
    r"(?:cm|mm|km|m\b|平方|立方|厘米|毫米|米\b|千米|rad|kg|g\b|s\b)",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_path", type=Path, default=DEFAULT_SPLIT_PATHS["train"])
    parser.add_argument("--dev_path", type=Path, default=DEFAULT_SPLIT_PATHS["dev"])
    parser.add_argument("--sft_dev_path", type=Path, default=DEFAULT_SFT_DEV_PATH)
    parser.add_argument("--test_path", type=Path, default=DEFAULT_SPLIT_PATHS["test"])
    parser.add_argument("--output_json", type=Path, default=DEFAULT_JSON_OUTPUT)
    parser.add_argument("--output_md", type=Path, default=DEFAULT_MD_OUTPUT)
    parser.add_argument("--max_examples", type=int, default=6)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    split_records, sources = load_split_records(args)
    split_audits = {
        split: audit_split(split=split, records=records, max_examples=args.max_examples)
        for split, records in split_records.items()
    }
    scalar_examples = run_scalar_examples()
    summary = {
        "scope": "GeoQA processed label audit",
        "statement": (
            "GeoQA main labels are numeric. The current symbolic path is a lightweight "
            "scalar answer normalization check for simple equivalent expressions, not "
            "geometry theorem proving."
        ),
        "inputs": sources,
        "splits": split_audits,
        "overall": merge_split_audits(split_audits),
        "verifier_scalar_examples": scalar_examples,
    }

    write_json(resolve_path(args.output_json), summary)
    write_markdown(resolve_path(args.output_md), summary)

    print(json.dumps(strip_examples(summary), indent=2, ensure_ascii=False))
    print(f"Wrote verifier answer-mode audit to {display_path(resolve_path(args.output_json))}")
    print(f"Wrote verifier scalar examples to {display_path(resolve_path(args.output_md))}")
    return 0


def load_split_records(args: argparse.Namespace) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    records: dict[str, list[dict[str, Any]]] = {}
    sources: dict[str, str] = {}

    train_path = resolve_path(args.train_path)
    if train_path.exists():
        records["train"] = read_geoqa_jsonl(train_path)
        sources["train"] = display_path(train_path)

    dev_path = resolve_path(args.dev_path)
    sft_dev_path = resolve_path(args.sft_dev_path)
    if dev_path.exists():
        records["dev"] = read_geoqa_jsonl(dev_path)
        sources["dev"] = display_path(dev_path)
    elif sft_dev_path.exists():
        records["dev"] = read_sft_geoqa_jsonl(sft_dev_path)
        sources["dev"] = display_path(sft_dev_path)

    test_path = resolve_path(args.test_path)
    if test_path.exists():
        records["test"] = read_geoqa_jsonl(test_path)
        sources["test"] = display_path(test_path)

    if not records:
        raise FileNotFoundError("No GeoQA processed label files were found for audit.")
    return records, sources


def audit_split(split: str, records: list[dict[str, Any]], max_examples: int) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    answer_type_counts: Counter[str] = Counter()
    examples: dict[str, list[dict[str, str]]] = {
        "symbolic_looking": [],
        "fraction_like": [],
        "degree_or_unit": [],
        "unparseable": [],
    }

    for record in records:
        answer = str(record.get("answer", "")).strip()
        answer_type = str(record.get("answer_type", "unknown") or "unknown")
        answer_type_counts[answer_type] += 1
        counts["total"] += 1

        numeric = verifier_to_float(answer) is not None
        symbolic_looking = bool(SYMBOLIC_LOOKING_RE.search(answer))
        fraction_like = bool(FRACTION_LIKE_RE.search(answer))
        degree = bool(DEGREE_RE.search(answer))
        unit = bool(UNIT_RE.search(answer))

        counts["numeric_answers"] += int(numeric)
        counts["symbolic_looking_answers"] += int(symbolic_looking)
        counts["fraction_like_answers"] += int(fraction_like)
        counts["degree_pattern_answers"] += int(degree)
        counts["unit_pattern_answers"] += int(unit)
        counts["degree_or_unit_pattern_answers"] += int(degree or unit)
        counts["unparseable_answers"] += int(not numeric)

        if symbolic_looking:
            add_example(examples["symbolic_looking"], record, answer, max_examples)
        if fraction_like:
            add_example(examples["fraction_like"], record, answer, max_examples)
        if degree or unit:
            add_example(examples["degree_or_unit"], record, answer, max_examples)
        if not numeric:
            add_example(examples["unparseable"], record, answer, max_examples)

    return {
        "split": split,
        "total": counts["total"],
        "schema_answer_type_counts": dict(sorted(answer_type_counts.items())),
        "numeric_answers": counts["numeric_answers"],
        "symbolic_looking_answers": counts["symbolic_looking_answers"],
        "fraction_like_answers": counts["fraction_like_answers"],
        "degree_pattern_answers": counts["degree_pattern_answers"],
        "unit_pattern_answers": counts["unit_pattern_answers"],
        "degree_or_unit_pattern_answers": counts["degree_or_unit_pattern_answers"],
        "unparseable_answers": counts["unparseable_answers"],
        "examples": examples,
    }


def run_scalar_examples() -> list[dict[str, Any]]:
    example_specs = [
        ("1/2", "0.5"),
        ("\\frac{1}{2}", "0.5"),
        ("sqrt(4)", "2"),
        ("2*(3+4)", "14"),
    ]
    rows = []
    for pred_answer, gold_answer in example_specs:
        verify_result = verify_answer(f"<answer>{pred_answer}</answer>", gold_answer)
        rows.append(
            {
                "pred_answer": pred_answer,
                "gold_answer": gold_answer,
                "numeric_match": numeric_match(pred_answer, gold_answer),
                "symbolic_match": symbolic_match(pred_answer, gold_answer),
                "verify_answer": verify_result,
            }
        )
    return rows


def merge_split_audits(split_audits: dict[str, dict[str, Any]]) -> dict[str, Any]:
    numeric_keys = [
        "total",
        "numeric_answers",
        "symbolic_looking_answers",
        "fraction_like_answers",
        "degree_pattern_answers",
        "unit_pattern_answers",
        "degree_or_unit_pattern_answers",
        "unparseable_answers",
    ]
    merged = {key: sum(int(audit[key]) for audit in split_audits.values()) for key in numeric_keys}
    answer_types: Counter[str] = Counter()
    for audit in split_audits.values():
        answer_types.update(audit["schema_answer_type_counts"])
    merged["schema_answer_type_counts"] = dict(sorted(answer_types.items()))
    merged["splits_present"] = list(split_audits)
    return merged


def add_example(
    output: list[dict[str, str]],
    record: dict[str, Any],
    answer: str,
    max_examples: int,
) -> None:
    if len(output) >= max_examples:
        return
    output.append(
        {
            "id": str(record.get("id", "")),
            "answer": answer,
            "answer_type": str(record.get("answer_type", "unknown")),
        }
    )


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Verifier Answer-Mode Audit",
        "",
        "GeoQA main labels are numeric. The current symbolic path is a lightweight scalar answer normalization check for simple equivalent expressions, not geometry theorem proving.",
        "",
        "This audit reads processed GeoQA labels only. It does not train, modify rewards, or inspect prediction errors.",
        "",
        "## Inputs",
        "",
    ]
    for split, source in summary["inputs"].items():
        lines.append(f"- {split}: `{source}`")

    lines.extend(["", "## GeoQA Label Audit", ""])
    for split, audit in summary["splits"].items():
        lines.extend(
            [
                f"### {split}",
                "",
                f"- total: {audit['total']}",
                f"- schema_answer_type_counts: {audit['schema_answer_type_counts']}",
                f"- numeric_answers: {audit['numeric_answers']}",
                f"- symbolic_looking_answers: {audit['symbolic_looking_answers']}",
                f"- fraction_like_answers: {audit['fraction_like_answers']}",
                f"- degree_pattern_answers: {audit['degree_pattern_answers']}",
                f"- unit_pattern_answers: {audit['unit_pattern_answers']}",
                f"- degree_or_unit_pattern_answers: {audit['degree_or_unit_pattern_answers']}",
                f"- unparseable_answers: {audit['unparseable_answers']}",
                "",
            ]
        )

    lines.extend(["## Overall", ""])
    for key, value in summary["overall"].items():
        lines.append(f"- {key}: {value}")

    lines.extend(["", "## Supported Scalar Examples", ""])
    for example in summary["verifier_scalar_examples"]:
        verify_result = example["verify_answer"]
        lines.extend(
            [
                f"### `{example['pred_answer']}` vs `{example['gold_answer']}`",
                "",
                f"- numeric_match: {example['numeric_match']}",
                f"- symbolic_match: {example['symbolic_match']}",
                f"- verify_answer.is_correct: {verify_result['is_correct']}",
                f"- verify_answer.match_type: `{verify_result['match_type']}`",
                f"- parsed pred_answer: `{verify_result['pred_answer']}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Scope Note",
            "",
            "- Supported examples demonstrate scalar normalization for simple equivalent answers.",
            "- This is not a proof checker, diagram theorem prover, or full LaTeX symbolic mathematics evaluator.",
            "- GeoQA training and evaluation in this project optimize numeric final-answer correctness.",
            "",
            "## Label Pattern Examples",
            "",
        ]
    )
    for split, audit in summary["splits"].items():
        lines.append(f"### {split}")
        for group, examples in audit["examples"].items():
            lines.append(f"- {group}: {examples or 'none'}")
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def read_geoqa_jsonl(path: Path) -> list[dict[str, Any]]:
    records = read_jsonl(path)
    for record in records:
        if record.get("dataset") != "geoqa":
            raise ValueError(f"Expected GeoQA record in {path}, found dataset={record.get('dataset')}")
        if not str(record.get("answer", "")).strip():
            raise ValueError(f"Processed GeoQA record is missing answer: {record.get('id')}")
    return records


def read_sft_geoqa_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    for record in read_jsonl(path):
        metadata = record.get("metadata") or {}
        answer = str(metadata.get("answer", "")).strip()
        if not answer:
            raise ValueError(f"SFT GeoQA record is missing metadata.answer: {record.get('id')}")
        records.append(
            {
                "id": record.get("id"),
                "dataset": metadata.get("source_dataset", "geoqa"),
                "split": metadata.get("source_split", "dev"),
                "answer": answer,
                "answer_type": metadata.get("answer_type", "unknown"),
            }
        )
    return records


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing JSONL file: {path}")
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


def strip_examples(summary: dict[str, Any]) -> dict[str, Any]:
    splits = {}
    for split, audit in summary["splits"].items():
        splits[split] = {key: value for key, value in audit.items() if key != "examples"}
    return {
        "scope": summary["scope"],
        "statement": summary["statement"],
        "inputs": summary["inputs"],
        "splits": splits,
        "overall": summary["overall"],
        "verifier_scalar_examples": summary["verifier_scalar_examples"],
    }


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
