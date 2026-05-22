#!/usr/bin/env python
"""Prepare a frozen narrow MathVista testmini geometry OOD subset."""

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


RAW_DIR = ROOT_DIR / "data" / "raw" / "mathvista"
DEFAULT_OUTPUT_JSONL = (
    ROOT_DIR / "data" / "processed" / "mathvista_testmini_geometry_ood.jsonl"
)
DEFAULT_OUTPUT_SUMMARY = ROOT_DIR / "outputs" / "mathvista_ood_subset_summary.json"
DEFAULT_OUTPUT_PREVIEW = ROOT_DIR / "outputs" / "mathvista_ood_subset_preview.md"
CHOICE_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input_path",
        type=Path,
        default=None,
        help="Optional local MathVista testmini JSON, JSONL, or parquet file.",
    )
    parser.add_argument("--raw_dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output_jsonl", type=Path, default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument("--output_summary", type=Path, default=DEFAULT_OUTPUT_SUMMARY)
    parser.add_argument("--output_preview", type=Path, default=DEFAULT_OUTPUT_PREVIEW)
    parser.add_argument("--max_preview_examples", type=int, default=12)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_paths = find_testmini_inputs(
        input_path=resolve_path(args.input_path) if args.input_path else None,
        raw_dir=resolve_path(args.raw_dir),
    )
    if not input_paths:
        print_missing_input_help(resolve_path(args.raw_dir))
        return 1

    raw_records = load_testmini_records(input_paths)
    normalized_records = [normalize_record(record, source_path) for source_path, record in raw_records]
    testmini_records = [record for record in normalized_records if is_testmini(record)]
    filter_result = filter_records(testmini_records)
    final_records = filter_result["final_records"]
    summary = build_summary(
        input_paths=input_paths,
        raw_record_count=len(raw_records),
        testmini_records=testmini_records,
        filter_result=filter_result,
        max_examples=args.max_preview_examples,
    )

    write_jsonl(resolve_path(args.output_jsonl), final_records)
    write_json(resolve_path(args.output_summary), summary)
    write_preview(resolve_path(args.output_preview), summary, final_records)

    print(json.dumps(strip_examples(summary), indent=2, ensure_ascii=False))
    print(f"Wrote MathVista OOD subset to {display_path(resolve_path(args.output_jsonl))}")
    print(f"Wrote MathVista OOD subset summary to {display_path(resolve_path(args.output_summary))}")
    print(f"Wrote MathVista OOD subset preview to {display_path(resolve_path(args.output_preview))}")
    return 0


def find_testmini_inputs(input_path: Path | None, raw_dir: Path) -> list[Path]:
    if input_path is not None:
        if not input_path.exists():
            raise FileNotFoundError(f"Missing MathVista input file: {input_path}")
        return [input_path]

    if not raw_dir.exists():
        return []

    supported = {".json", ".jsonl", ".parquet"}
    paths = [
        path
        for path in raw_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in supported
        and "testmini" in path.name.lower()
    ]
    return sorted(paths)


def print_missing_input_help(raw_dir: Path) -> None:
    print("No local MathVista testmini input was found.")
    print(f"Place the official MathVista testmini export under {display_path(raw_dir)}.")
    print("Supported local formats: JSON, JSONL, or parquet.")
    print("Example file names: testmini.json, testmini.jsonl, data/testmini-00000-of-00001.parquet.")
    print("This subset preparation script does not download MathVista automatically.")


def load_testmini_records(paths: list[Path]) -> list[tuple[Path, dict[str, Any]]]:
    records = []
    for path in paths:
        loaded = load_records(path)
        records.extend((path, record) for record in loaded)
        print(f"Loaded {len(loaded)} raw MathVista records from {display_path(path)}")
    if not records:
        raise ValueError("MathVista testmini inputs were found but no records could be loaded.")
    return records


def load_records(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return load_jsonl(path)
    if suffix == ".json":
        return load_json(path)
    if suffix == ".parquet":
        return load_parquet(path)
    raise ValueError(f"Unsupported MathVista input format: {path}")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if isinstance(record, dict):
                records.append(record)
    return records


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        return [record for record in payload if isinstance(record, dict)]
    if isinstance(payload, dict):
        for key in ("testmini", "data", "records", "examples", "samples"):
            if isinstance(payload.get(key), list):
                return [record for record in payload[key] if isinstance(record, dict)]
        if payload and all(isinstance(value, dict) for value in payload.values()):
            return [{"pid": key, **value} for key, value in payload.items()]
    return []


def load_parquet(path: Path) -> list[dict[str, Any]]:
    try:
        from datasets import Dataset
    except Exception as exc:
        raise RuntimeError(
            "Loading local MathVista parquet requires the `datasets` package in the active environment."
        ) from exc

    dataset = Dataset.from_parquet(str(path))
    return [dict(record) for record in dataset]


def normalize_record(record: dict[str, Any], source_path: Path) -> dict[str, Any]:
    metadata = normalize_metadata(record.get("metadata"))
    split = str(record.get("split") or metadata.get("split") or "").strip()
    image_path = normalize_image_path(record.get("image") or record.get("image_path") or record.get("decoded_image_path"))
    query = optional_text(record.get("query"))
    choices = normalize_choices(record.get("choices"))
    source = optional_text(record.get("source")) or optional_text(metadata.get("source"))
    question_type = optional_text(record.get("question_type")) or optional_text(
        metadata.get("question_type")
    )
    answer_type = optional_text(record.get("answer_type")) or optional_text(metadata.get("answer_type"))
    record_id = str(record.get("pid") or record.get("id") or record.get("question_id") or "").strip()
    if not record_id:
        record_id = f"mathvista_{safe_stem(source_path.stem)}_{safe_stem(str(record.get('question', ''))[:40])}"

    return {
        "raw_id": record_id,
        "split": split,
        "image_path": image_path,
        "question": str(record.get("question") or "").strip(),
        "query": query,
        "choices": choices,
        "answer": str(record.get("answer") or "").strip(),
        "answer_type": answer_type,
        "question_type": question_type,
        "source": source,
        "metadata": metadata,
        "raw_input_file": display_path(source_path),
    }


def filter_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    after_non_geoqa_source = []
    after_geometry_signal = []
    after_multi_choice = []
    after_choices = []
    after_mappable_gold = []

    for record in records:
        if is_geoqa_plus(record):
            continue
        after_non_geoqa_source.append(record)
        if not has_geometry_signal(record):
            continue
        after_geometry_signal.append(record)
        if normalize_key(record.get("question_type")) != "multi_choice":
            continue
        after_multi_choice.append(record)
        if not record.get("choices"):
            continue
        after_choices.append(record)
        answer_mapping = map_answer_to_choice(record["answer"], record["choices"])
        if answer_mapping is None:
            continue
        after_mappable_gold.append(build_output_record(record, answer_mapping))

    return {
        "after_non_geoqa_source": after_non_geoqa_source,
        "after_geometry_signal": after_geometry_signal,
        "after_multi_choice": after_multi_choice,
        "after_choices": after_choices,
        "final_records": after_mappable_gold,
    }


def is_testmini(record: dict[str, Any]) -> bool:
    return normalize_key(record.get("split")) == "testmini"


def is_geoqa_plus(record: dict[str, Any]) -> bool:
    source = normalize_key(record.get("source"))
    metadata_source = normalize_key((record.get("metadata") or {}).get("source"))
    return source == "geoqa+" or metadata_source == "geoqa+"


def has_geometry_signal(record: dict[str, Any]) -> bool:
    metadata = record.get("metadata") or {}
    context = normalize_key(metadata.get("context"))
    skills = normalize_string_list(metadata.get("skills"))
    return context == "geometry diagram" or any(
        normalize_key(skill) == "geometry reasoning" for skill in skills
    )


def map_answer_to_choice(answer: str, choices: list[str]) -> dict[str, Any] | None:
    normalized_answer = normalize_choice_value(answer)
    if not normalized_answer:
        return None

    letter_match = re.fullmatch(r"\(?([A-Za-z])\)?[.):]?", str(answer).strip())
    if letter_match:
        choice_index = ord(letter_match.group(1).upper()) - ord("A")
        if 0 <= choice_index < len(choices):
            return choice_mapping(choice_index, choices)

    for choice_index, choice in enumerate(choices):
        if normalize_choice_value(choice) == normalized_answer:
            return choice_mapping(choice_index, choices)
    return None


def choice_mapping(choice_index: int, choices: list[str]) -> dict[str, Any]:
    if choice_index >= len(CHOICE_LETTERS):
        raise ValueError(f"Too many choices to assign a letter: {len(choices)}")
    return {
        "answer_choice_index": choice_index,
        "answer_choice_letter": CHOICE_LETTERS[choice_index],
        "answer_choice_text": choices[choice_index],
    }


def build_output_record(record: dict[str, Any], answer_mapping: dict[str, Any]) -> dict[str, Any]:
    metadata = dict(record["metadata"])
    source = record.get("source")
    if source and "source" not in metadata:
        metadata["source"] = source
    metadata["raw_input_file"] = record["raw_input_file"]
    return {
        "id": f"mathvista_testmini_{record['raw_id']}",
        "dataset": "mathvista",
        "split": "ood",
        "mathvista_split": "testmini",
        "image_path": record["image_path"],
        "question": record["question"],
        "query": record["query"],
        "choices": record["choices"],
        "answer": record["answer"],
        "answer_type": record["answer_type"],
        "question_type": record["question_type"],
        "source": source,
        **answer_mapping,
        "metadata": metadata,
    }


def build_summary(
    input_paths: list[Path],
    raw_record_count: int,
    testmini_records: list[dict[str, Any]],
    filter_result: dict[str, Any],
    max_examples: int,
) -> dict[str, Any]:
    final_records = filter_result["final_records"]
    return {
        "subset_name": "MathVista testmini non-GeoQA+ geometry multi-choice OOD subset",
        "scope_note": (
            "This is a frozen narrow MathVista testmini subset for evaluation only, "
            "not a full MathVista benchmark and not training data."
        ),
        "input_files": [display_path(path) for path in input_paths],
        "total_raw_loaded_samples": raw_record_count,
        "total_mathvista_testmini_samples": len(testmini_records),
        "filter_counts": {
            "testmini_only": len(testmini_records),
            "after_excluding_geoqa_plus_source_if_present": len(
                filter_result["after_non_geoqa_source"]
            ),
            "after_geometry_diagram_context_or_geometry_reasoning_skill": len(
                filter_result["after_geometry_signal"]
            ),
            "after_multi_choice_question_type": len(filter_result["after_multi_choice"]),
            "after_choices_available": len(filter_result["after_choices"]),
            "after_gold_answer_maps_to_choice": len(final_records),
        },
        "final_subset_size": len(final_records),
        "source_distribution": count_distribution(final_records, "source"),
        "answer_type_distribution": count_distribution(final_records, "answer_type"),
        "question_type_distribution": count_distribution(final_records, "question_type"),
        "filter_definition": {
            "mathvista_split": "testmini",
            "exclude_source": "GeoQA+ when metadata/source exists",
            "geometry_signal": "metadata.context == geometry diagram OR geometry reasoning in metadata.skills",
            "question_type": "multi_choice",
            "choices": "non-empty choices list",
            "gold_mapping": "gold answer equals one choice text or is a valid option letter",
        },
        "examples": final_records[:max_examples],
    }


def write_preview(path: Path, summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    lines = [
        "# MathVista Geometry OOD Subset Preview",
        "",
        "This preview documents a frozen narrow MathVista testmini evaluation subset. It is not a full MathVista benchmark and must not be used for training.",
        "",
        "## Filter Counts",
        "",
    ]
    for name, count in summary["filter_counts"].items():
        lines.append(f"- {name}: {count}")

    lines.extend(
        [
            "",
            "## Distributions",
            "",
            f"- source_distribution: {summary['source_distribution']}",
            f"- answer_type_distribution: {summary['answer_type_distribution']}",
            f"- question_type_distribution: {summary['question_type_distribution']}",
            "",
            "## Examples",
            "",
        ]
    )
    for record in records[: len(summary["examples"])]:
        lines.extend(
            [
                f"### {record['id']}",
                "",
                f"- source: `{record.get('source')}`",
                f"- question_type: `{record.get('question_type')}`",
                f"- answer_type: `{record.get('answer_type')}`",
                f"- answer: `{record.get('answer')}`",
                f"- mapped_choice: `{record.get('answer_choice_letter')}` / `{record.get('answer_choice_text')}`",
                f"- image_path: `{record.get('image_path')}`",
                f"- context: `{(record.get('metadata') or {}).get('context')}`",
                f"- skills: `{(record.get('metadata') or {}).get('skills')}`",
                "",
                "**Question**",
                "",
                str(record.get("question") or ""),
                "",
                "**Query**",
                "",
                str(record.get("query") or ""),
                "",
                f"**Choices**: {record.get('choices')}",
                "",
            ]
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def normalize_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return to_jsonable(value)
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {"raw_metadata": value}
        if isinstance(parsed, dict):
            return to_jsonable(parsed)
    return {}


def normalize_image_path(value: Any) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, dict):
        for key in ("path", "filename", "file", "image_path"):
            if isinstance(value.get(key), str) and value[key].strip():
                return value[key].strip()
    return None


def normalize_choices(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(choice).strip() for choice in value if str(choice).strip()]
    if isinstance(value, tuple):
        return [str(choice).strip() for choice in value if str(choice).strip()]
    if isinstance(value, dict):
        return [str(choice).strip() for _, choice in sorted(value.items()) if str(choice).strip()]
    return []


def normalize_choice_value(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"^\(?[a-z]\)?\s*[.):]\s*", "", text)
    text = re.sub(r"\s+", "", text)
    return text


def normalize_string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, tuple):
        return [str(item) for item in value]
    if isinstance(value, str) and value.strip():
        return [value]
    return []


def optional_text(value: Any) -> str | None:
    text = str(value).strip() if value is not None else ""
    return text or None


def normalize_key(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_")


def count_distribution(records: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts = Counter(str(record.get(key) or "unknown") for record in records)
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def strip_examples(summary: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in summary.items() if key != "examples"}


def to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return to_jsonable(value.tolist())
    return str(value)


def safe_stem(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "unknown"


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
