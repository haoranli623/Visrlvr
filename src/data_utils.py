"""Data loading, field inference, JSONL writing, and inspection utilities."""

from __future__ import annotations

import csv
import json
import math
import pickle
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image
import yaml

from src.schema import (
    SplitName,
    UnifiedExample,
    infer_answer_type,
    normalize_choices,
    normalize_optional_text,
    normalize_text,
    validate_example,
)


SUPPORTED_SUFFIXES = {".json", ".jsonl", ".csv"}
SPLITS: tuple[SplitName, ...] = ("train", "dev", "test", "ood")

FIELD_ALIASES = {
    "id": [
        "id",
        "uid",
        "qid",
        "question_id",
        "problem_id",
        "sample_id",
        "pid",
    ],
    "question": [
        "question",
        "query",
        "prompt",
        "problem",
        "text",
        "question_text",
        "instruction",
    ],
    "answer": [
        "answer",
        "label",
        "target",
        "gt",
        "ground_truth",
        "correct_answer",
        "final_answer",
    ],
    "choices": [
        "choices",
        "options",
        "candidates",
        "multiple_choice",
        "answer_choices",
        "mc_options",
    ],
    "solution": [
        "solution",
        "rationale",
        "explanation",
        "analysis",
        "reasoning",
        "step_by_step",
    ],
    "image_path": [
        "image",
        "image_path",
        "img",
        "img_path",
        "figure",
        "figure_path",
        "diagram",
        "diagram_path",
        "decoded_image_path",
    ],
    "split": ["split", "subset", "phase", "data_split"],
}

CHOICE_LETTERS = ("A", "B", "C", "D", "E", "F")
GEOQA_OFFICIAL_SPLITS: tuple[SplitName, ...] = ("train", "dev", "test")


@dataclass
class RawFile:
    path: Path
    records: list[dict[str, Any]]


@dataclass
class FieldMapping:
    id_field: str | None
    question_field: str | None
    answer_field: str | None
    choices_field: str | None
    solution_field: str | None
    image_path_field: str | None
    split_field: str | None
    choice_letter_fields: list[str]


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def scan_raw_files(raw_dir: Path) -> list[Path]:
    if not raw_dir.exists():
        return []
    return sorted(
        path for path in raw_dir.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def safe_stem(value: Any) -> str:
    text = normalize_text(value) or "unknown"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._") or "unknown"


def to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) else value
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return to_jsonable(value.tolist())
    return normalize_text(value)


def load_raw_file(path: Path) -> RawFile:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records = load_jsonl(path)
    elif suffix == ".json":
        records = load_json(path)
    elif suffix == ".csv":
        records = load_csv(path)
    else:
        raise ValueError(f"Unsupported raw file format: {path}")
    return RawFile(path=path, records=records)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if isinstance(record, dict):
                records.append(flatten_record(record))
    return records


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = find_record_list(payload)
    else:
        items = []

    return [flatten_record(item) for item in items if isinstance(item, dict)]


def load_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def find_record_list(payload: dict[str, Any]) -> list[Any]:
    for key in ["data", "examples", "records", "samples", "questions", "problems", "items"]:
        value = payload.get(key)
        if isinstance(value, list):
            return value

    list_values = [value for value in payload.values() if isinstance(value, list)]
    if len(list_values) == 1:
        return list_values[0]

    if all(isinstance(value, dict) for value in payload.values()):
        return [{"id": key, **value} for key, value in payload.items()]

    return []


def flatten_record(record: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in record.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten_record(value, name))
        else:
            flat[name] = value
            if "." in name:
                flat.setdefault(str(key), value)
    return flat


def infer_field_mapping(records: list[dict[str, Any]], dataset: str, source_path: Path) -> FieldMapping:
    keys = sorted({key for record in records for key in record})
    sample_records = records[:5]

    candidates = {
        field: score_field_candidates(keys, sample_records, aliases)
        for field, aliases in FIELD_ALIASES.items()
    }
    choice_letter_fields = infer_choice_letter_fields(keys)

    mapping = FieldMapping(
        id_field=pick_best(candidates["id"]),
        question_field=pick_best(candidates["question"]),
        answer_field=pick_best(candidates["answer"]),
        choices_field=pick_best(candidates["choices"]),
        solution_field=pick_best(candidates["solution"]),
        image_path_field=pick_best(candidates["image_path"]),
        split_field=pick_best(candidates["split"]),
        choice_letter_fields=choice_letter_fields,
    )

    print_mapping_report(dataset, source_path, candidates, mapping, sample_records)
    return mapping


def score_field_candidates(
    keys: list[str],
    records: list[dict[str, Any]],
    aliases: list[str],
) -> list[tuple[str, int]]:
    scored = []
    alias_set = {normalize_key(alias) for alias in aliases}
    for key in keys:
        normalized = normalize_key(key)
        alias_score = 0
        if normalized in alias_set:
            alias_score += 100
        if normalized.split(".")[-1] in alias_set:
            alias_score += 85
        for alias in alias_set:
            if alias in normalized:
                alias_score += 25
        if alias_score > 0:
            non_empty = sum(1 for record in records if normalize_text(record.get(key)))
            score = alias_score + non_empty
            scored.append((key, score))
    return sorted(scored, key=lambda item: (-item[1], item[0]))


def normalize_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")


def infer_choice_letter_fields(keys: list[str]) -> list[str]:
    normalized_to_key = {normalize_key(key): key for key in keys}
    found = []
    for letter in CHOICE_LETTERS:
        for candidate in [letter.lower(), f"choice_{letter.lower()}", f"option_{letter.lower()}"]:
            if candidate in normalized_to_key:
                found.append(normalized_to_key[candidate])
                break
    return found


def pick_best(candidates: list[tuple[str, int]]) -> str | None:
    return candidates[0][0] if candidates else None


def print_mapping_report(
    dataset: str,
    source_path: Path,
    candidates: dict[str, list[tuple[str, int]]],
    mapping: FieldMapping,
    sample_records: list[dict[str, Any]],
) -> None:
    print(f"\nRaw file: {source_path}")
    print(f"Dataset: {dataset}")
    for logical_field, field_candidates in candidates.items():
        top = field_candidates[:5]
        if not top and logical_field in {"question", "answer"}:
            print(f"  Missing likely {logical_field} field. Available keys need manual review.")
        elif len(top) > 1 and top[0][1] == top[1][1]:
            print(f"  Ambiguous {logical_field} field candidates: {top}")
            print_examples(top[:3], sample_records)

    print(
        "  Selected fields: "
        f"id={mapping.id_field}, question={mapping.question_field}, answer={mapping.answer_field}, "
        f"choices={mapping.choices_field or mapping.choice_letter_fields or None}, "
        f"solution={mapping.solution_field}, image_path={mapping.image_path_field}, "
        f"split={mapping.split_field}"
    )


def print_examples(candidates: list[tuple[str, int]], records: list[dict[str, Any]]) -> None:
    for field, _score in candidates:
        examples = [normalize_text(record.get(field))[:120] for record in records if normalize_text(record.get(field))]
        print(f"    {field}: {examples[:2]}")


def infer_split(path: Path, record: dict[str, Any], mapping: FieldMapping, default_split: SplitName) -> SplitName:
    if mapping.split_field:
        value = normalize_text(record.get(mapping.split_field)).lower()
        if value in {"train", "training"}:
            return "train"
        if value in {"dev", "val", "valid", "validation"}:
            return "dev"
        if value in {"test", "testing"}:
            return "test"
        if value in {"ood", "out_of_distribution", "out-of-distribution"}:
            return "ood"

    normalized_name = normalize_key(path.stem)
    if "train" in normalized_name:
        return "train"
    if any(token in normalized_name for token in ["dev", "val", "valid", "validation"]):
        return "dev"
    if "test" in normalized_name:
        return "test"
    if "ood" in normalized_name:
        return "ood"
    return default_split


def convert_records(
    raw_file: RawFile,
    dataset: str,
    default_split: SplitName,
    raw_root: Path,
    image_root: Path | None = None,
) -> list[UnifiedExample]:
    mapping = infer_field_mapping(raw_file.records, dataset, raw_file.path)
    converted = []
    skipped = 0

    for index, record in enumerate(raw_file.records):
        question = normalize_text(record.get(mapping.question_field)) if mapping.question_field else ""
        answer = normalize_text(record.get(mapping.answer_field)) if mapping.answer_field else ""
        if not question or not answer:
            skipped += 1
            continue

        raw_id = normalize_text(record.get(mapping.id_field)) if mapping.id_field else ""
        example_id = raw_id or f"{raw_file.path.stem}-{index:06d}"
        split = infer_split(raw_file.path, record, mapping, default_split)
        choices = extract_choices(record, mapping)
        image_path = normalize_image_path(
            record.get(mapping.image_path_field) if mapping.image_path_field else None,
            raw_root=raw_root,
            image_root=image_root,
        )
        solution = (
            normalize_optional_text(record.get(mapping.solution_field)) if mapping.solution_field else None
        )

        metadata = {
            "source_file": display_path(raw_file.path),
            "source_index": index,
            "field_mapping": {
                "id": mapping.id_field,
                "question": mapping.question_field,
                "answer": mapping.answer_field,
                "choices": mapping.choices_field,
                "choice_letter_fields": mapping.choice_letter_fields,
                "solution": mapping.solution_field,
                "image_path": mapping.image_path_field,
                "split": mapping.split_field,
            },
        }

        example = UnifiedExample(
            id=f"{dataset}-{split}-{example_id}",
            dataset=dataset,  # type: ignore[arg-type]
            split=split,
            image_path=image_path,
            question=question,
            choices=choices,
            answer=answer,
            answer_type=infer_answer_type(answer, choices),
            solution=solution,
            metadata=metadata,
        )
        converted.append(example)

    if skipped:
        print(f"  Skipped {skipped} records without a clear question or answer.")
    return converted


def extract_choices(record: dict[str, Any], mapping: FieldMapping) -> list[str] | None:
    if mapping.choices_field:
        choices = normalize_choices(record.get(mapping.choices_field))
        if choices:
            return choices

    letter_choices = [normalize_text(record.get(field)) for field in mapping.choice_letter_fields]
    letter_choices = [choice for choice in letter_choices if choice]
    return letter_choices or None


def normalize_image_path(value: Any, raw_root: Path, image_root: Path | None = None) -> str | None:
    text = normalize_optional_text(value)
    if text is None:
        return None

    candidate = Path(text)
    if candidate.is_absolute():
        return str(candidate)

    search_roots = [image_root, raw_root, raw_root.parent]
    for root in search_roots:
        if root is None:
            continue
        resolved = root / candidate
        if resolved.exists():
            return display_path(resolved)

    return text


def official_geoqa_pk_files_exist(official_dir: Path) -> bool:
    return all((official_dir / f"{split}.pk").exists() for split in GEOQA_OFFICIAL_SPLITS)


def prepare_official_geoqa_pk_dataset(
    official_dir: Path,
    processed_dir: Path,
    outputs_dir: Path,
    stats_path: Path,
    preview_path: Path,
) -> bool:
    """Prepare official GeoQA3 pickle files when all expected split files exist."""

    if not official_geoqa_pk_files_exist(official_dir):
        missing = [
            display_path(official_dir / f"{split}.pk")
            for split in GEOQA_OFFICIAL_SPLITS
            if not (official_dir / f"{split}.pk").exists()
        ]
        print("Official GeoQA3 pickle files were not all found.")
        print(f"Missing: {missing}")
        print("Falling back to generic JSON/JSONL/CSV GeoQA loader.")
        return False

    print(f"Found official GeoQA3 pickle files under {display_path(official_dir)}.")
    processed_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    all_examples: list[UnifiedExample] = []
    for split in GEOQA_OFFICIAL_SPLITS:
        split_path = official_dir / f"{split}.pk"
        records = load_pickle_records(split_path)
        examples = convert_official_geoqa_records(
            records=records,
            split=split,
            source_path=split_path,
            image_dir=processed_dir / "geoqa_images" / split,
        )
        output_path = processed_dir / f"geoqa_{split}.jsonl"
        write_jsonl(output_path, examples)
        print(f"Wrote {len(examples)} examples to {display_path(output_path)}")
        all_examples.extend(examples)

    write_stats_csv(all_examples, stats_path)
    append_preview_markdown(all_examples, preview_path, "geoqa")
    print(f"Prepared {len(all_examples)} official GeoQA examples.")
    return True


def load_pickle_records(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    except UnicodeDecodeError:
        with path.open("rb") as handle:
            payload = pickle.load(handle, encoding="latin1")
    except ModuleNotFoundError as exc:
        if exc.name == "numpy":
            raise RuntimeError(
                "Loading official GeoQA .pk files requires numpy because images are stored "
                "as embedded numpy arrays. Install numpy in the active environment."
            ) from exc
        raise

    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError(f"Expected list[dict] in official GeoQA pickle file: {path}")
    return payload


def convert_official_geoqa_records(
    records: list[dict[str, Any]],
    split: SplitName,
    source_path: Path,
    image_dir: Path,
) -> list[UnifiedExample]:
    examples = []
    for index, record in enumerate(records):
        raw_id = normalize_text(record.get("id")) or f"{index:06d}"
        example_id = f"geoqa_{split}_{raw_id}"
        image_path = save_geoqa_image(
            image_value=record.get("image"),
            image_path=image_dir / f"{safe_stem(raw_id)}.png",
            example_id=example_id,
        )
        choices = normalize_choices(record.get("choices"))
        answer = resolve_geoqa_answer(record, choices)

        example = UnifiedExample(
            id=example_id,
            dataset="geoqa",
            split=split,
            image_path=image_path,
            question=normalize_text(record.get("subject")),
            choices=choices,
            answer=answer,
            answer_type="numeric",
            solution=normalize_optional_text(record.get("answer")),
            metadata={
                "source_file": display_path(source_path),
                "source_index": index,
                "label": to_jsonable(record.get("label")),
                "choice_nums": to_jsonable(record.get("choice_nums")),
                "numbers": to_jsonable(record.get("numbers")),
                "formal_point": to_jsonable(record.get("formal_point")),
                "manual_program": to_jsonable(record.get("manual_program")),
            },
        )
        examples.append(example)
    return examples


def save_geoqa_image(image_value: Any, image_path: Path, example_id: str) -> str:
    if image_value is None:
        raise ValueError(f"Official GeoQA sample {example_id} is missing embedded image data.")

    image_path.parent.mkdir(parents=True, exist_ok=True)
    image = image_value if isinstance(image_value, Image.Image) else Image.fromarray(image_value)
    if image.mode not in {"RGB", "RGBA", "L"}:
        image = image.convert("RGB")
    image.save(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Failed to save GeoQA image for {example_id}: {image_path}")
    return display_path(image_path)


def resolve_geoqa_answer(record: dict[str, Any], choices: list[str] | None) -> str:
    target_number = record.get("target_number")
    if target_number is not None:
        try:
            if not math.isnan(float(target_number)):
                return normalize_text(target_number)
        except (TypeError, ValueError):
            return normalize_text(target_number)

    label = record.get("label")
    if choices is not None:
        try:
            return choices[int(label)]
        except (TypeError, ValueError, IndexError):
            pass

    return normalize_text(record.get("answer"))


def prepare_dataset(
    dataset: str,
    raw_dir: Path,
    processed_dir: Path,
    outputs_dir: Path,
    expected_splits: Iterable[SplitName],
    default_split: SplitName,
    stats_path: Path,
    preview_path: Path,
    image_root: Path | None = None,
) -> list[UnifiedExample]:
    raw_files = scan_raw_files(raw_dir)
    if not raw_files:
        print_missing_raw_data_message(dataset, raw_dir)
        return []

    print(f"Found {len(raw_files)} raw {dataset} files under {display_path(raw_dir)}.")
    all_examples = []
    for path in raw_files:
        raw_file = load_raw_file(path)
        if not raw_file.records:
            print(f"Skipping empty or unrecognized raw file: {path}")
            continue
        all_examples.extend(
            convert_records(
                raw_file=raw_file,
                dataset=dataset,
                default_split=default_split,
                raw_root=raw_dir,
                image_root=image_root,
            )
        )

    processed_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    write_split_files(all_examples, dataset, processed_dir, expected_splits)
    write_stats_csv(all_examples, stats_path)
    append_preview_markdown(all_examples, preview_path, dataset)
    print(f"Prepared {len(all_examples)} {dataset} examples.")
    return all_examples


def print_missing_raw_data_message(dataset: str, raw_dir: Path) -> None:
    print(f"No raw {dataset} files found under {display_path(raw_dir)}.")
    print("Place dataset files in JSON, JSONL, or CSV format before running this script.")
    if dataset == "mathvista":
        print(f"Suggested layout: {display_path(raw_dir)}/ood.jsonl")
        print("Use a file name containing 'ood' when possible.")
    else:
        print(
            "Suggested layout: "
            f"{display_path(raw_dir)}/train.jsonl, "
            f"{display_path(raw_dir)}/dev.jsonl, "
            f"{display_path(raw_dir)}/test.jsonl"
        )
    print("This script does not download datasets automatically.")


def write_split_files(
    examples: list[UnifiedExample],
    dataset: str,
    processed_dir: Path,
    expected_splits: Iterable[SplitName],
) -> None:
    by_split: dict[str, list[UnifiedExample]] = defaultdict(list)
    for example in examples:
        by_split[example.split].append(example)

    for split in expected_splits:
        output_path = processed_dir / f"{dataset}_{split}.jsonl"
        write_jsonl(output_path, by_split.get(split, []))
        print(f"Wrote {len(by_split.get(split, []))} examples to {output_path}")


def write_jsonl(path: Path, examples: list[UnifiedExample]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            payload = example.to_dict()
            validate_example(payload)
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            record = json.loads(text)
            validate_example(record)
            records.append(record)
    return records


def write_stats_csv(examples: list[UnifiedExample], path: Path) -> None:
    rows = build_stats_rows(examples)
    fieldnames = [
        "dataset",
        "split",
        "count",
        "with_image",
        "with_choices",
        "with_solution",
        "numeric",
        "choice",
        "expression",
        "unknown",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote stats to {path}")


def build_stats_rows(examples: list[UnifiedExample]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[UnifiedExample]] = defaultdict(list)
    for example in examples:
        grouped[(example.dataset, example.split)].append(example)

    rows = []
    for (dataset, split), split_examples in sorted(grouped.items()):
        answer_types = Counter(example.answer_type for example in split_examples)
        rows.append(
            {
                "dataset": dataset,
                "split": split,
                "count": len(split_examples),
                "with_image": sum(example.image_path is not None for example in split_examples),
                "with_choices": sum(example.choices is not None for example in split_examples),
                "with_solution": sum(example.solution is not None for example in split_examples),
                "numeric": answer_types["numeric"],
                "choice": answer_types["choice"],
                "expression": answer_types["expression"],
                "unknown": answer_types["unknown"],
            }
        )
    return rows


def append_preview_markdown(examples: list[UnifiedExample], path: Path, dataset: str, limit: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else "# Data Preview\n\n"
    header = f"## {dataset}\n\n"
    before_header = existing.split(header)[0].rstrip() + "\n\n" if header in existing else existing
    sections = [before_header, header]

    if not examples:
        sections.append("No processed examples were generated.\n")
    else:
        for example in examples[:limit]:
            sections.append(f"### {example.id}\n\n")
            sections.append(f"- split: `{example.split}`\n")
            sections.append(f"- answer_type: `{example.answer_type}`\n")
            sections.append(f"- image_path: `{example.image_path}`\n")
            sections.append(f"- question: {example.question[:300]}\n")
            sections.append(f"- choices: {example.choices}\n")
            sections.append(f"- answer: {example.answer}\n\n")

    path.write_text("".join(sections).rstrip() + "\n", encoding="utf-8")
    print(f"Wrote preview to {path}")


def inspect_processed_files(paths: list[Path], preview_limit: int = 2) -> None:
    for path in paths:
        if not path.exists():
            print(f"Missing processed file: {path}")
            continue
        records = read_jsonl(path)
        print(f"\n{path}")
        print(f"  records: {len(records)}")
        answer_types = Counter(record["answer_type"] for record in records)
        print(f"  answer_types: {dict(answer_types)}")
        print(f"  with_image: {sum(record['image_path'] is not None for record in records)}")
        for record in records[:preview_limit]:
            print(f"  - id: {record['id']}")
            print(f"    question: {record['question'][:180]}")
            print(f"    answer: {record['answer']}")
