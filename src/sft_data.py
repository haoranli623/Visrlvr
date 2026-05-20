"""Build Qwen2.5-VL SFT data from processed GeoQA records."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.prompts import build_geoqa_zero_shot_prompt
from src.verifier import normalize_answer, numeric_match


FALLBACK_REASONING = "根据题目和图像计算可得。"
ANSWER_TAG_RE = re.compile(r"<answer>.*?</answer>", re.IGNORECASE | re.DOTALL)
TRAILING_CHOICE_RE = re.compile(
    r"(?:[。．.,，;；\s]*)?(?:故选|故答案为|答案为|选|故选择)\s*[:：]?\s*[A-Da-d]\s*[。．.,，;；\s]*$"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing input JSONL file: {path}")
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


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_sft_dataset(
    input_path: Path,
    output_path: Path,
    max_samples: int | None = None,
) -> dict[str, Any]:
    raw_records = read_jsonl(input_path)
    if max_samples is not None:
        raw_records = raw_records[:max_samples]

    sft_records = [build_sft_sample(record) for record in raw_records]
    for sample in sft_records:
        validate_sft_sample(sample)
    write_jsonl(output_path, sft_records)

    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "num_samples": len(sft_records),
        "with_images": sum(Path(sample["image_path"]).exists() for sample in sft_records),
        "with_answer_tags": sum("<answer>" in sample["messages"][1]["content"] for sample in sft_records),
        "avg_assistant_chars": average(
            len(sample["messages"][1]["content"]) for sample in sft_records
        ),
    }


def build_sft_sample(record: dict[str, Any]) -> dict[str, Any]:
    prompt = build_geoqa_zero_shot_prompt(
        question=record["question"],
        choices=record.get("choices"),
        prompt_version="v1",
    )
    numeric_answer = normalize_numeric_answer(record["answer"])
    assistant_response = build_assistant_response(record.get("solution"), numeric_answer)

    return {
        "id": record["id"],
        "image_path": record["image_path"],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": record["image_path"]},
                    {"type": "text", "text": prompt},
                ],
            },
            {
                "role": "assistant",
                "content": assistant_response,
            },
        ],
        "metadata": {
            "source_dataset": record.get("dataset"),
            "source_split": record.get("split"),
            "source_id": record.get("id"),
            "answer": record.get("answer"),
            "answer_type": record.get("answer_type"),
            "source_metadata": record.get("metadata", {}),
        },
    }


def build_assistant_response(solution: str | None, numeric_answer: str) -> str:
    reasoning = clean_solution_text(solution)
    if not reasoning:
        reasoning = FALLBACK_REASONING

    reasoning = remove_existing_answer_tags(reasoning)
    reasoning = reasoning.strip()
    final_line = f"<answer>{numeric_answer}</answer>"
    if reasoning:
        return f"{reasoning}\n{final_line}"
    return final_line


def clean_solution_text(solution: str | None, max_chars: int = 1200) -> str:
    if solution is None:
        return ""

    text = str(solution).strip()
    if not text:
        return ""

    text = TRAILING_CHOICE_RE.sub("", text).strip()
    text = re.sub(r"\s+", " ", text)
    if len(text) > max_chars:
        text = text[:max_chars].rstrip()
    return text


def remove_existing_answer_tags(text: str) -> str:
    return ANSWER_TAG_RE.sub("", text).strip()


def normalize_numeric_answer(answer: Any) -> str:
    normalized = normalize_answer(str(answer))
    if not normalized:
        raise ValueError("Numeric answer is empty after normalization")
    if re.fullmatch(r"[A-Da-d]", normalized):
        raise ValueError(f"Numeric answer must not be a choice letter: {normalized}")
    return normalized


def validate_sft_sample(sample: dict[str, Any]) -> None:
    image_path = Path(sample["image_path"])
    if not image_path.exists():
        raise FileNotFoundError(f"Missing SFT image path: {image_path}")

    assistant_response = sample["messages"][1]["content"]
    if "<answer>" not in assistant_response or "</answer>" not in assistant_response:
        raise ValueError(f"SFT sample is missing answer tag: {sample['id']}")

    answer = sample["metadata"]["answer"]
    numeric_answer = normalize_numeric_answer(answer)
    tagged_answer = extract_last_answer_tag(assistant_response)
    if not tagged_answer or not numeric_match(tagged_answer, numeric_answer):
        raise ValueError(f"SFT final answer tag does not match gold answer: {sample['id']}")


def extract_last_answer_tag(text: str) -> str | None:
    matches = list(ANSWER_TAG_RE.finditer(text))
    if not matches:
        return None
    tagged = matches[-1].group(0)
    return re.sub(r"</?answer>", "", tagged, flags=re.IGNORECASE).strip()


def average(values: Any) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def write_sft_preview(path: Path, samples: list[dict[str, Any]], limit: int = 3) -> None:
    lines = ["# SFT Data Preview", ""]
    for sample in samples[:limit]:
        user_text = sample["messages"][0]["content"][1]["text"]
        assistant_text = sample["messages"][1]["content"]
        lines.extend(
            [
                f"## {sample['id']}",
                "",
                f"- image_path: `{sample['image_path']}`",
                "",
                "**User Prompt**",
                "",
                "```text",
                user_text,
                "```",
                "",
                "**Assistant Response**",
                "",
                "```text",
                assistant_text,
                "```",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
