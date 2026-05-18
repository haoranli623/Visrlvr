"""Unified data schema for VisRLVR datasets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


DatasetName = Literal["geoqa", "mathvista"]
SplitName = Literal["train", "dev", "test", "ood"]
AnswerType = Literal["numeric", "choice", "expression", "unknown"]


@dataclass
class UnifiedExample:
    """Canonical JSONL record used by VisRLVR data and evaluation code."""

    id: str
    dataset: DatasetName
    split: SplitName
    image_path: str | None
    question: str
    choices: list[str] | None
    answer: str
    answer_type: AnswerType
    solution: str | None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        validate_example(self)
        return asdict(self)


REQUIRED_KEYS = {
    "id",
    "dataset",
    "split",
    "image_path",
    "question",
    "choices",
    "answer",
    "answer_type",
    "solution",
    "metadata",
}


def infer_answer_type(answer: str | None, choices: list[str] | None = None) -> AnswerType:
    """Infer a coarse answer type from a normalized answer string."""

    if answer is None:
        return "unknown"

    value = str(answer).strip()
    if not value:
        return "unknown"

    if choices:
        normalized_choices = {choice.strip().lower() for choice in choices}
        if value.lower() in normalized_choices:
            return "choice"
        if len(value) == 1 and value.upper() in {"A", "B", "C", "D", "E", "F"}:
            return "choice"

    try:
        float(value.replace(",", ""))
        return "numeric"
    except ValueError:
        pass

    expression_markers = ["=", "+", "-", "*", "/", "^", "sqrt", "sin", "cos", "tan", "pi"]
    if any(marker in value.lower() for marker in expression_markers):
        return "expression"

    return "unknown"


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_optional_text(value: Any) -> str | None:
    text = normalize_text(value)
    return text if text else None


def normalize_choices(value: Any) -> list[str] | None:
    """Normalize common choice encodings into a list of strings."""

    if value is None:
        return None

    if isinstance(value, list):
        choices = [normalize_text(item) for item in value if normalize_text(item)]
        return choices or None

    if isinstance(value, dict):
        ordered_items = sorted(value.items(), key=lambda item: str(item[0]))
        choices = [normalize_text(item[1]) for item in ordered_items if normalize_text(item[1])]
        return choices or None

    text = normalize_text(value)
    if not text:
        return None

    for separator in ["|||", "\t", "\n", ";"]:
        if separator in text:
            choices = [part.strip() for part in text.split(separator) if part.strip()]
            return choices or None

    return [text]


def validate_example(example: UnifiedExample | dict[str, Any]) -> None:
    """Raise ValueError if an example violates the unified schema."""

    data = asdict(example) if isinstance(example, UnifiedExample) else example
    keys = set(data)
    missing = REQUIRED_KEYS - keys
    extra = keys - REQUIRED_KEYS
    if missing:
        raise ValueError(f"Missing schema keys: {sorted(missing)}")
    if extra:
        raise ValueError(f"Unexpected schema keys: {sorted(extra)}")

    if data["dataset"] not in {"geoqa", "mathvista"}:
        raise ValueError(f"Invalid dataset: {data['dataset']}")
    if data["split"] not in {"train", "dev", "test", "ood"}:
        raise ValueError(f"Invalid split: {data['split']}")
    if data["answer_type"] not in {"numeric", "choice", "expression", "unknown"}:
        raise ValueError(f"Invalid answer_type: {data['answer_type']}")

    for key in ["id", "question", "answer"]:
        if not isinstance(data[key], str) or not data[key].strip():
            raise ValueError(f"Field '{key}' must be a non-empty string")

    if data["image_path"] is not None and not isinstance(data["image_path"], str):
        raise ValueError("Field 'image_path' must be a string or null")
    if data["choices"] is not None:
        if not isinstance(data["choices"], list) or not all(
            isinstance(item, str) for item in data["choices"]
        ):
            raise ValueError("Field 'choices' must be a list of strings or null")
    if data["solution"] is not None and not isinstance(data["solution"], str):
        raise ValueError("Field 'solution' must be a string or null")
    if not isinstance(data["metadata"], dict):
        raise ValueError("Field 'metadata' must be a dict")
