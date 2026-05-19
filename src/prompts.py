"""Prompt builders for VisRLVR evaluation and training stages."""

from __future__ import annotations


GEOQA_ZERO_SHOT_INSTRUCTION = (
    "请根据题目和图像解答几何问题。给出简短推理，并把最终数值答案放在 <answer>...</answer> 中。"
)


def format_choices(choices: list[str] | None) -> str:
    if not choices:
        return ""

    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    lines = []
    for index, choice in enumerate(choices):
        label = labels[index] if index < len(labels) else str(index + 1)
        lines.append(f"{label}. {choice}")
    return "\n".join(lines)


def build_geoqa_zero_shot_prompt(
    question: str,
    choices: list[str] | None,
    instruction: str = GEOQA_ZERO_SHOT_INSTRUCTION,
) -> str:
    prompt_parts = [instruction.strip(), "", f"题目：{question.strip()}"]
    choice_text = format_choices(choices)
    if choice_text:
        prompt_parts.extend(["", f"选项：\n{choice_text}"])
    return "\n".join(prompt_parts).strip()
