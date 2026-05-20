"""Prompt builders for VisRLVR evaluation and training stages."""

from __future__ import annotations


GEOQA_ZERO_SHOT_INSTRUCTION = (
    "请根据题目和图像解答几何问题。给出简短推理，并把最终数值答案放在 <answer>...</answer> 中。"
)

GEOQA_ZERO_SHOT_V2_INSTRUCTION = (
    "请根据题目和图像解答几何问题。给出简短推理，并把最终数值答案放在 <answer>...</answer> 中。\n"
    "最终答案必须是数值，不要只写 A/B/C/D。\n"
    "最后一行必须使用 <answer>数值</answer>。\n"
    "如果选项中有单位或角度符号，只输出数值本身，例如 <answer>40</answer>，不要输出 <answer>B</answer>。"
)

GEOQA_ZERO_SHOT_INSTRUCTIONS = {
    "v1": GEOQA_ZERO_SHOT_INSTRUCTION,
    "v2": GEOQA_ZERO_SHOT_V2_INSTRUCTION,
}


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
    prompt_version: str = "v1",
) -> str:
    if prompt_version not in GEOQA_ZERO_SHOT_INSTRUCTIONS:
        raise ValueError(f"Unsupported GeoQA zero-shot prompt version: {prompt_version}")

    instruction = GEOQA_ZERO_SHOT_INSTRUCTIONS[prompt_version]
    prompt_parts = [instruction.strip(), "", f"题目：{question.strip()}"]
    choice_text = format_choices(choices)
    if choice_text:
        prompt_parts.extend(["", f"选项：\n{choice_text}"])
    return "\n".join(prompt_parts).strip()
