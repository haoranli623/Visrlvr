"""Train-only hard subset mining for GRPO/RLVR on GeoQA."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from PIL import Image

from src.model_utils import get_model_input_device, is_cuda_oom
from src.prompts import build_geoqa_zero_shot_prompt
from src.rewards import correctness_reward, format_reward, length_penalty
from src.train_sft import get_distributed_info, get_torch_dtype, print_distributed_info
from src.verifier import verify_answer


def run_hard_subset_mining(
    config_path: Path,
    root_dir: Path,
    num_shards: int | None = None,
    shard_id: int | None = None,
    output_suffix: str | None = None,
) -> None:
    config = load_yaml(config_path)
    if num_shards is not None:
        config["num_shards"] = num_shards
    if shard_id is not None:
        config["shard_id"] = shard_id
    if output_suffix is not None:
        config["output_suffix"] = output_suffix

    split = config.get("split", "train")
    if split != "train":
        raise ValueError("Hard subset mining must use split: train. Do not mine from dev/test.")
    validate_shard_args(int(config.get("num_shards", 1)), int(config.get("shard_id", 0)))

    input_path = resolve_path(root_dir, Path(config.get("input_path", "data/processed/geoqa_train.jsonl")))
    output_rollouts = build_output_path(root_dir, Path(config["output_rollouts"]), config)
    output_subset = build_output_path(root_dir, Path(config["output_subset"]), config)
    output_summary = build_output_path(root_dir, Path(config["output_summary"]), config)
    for path in [output_rollouts, output_subset, output_summary]:
        path.parent.mkdir(parents=True, exist_ok=True)

    records = read_jsonl(input_path)
    max_samples = config.get("max_samples")
    if max_samples is not None:
        records = records[: int(max_samples)]
    indexed_records = list(enumerate(records))
    original_total_samples = len(indexed_records)
    num_shards_value = int(config.get("num_shards", 1))
    shard_id_value = int(config.get("shard_id", 0))
    if num_shards_value > 1:
        indexed_records = [
            (original_index, record)
            for original_index, record in indexed_records
            if original_index % num_shards_value == shard_id_value
        ]

    distributed_info = get_distributed_info()
    print_distributed_info(distributed_info)
    if distributed_info["is_distributed"]:
        print("Distributed environment detected; forcing model device_map=None for mining.")

    print(f"Loading SFT adapter for train-only hard mining from {config['adapter_path']}...")
    model, processor = load_model_and_processor(config, root_dir=root_dir)
    print(f"Loaded {config['model_name']} with adapter {config['adapter_path']}.")
    print(
        f"Mining {len(indexed_records)} train samples with num_generations={config['num_generations']} "
        f"(shard {shard_id_value}/{num_shards_value}, original_total={original_total_samples})."
    )

    kept_records = []
    rollout_summaries = []
    started_at = time.time()
    try:
        with output_rollouts.open("w", encoding="utf-8") as rollout_handle:
            for index, (original_index, record) in enumerate(indexed_records, start=1):
                result = mine_one_sample(
                    record=record,
                    original_index=original_index,
                    model=model,
                    processor=processor,
                    root_dir=root_dir,
                    num_generations=int(config["num_generations"]),
                    temperature=float(config["temperature"]),
                    max_new_tokens=int(config["max_new_tokens"]),
                    prompt_version=config.get("prompt_version", "v1"),
                )
                rollout_handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                rollout_summaries.append(result)
                if is_hard_sample(result):
                    kept_records.append(build_subset_record(record, result, config, original_index))

                if index == 1 or index % 25 == 0 or index == len(indexed_records):
                    print(
                        f"[hard mining shard {shard_id_value}/{num_shards_value}] "
                        f"{index}/{len(indexed_records)} "
                        f"kept={len(kept_records)} last_std={result['group_reward_std']:.4f} "
                        f"last_correct_rate={result['group_correct_rate']:.4f}"
                    )
    except Exception as exc:
        if is_cuda_oom(exc):
            print_cuda_oom_help()
        raise

    write_jsonl(output_subset, kept_records)
    summary = build_summary(
        rollout_summaries=rollout_summaries,
        kept_count=len(kept_records),
        config=config,
        elapsed_seconds=time.time() - started_at,
        original_total_samples=original_total_samples,
    )
    write_json(output_summary, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote rollouts to {display_path(output_rollouts, root_dir)}")
    print(f"Wrote hard subset to {display_path(output_subset, root_dir)}")
    print(f"Wrote summary to {display_path(output_summary, root_dir)}")


def mine_one_sample(
    record: dict[str, Any],
    original_index: int,
    model: Any,
    processor: Any,
    root_dir: Path,
    num_generations: int,
    temperature: float,
    max_new_tokens: int,
    prompt_version: str,
) -> dict[str, Any]:
    prompt = build_geoqa_zero_shot_prompt(
        question=record["question"],
        choices=record.get("choices"),
        prompt_version=prompt_version,
    )
    image = load_image(resolve_path(root_dir, Path(record["image_path"])))
    completions = generate_completions(
        model=model,
        processor=processor,
        image=image,
        prompt=prompt,
        num_generations=num_generations,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
    )
    gold_answer = str(record["answer"])
    correctness = correctness_reward(completions, [gold_answer] * len(completions))
    formatting = format_reward(completions)
    length_scores = length_penalty(completions)
    rewards = [
        correct + fmt + length
        for correct, fmt, length in zip(correctness, formatting, length_scores, strict=True)
    ]
    verifier_results = [verify_answer(completion, gold_answer) for completion in completions]
    completion_rows = []
    for completion, reward, correct, fmt, length_score, verifier_result in zip(
        completions,
        rewards,
        correctness,
        formatting,
        length_scores,
        verifier_results,
        strict=True,
    ):
        completion_rows.append(
            {
                "completion": completion,
                "pred_answer": verifier_result["pred_answer"],
                "is_correct": verifier_result["is_correct"],
                "match_type": verifier_result["match_type"],
                "verifier_error": verifier_result["error"],
                "reward": reward,
                "correctness_reward": correct,
                "format_reward": fmt,
                "length_penalty": length_score,
                "completion_chars": len(completion),
            }
        )

    reward_mean = mean(rewards)
    reward_std = population_std(rewards)
    correct_rate = mean(correctness)
    return {
        "id": record["id"],
        "original_index": original_index,
        "dataset": record.get("dataset", "geoqa"),
        "split": record.get("split", "train"),
        "image_path": record.get("image_path"),
        "question": record.get("question"),
        "choices": record.get("choices"),
        "gold_answer": gold_answer,
        "prompt": prompt,
        "reward_list": rewards,
        "correctness_list": correctness,
        "format_list": formatting,
        "group_reward_mean": reward_mean,
        "group_reward_std": reward_std,
        "group_correct_rate": correct_rate,
        "avg_completion_chars": mean([len(completion) for completion in completions]),
        "is_hard": reward_std > 0.0 or 0.0 < correct_rate < 1.0,
        "completions": completion_rows,
    }


def generate_completions(
    model: Any,
    processor: Any,
    image: Image.Image,
    prompt: str,
    num_generations: int,
    temperature: float,
    max_new_tokens: int,
) -> list[str]:
    from qwen_vl_utils import process_vision_info

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(get_model_input_device(model))
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "num_return_sequences": num_generations,
    }
    if temperature > 0:
        generation_kwargs["temperature"] = temperature

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **generation_kwargs)

    prompt_length = inputs.input_ids.shape[-1]
    trimmed_ids = generated_ids[:, prompt_length:]
    return processor.batch_decode(
        trimmed_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def load_model_and_processor(config: dict[str, Any], root_dir: Path) -> tuple[Any, Any]:
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    adapter_path = resolve_path(root_dir, Path(config["adapter_path"]))
    if not adapter_path.exists():
        raise FileNotFoundError(f"Missing SFT adapter directory: {adapter_path}")

    model_kwargs: dict[str, Any] = {
        "torch_dtype": get_torch_dtype(config.get("torch_dtype", "auto")),
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }
    if get_distributed_info()["is_distributed"]:
        model_kwargs["device_map"] = None
    elif config.get("device_map"):
        model_kwargs["device_map"] = config["device_map"]

    if not config.get("use_flash_attention", False):
        model_kwargs["attn_implementation"] = "eager"
    else:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    processor = AutoProcessor.from_pretrained(
        config["model_name"],
        max_pixels=int(config.get("max_pixels", 401408)),
        trust_remote_code=True,
    )
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config["model_name"],
        **model_kwargs,
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_path), is_trainable=False)
    model.eval()
    return model, processor


def is_hard_sample(result: dict[str, Any]) -> bool:
    return result["group_reward_std"] > 0.0 or 0.0 < result["group_correct_rate"] < 1.0


def build_subset_record(
    record: dict[str, Any],
    result: dict[str, Any],
    config: dict[str, Any],
    original_index: int,
) -> dict[str, Any]:
    subset_record = dict(record)
    metadata = dict(record.get("metadata") or {})
    metadata.update(
        {
            "hard_group_reward_mean": result["group_reward_mean"],
            "hard_group_reward_std": result["group_reward_std"],
            "hard_group_correct_rate": result["group_correct_rate"],
            "mining_num_generations": int(config["num_generations"]),
            "mining_temperature": float(config["temperature"]),
            "original_index": original_index,
            "mining_num_shards": int(config.get("num_shards", 1)),
            "mining_shard_id": int(config.get("shard_id", 0)),
        }
    )
    subset_record["metadata"] = metadata
    return subset_record


def build_summary(
    rollout_summaries: list[dict[str, Any]],
    kept_count: int,
    config: dict[str, Any],
    elapsed_seconds: float,
    original_total_samples: int | None = None,
) -> dict[str, Any]:
    total = len(rollout_summaries)
    std_positive = sum(result["group_reward_std"] > 0.0 for result in rollout_summaries)
    mixed_correct = sum(0.0 < result["group_correct_rate"] < 1.0 for result in rollout_summaries)
    return {
        "split": config.get("split", "train"),
        "original_total_samples": original_total_samples if original_total_samples is not None else total,
        "total_samples": total,
        "kept_samples": kept_count,
        "keep_rate": kept_count / total if total else 0.0,
        "num_shards": int(config.get("num_shards", 1)),
        "shard_id": int(config.get("shard_id", 0)),
        "output_suffix": config.get("output_suffix"),
        "num_generations": int(config["num_generations"]),
        "temperature": float(config["temperature"]),
        "max_new_tokens": int(config["max_new_tokens"]),
        "reward_std_positive_count": std_positive,
        "mixed_correct_rate_count": mixed_correct,
        "avg_group_reward_mean": mean([result["group_reward_mean"] for result in rollout_summaries]),
        "avg_group_reward_std": mean([result["group_reward_std"] for result in rollout_summaries]),
        "avg_group_correct_rate": mean([result["group_correct_rate"] for result in rollout_summaries]),
        "avg_completion_chars": mean([result["avg_completion_chars"] for result in rollout_summaries]),
        "elapsed_seconds": elapsed_seconds,
    }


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


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def load_image(path: Path) -> Image.Image:
    if not path.exists():
        raise FileNotFoundError(f"Missing GeoQA image file: {path}")
    with Image.open(path) as image:
        return image.convert("RGB")


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def population_std(values: list[float]) -> float:
    if not values:
        return 0.0
    value_mean = mean(values)
    return math.sqrt(sum((value - value_mean) ** 2 for value in values) / len(values))


def resolve_path(root_dir: Path, path: Path) -> Path:
    return path if path.is_absolute() else root_dir / path


def build_output_path(root_dir: Path, path: Path, config: dict[str, Any]) -> Path:
    resolved = resolve_path(root_dir, path)
    suffix_parts = []
    if config.get("output_suffix"):
        suffix_parts.append(str(config["output_suffix"]))
    num_shards = int(config.get("num_shards", 1))
    shard_id = int(config.get("shard_id", 0))
    if num_shards > 1:
        suffix_parts.append(f"shard{shard_id}of{num_shards}")
    if not suffix_parts:
        return resolved
    return resolved.with_name(f"{resolved.stem}_{'_'.join(suffix_parts)}{resolved.suffix}")


def validate_shard_args(num_shards: int, shard_id: int) -> None:
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    if shard_id < 0 or shard_id >= num_shards:
        raise ValueError("shard_id must satisfy 0 <= shard_id < num_shards")


def display_path(path: Path, root_dir: Path) -> str:
    try:
        return str(path.relative_to(root_dir))
    except ValueError:
        return str(path)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def print_cuda_oom_help() -> None:
    print("CUDA OOM during hard subset mining.")
    print("Suggestions:")
    print("- run with CUDA_VISIBLE_DEVICES=0 on a single GPU")
    print("- reduce num_generations")
    print("- reduce max_new_tokens")
    print("- reduce max_pixels")
    print("- reduce max_samples for smoke mining")
