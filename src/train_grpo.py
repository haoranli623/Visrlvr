"""GRPO/RLVR smoke training pipeline for Qwen2.5-VL on GeoQA."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset

from src.prompts import build_geoqa_zero_shot_prompt
from src.rewards import correctness_reward, format_reward, length_penalty, total_reward
from src.train_sft import (
    configure_wandb,
    disable_trainer_dataparallel,
    freeze_vision_tower,
    get_distributed_info,
    get_torch_dtype,
    is_cuda_oom,
    print_distributed_info,
    should_use_bf16,
    should_use_fp16,
)


class GeoQAGRPOPromptDataset(Dataset):
    """GeoQA prompt dataset for multimodal GRPOTrainer."""

    def __init__(
        self,
        path: Path,
        root_dir: Path,
        max_samples: int | None = None,
        prompt_version: str = "v1",
    ) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Missing GeoQA processed JSONL file: {path}")
        self.root_dir = root_dir
        self.prompt_version = prompt_version
        self.records = read_jsonl(path)
        if max_samples is not None:
            self.records = self.records[:max_samples]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        prompt_text = build_geoqa_zero_shot_prompt(
            question=record["question"],
            choices=record.get("choices"),
            prompt_version=self.prompt_version,
        )
        image_path = resolve_path(self.root_dir, Path(record["image_path"]))
        return {
            "id": record["id"],
            "prompt": [{"role": "user", "content": prompt_text}],
            "image": load_image(image_path),
            "gold_answer": str(record["answer"]),
            "question": record["question"],
            "choices": record.get("choices"),
        }


def run_grpo_training(config_path: Path, root_dir: Path) -> None:
    config = load_yaml(config_path)
    model_config = dict(config["model"])
    data_config = dict(config["data"])
    train_config = dict(config["training"])

    distributed_info = get_distributed_info()
    print_distributed_info(distributed_info)
    if distributed_info["is_distributed"]:
        model_config["device_map"] = None
        print("Distributed training detected; forcing model device_map=None.")

    if train_config.get("deepspeed"):
        train_config["deepspeed"] = str(resolve_path(root_dir, Path(train_config["deepspeed"])))

    output_dir = resolve_path(root_dir, Path(train_config["output_dir"]))
    logging_dir = resolve_path(root_dir, Path(train_config.get("logging_dir", "logs/grpo")))
    output_dir.mkdir(parents=True, exist_ok=True)
    logging_dir.mkdir(parents=True, exist_ok=True)

    try:
        grpo_trainer_cls, grpo_config_cls = load_trl_grpo_classes()
        model, processor = load_model_and_processor(model_config, root_dir=root_dir)
        if model_config.get("freeze_vision_tower", True):
            freeze_vision_tower(model)
        if train_config.get("gradient_checkpointing", True):
            model.config.use_cache = False
            model.gradient_checkpointing_enable()

        train_dataset = GeoQAGRPOPromptDataset(
            path=resolve_path(root_dir, Path(data_config["train_path"])),
            root_dir=root_dir,
            max_samples=data_config.get("max_train_samples"),
            prompt_version=data_config.get("prompt_version", "v1"),
        )
        print(f"Loaded {len(train_dataset)} GeoQA GRPO training prompts.")

        grpo_args = build_grpo_config(
            grpo_config_cls=grpo_config_cls,
            train_config=train_config,
            output_dir=output_dir,
            logging_dir=logging_dir,
        )
        disable_trainer_dataparallel(grpo_args)

        trainer = grpo_trainer_cls(
            model=model,
            reward_funcs=visrlvr_total_reward,
            args=grpo_args,
            train_dataset=train_dataset,
            processing_class=processor,
        )
        trainer.train()

        final_dir = output_dir / "final_adapter"
        trainer.save_model(str(final_dir))
        if trainer.is_world_process_zero():
            processor.save_pretrained(str(final_dir))
            print(f"Saved final GRPO LoRA adapter to {final_dir}")
    except Exception as exc:
        if is_cuda_oom(exc):
            print_cuda_oom_help()
        raise


def load_trl_grpo_classes() -> tuple[Any, Any]:
    try:
        import transformers

        transformers.is_trackio_available = lambda: False
        if hasattr(transformers, "utils") and not hasattr(transformers.utils, "is_rich_available"):
            transformers.utils.is_rich_available = lambda: False

        try:
            from trl.trainer.base_config import _BaseConfig

            if not hasattr(_BaseConfig, "_VALID_DICT_FIELDS"):
                _BaseConfig._VALID_DICT_FIELDS = []
        except Exception:
            pass

        from trl import GRPOConfig, GRPOTrainer

        return GRPOTrainer, GRPOConfig
    except Exception as exc:
        raise ImportError(
            "Could not import TRL GRPOTrainer/GRPOConfig. This usually means the installed "
            "trl and transformers versions are incompatible. In this environment, TRL may need "
            "a Transformers version that exposes newer helper APIs. Verify with "
            "`python -c \"from trl import GRPOTrainer, GRPOConfig\"` after aligning versions."
        ) from exc


def load_model_and_processor(model_config: dict[str, Any], root_dir: Path) -> tuple[Any, Any]:
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model_name = model_config["model_name"]
    adapter_path = resolve_path(root_dir, Path(model_config["adapter_path"]))
    if not adapter_path.exists():
        raise FileNotFoundError(f"Missing SFT adapter directory: {adapter_path}")

    max_pixels = int(model_config.get("max_pixels", 401408))
    torch_dtype = get_torch_dtype(model_config.get("torch_dtype", "auto"))

    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }
    if model_config.get("device_map"):
        model_kwargs["device_map"] = model_config["device_map"]
    if not model_config.get("use_flash_attention", False):
        model_kwargs["attn_implementation"] = "eager"
    else:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    processor = AutoProcessor.from_pretrained(
        model_name,
        max_pixels=max_pixels,
        trust_remote_code=True,
    )
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token

    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, **model_kwargs)
    model = PeftModel.from_pretrained(
        base_model,
        str(adapter_path),
        is_trainable=True,
    )
    model.print_trainable_parameters()
    return model, processor


def build_grpo_config(
    grpo_config_cls: Any,
    train_config: dict[str, Any],
    output_dir: Path,
    logging_dir: Path,
) -> Any:
    report_to = train_config.get("report_to", "none")
    configure_wandb(train_config, report_to)
    report_to_value = [] if report_to in {"none", None} else [report_to]

    kwargs = {
        "output_dir": str(output_dir),
        "logging_dir": str(logging_dir),
        "max_steps": int(train_config.get("max_steps", 5)),
        "per_device_train_batch_size": int(train_config.get("per_device_train_batch_size", 1)),
        "gradient_accumulation_steps": int(train_config.get("gradient_accumulation_steps", 1)),
        "learning_rate": float(train_config.get("learning_rate", 5e-7)),
        "logging_steps": int(train_config.get("logging_steps", 1)),
        "save_steps": int(train_config.get("save_steps", 5)),
        "save_total_limit": int(train_config.get("save_total_limit", 1)),
        "gradient_checkpointing": bool(train_config.get("gradient_checkpointing", True)),
        "remove_unused_columns": False,
        "report_to": report_to_value,
        "bf16": should_use_bf16(train_config.get("bf16", "auto")),
        "fp16": should_use_fp16(train_config.get("fp16", False)),
        "dataloader_num_workers": int(train_config.get("dataloader_num_workers", 0)),
        "num_generations": int(train_config.get("num_generations", 2)),
        "max_prompt_length": int(train_config.get("max_prompt_length", 1024)),
        "max_completion_length": int(train_config.get("max_completion_length", 256)),
        "temperature": float(train_config.get("temperature", 0.8)),
        "generation_kwargs": {"do_sample": True},
    }
    if train_config.get("run_name"):
        kwargs["run_name"] = str(train_config["run_name"])
    if train_config.get("deepspeed"):
        kwargs["deepspeed"] = train_config["deepspeed"]
    if train_config.get("save_strategy"):
        kwargs["save_strategy"] = train_config["save_strategy"]
    if train_config.get("eval_strategy"):
        kwargs["eval_strategy"] = train_config["eval_strategy"]

    if "steps_per_generation" not in train_config and "generation_batch_size" not in train_config:
        kwargs["steps_per_generation"] = int(train_config.get("num_generations", 2))
    if train_config.get("steps_per_generation") is not None:
        kwargs["steps_per_generation"] = int(train_config["steps_per_generation"])
    if train_config.get("generation_batch_size") is not None:
        kwargs["generation_batch_size"] = int(train_config["generation_batch_size"])

    args_signature = inspect.signature(grpo_config_cls.__init__).parameters
    filtered_kwargs = {key: value for key, value in kwargs.items() if key in args_signature}
    ignored = sorted(set(kwargs) - set(filtered_kwargs))
    if ignored:
        print(f"GRPOConfig does not support these config keys; ignoring: {ignored}")
    return grpo_config_cls(**filtered_kwargs)


def visrlvr_total_reward(
    prompts: list[Any],
    completions: list[Any],
    gold_answer: list[str] | None = None,
    gold_answers: list[str] | None = None,
    log_metric: Any | None = None,
    **kwargs: Any,
) -> list[float]:
    del prompts, kwargs
    answers = gold_answer if gold_answer is not None else gold_answers
    if answers is None:
        raise ValueError("GRPO reward requires a gold_answer column in the dataset.")

    completion_texts = [completion_to_text(completion) for completion in completions]
    answer_texts = [str(answer) for answer in answers]

    rewards = total_reward(completion_texts, answer_texts)
    correctness = correctness_reward(completion_texts, answer_texts)
    formatting = format_reward(completion_texts)
    length = length_penalty(completion_texts)

    if log_metric is not None:
        log_metric("reward_mean", mean(rewards))
        log_metric("correctness_reward_mean", mean(correctness))
        log_metric("format_reward_mean", mean(formatting))
        log_metric("length_penalty_mean", mean(length))
    return rewards


def completion_to_text(completion: Any) -> str:
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return content_to_text(completion.get("content", ""))
    if isinstance(completion, list):
        return "\n".join(completion_to_text(item) for item in completion)
    return str(completion)


def content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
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


def load_image(path: Path) -> Image.Image:
    if not path.exists():
        raise FileNotFoundError(f"Missing GeoQA image file: {path}")
    with Image.open(path) as image:
        return image.convert("RGB")


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_path(root_dir: Path, path: Path) -> Path:
    return path if path.is_absolute() else root_dir / path


def print_cuda_oom_help() -> None:
    print("CUDA OOM during GRPO smoke training.")
    print("Suggestions:")
    print("- reduce max_pixels in the GRPO config")
    print("- reduce max_completion_length")
    print("- reduce num_generations")
    print("- reduce max_train_samples for smoke tests")
    print("- use accelerate/DeepSpeed for multi-GPU runs")
