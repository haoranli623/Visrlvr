"""LoRA/QLoRA SFT training pipeline for Qwen2.5-VL."""

from __future__ import annotations

import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset


class SFTJsonlDataset(Dataset):
    """Small JSONL dataset wrapper for Qwen-style SFT message records."""

    def __init__(self, path: Path, max_samples: int | None = None) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Missing SFT data file: {path}")
        self.records = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    self.records.append(json.loads(line))
        if max_samples is not None:
            self.records = self.records[:max_samples]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


@dataclass
class QwenVLSFTDataCollator:
    """Build multimodal Qwen2.5-VL training batches from chat-style records."""

    processor: Any
    root_dir: Path

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        from qwen_vl_utils import process_vision_info

        conversations = [self._load_conversation(example) for example in examples]
        texts = [
            self.processor.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=False,
            )
            for conversation in conversations
        ]
        image_inputs, video_inputs = process_vision_info(conversations)
        batch = self.processor(
            text=texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        labels = batch["input_ids"].clone()
        pad_token_id = self.processor.tokenizer.pad_token_id
        if pad_token_id is not None:
            labels[labels == pad_token_id] = -100

        # TODO: switch to assistant-only label masking once the exact Qwen2.5-VL
        # chat-template token boundaries are validated. For the smoke pipeline,
        # standard causal labels with padding masked are simpler and correct.
        batch["labels"] = labels
        return batch

    def _load_conversation(self, example: dict[str, Any]) -> list[dict[str, Any]]:
        messages = example["messages"]
        conversation = []
        for message in messages:
            if message["role"] == "user":
                content = []
                for item in message["content"]:
                    if item["type"] == "image":
                        content.append(
                            {
                                "type": "image",
                                "image": self._load_image(Path(item["image"])),
                            }
                        )
                    else:
                        content.append(item)
                conversation.append({"role": "user", "content": content})
            else:
                conversation.append({"role": message["role"], "content": message["content"]})
        return conversation

    def _load_image(self, path: Path) -> Image.Image:
        image_path = path if path.is_absolute() else self.root_dir / path
        if not image_path.exists():
            raise FileNotFoundError(f"Missing SFT image file: {image_path}")
        with Image.open(image_path) as image:
            return image.convert("RGB")


def run_sft_training(config_path: Path, root_dir: Path) -> None:
    config = load_yaml(config_path)
    train_config = dict(config["training"])
    model_config = dict(config["model"])
    distributed_info = get_distributed_info()
    print_distributed_info(distributed_info)
    if distributed_info["is_distributed"]:
        model_config["device_map"] = None
        print("Distributed training detected; forcing model device_map=None.")

    lora_config = dict(config["lora"])
    lora_config["use_qlora"] = bool(
        lora_config.get("use_qlora", False) or model_config.get("use_qlora", False)
    )
    data_config = config["data"]
    if train_config.get("deepspeed"):
        train_config["deepspeed"] = str(resolve_path(root_dir, Path(train_config["deepspeed"])))

    output_dir = resolve_path(root_dir, Path(train_config["output_dir"]))
    logging_dir = resolve_path(root_dir, Path(train_config.get("logging_dir", "logs/sft")))
    output_dir.mkdir(parents=True, exist_ok=True)
    logging_dir.mkdir(parents=True, exist_ok=True)

    try:
        model, processor = load_model_and_processor(model_config)
        if model_config.get("freeze_vision_tower", True):
            freeze_vision_tower(model)
        if train_config.get("gradient_checkpointing", True):
            model.config.use_cache = False
            model.gradient_checkpointing_enable()
        model = attach_lora(model, lora_config)

        train_dataset = SFTJsonlDataset(
            resolve_path(root_dir, Path(data_config["train_path"])),
            max_samples=data_config.get("max_train_samples"),
        )
        eval_dataset = SFTJsonlDataset(
            resolve_path(root_dir, Path(data_config["eval_path"])),
            max_samples=data_config.get("max_eval_samples"),
        )
        collator = QwenVLSFTDataCollator(processor=processor, root_dir=root_dir)

        trainer = build_trainer(
            model=model,
            processor=processor,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=collator,
            train_config=train_config,
            output_dir=output_dir,
            logging_dir=logging_dir,
        )
        trainer.train()

        final_dir = output_dir / "final_adapter"
        trainer.save_model(str(final_dir))
        if trainer.is_world_process_zero():
            processor.save_pretrained(str(final_dir))
            print(f"Saved final LoRA adapter to {final_dir}")
    except Exception as exc:
        if is_cuda_oom(exc):
            print_cuda_oom_help()
        raise


def load_model_and_processor(model_config: dict[str, Any]) -> tuple[Any, Any]:
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    model_name = model_config["model_name"]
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
    if model_config.get("use_qlora", False):
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )

    processor = AutoProcessor.from_pretrained(
        model_name,
        max_pixels=max_pixels,
        trust_remote_code=True,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, **model_kwargs)
    return model, processor


def attach_lora(model: Any, lora_config: dict[str, Any]) -> Any:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if lora_config.get("use_qlora", False):
        model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=int(lora_config.get("lora_rank", 32)),
        lora_alpha=int(lora_config.get("lora_alpha", 64)),
        lora_dropout=float(lora_config.get("lora_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=lora_config.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model


def freeze_vision_tower(model: Any) -> None:
    frozen = 0
    for name, parameter in model.named_parameters():
        if any(token in name.lower() for token in ["visual", "vision", "vision_tower"]):
            parameter.requires_grad = False
            frozen += parameter.numel()
    print(f"Frozen vision parameters: {frozen}")


def build_trainer(
    model: Any,
    processor: Any,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    data_collator: Any,
    train_config: dict[str, Any],
    output_dir: Path,
    logging_dir: Path,
) -> Any:
    from transformers import Trainer, TrainingArguments

    report_to = train_config.get("report_to", "none")
    report_to_value = [] if report_to in {"none", None} else [report_to]
    configure_wandb(train_config, report_to)
    deepspeed_path = train_config.get("deepspeed")

    kwargs = {
        "output_dir": str(output_dir),
        "logging_dir": str(logging_dir),
        "max_steps": int(train_config.get("max_steps", -1)),
        "num_train_epochs": float(train_config.get("num_train_epochs", 1)),
        "per_device_train_batch_size": int(train_config.get("per_device_train_batch_size", 1)),
        "per_device_eval_batch_size": int(train_config.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": int(train_config.get("gradient_accumulation_steps", 1)),
        "learning_rate": float(train_config.get("learning_rate", 2e-4)),
        "weight_decay": float(train_config.get("weight_decay", 0.0)),
        "warmup_ratio": float(train_config.get("warmup_ratio", 0.03)),
        "logging_steps": int(train_config.get("logging_steps", 1)),
        "save_steps": int(train_config.get("save_steps", 50)),
        "eval_steps": int(train_config.get("eval_steps", 50)),
        "save_total_limit": int(train_config.get("save_total_limit", 2)),
        "gradient_checkpointing": bool(train_config.get("gradient_checkpointing", True)),
        "remove_unused_columns": False,
        "report_to": report_to_value,
        "bf16": should_use_bf16(train_config.get("bf16", "auto")),
        "fp16": should_use_fp16(train_config.get("fp16", False)),
        "dataloader_num_workers": int(train_config.get("dataloader_num_workers", 0)),
    }
    if train_config.get("run_name"):
        kwargs["run_name"] = str(train_config["run_name"])
    if deepspeed_path:
        kwargs["deepspeed"] = deepspeed_path

    args_signature = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in args_signature:
        kwargs["eval_strategy"] = train_config.get("eval_strategy", "steps")
        kwargs["save_strategy"] = train_config.get("save_strategy", "steps")
    else:
        kwargs["evaluation_strategy"] = train_config.get("eval_strategy", "steps")
        kwargs["save_strategy"] = train_config.get("save_strategy", "steps")

    training_args = TrainingArguments(
        **{key: value for key, value in kwargs.items() if key in args_signature}
    )
    disable_trainer_dataparallel(training_args)

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": data_collator,
    }
    trainer_signature = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_signature:
        trainer_kwargs["processing_class"] = processor
    elif "tokenizer" in trainer_signature:
        trainer_kwargs["tokenizer"] = processor.tokenizer
    return Trainer(**trainer_kwargs)


def disable_trainer_dataparallel(training_args: Any) -> None:
    if is_distributed_training():
        return
    if getattr(training_args, "n_gpu", 0) > 1 and hasattr(training_args, "_n_gpu"):
        training_args._n_gpu = 1
        print("Forcing TrainingArguments n_gpu=1 to avoid torch.nn.DataParallel.")


def configure_wandb(train_config: dict[str, Any], report_to: Any) -> None:
    if report_to != "wandb":
        return

    wandb_project = train_config.get("wandb_project")
    run_name = train_config.get("run_name")
    if wandb_project:
        os.environ["WANDB_PROJECT"] = str(wandb_project)
    if run_name:
        os.environ["WANDB_NAME"] = str(run_name)

    print(f"W&B project: {os.environ.get('WANDB_PROJECT', '(wandb default)')}")
    print(f"W&B run name: {os.environ.get('WANDB_NAME', '(wandb default)')}")


def get_distributed_info() -> dict[str, Any]:
    world_size = get_int_env("WORLD_SIZE", 1)
    local_rank = get_int_env("LOCAL_RANK", None)
    rank = get_int_env("RANK", 0)
    return {
        "world_size": world_size,
        "local_rank": local_rank,
        "rank": rank,
        "is_distributed": world_size > 1 or local_rank is not None,
    }


def print_distributed_info(info: dict[str, Any]) -> None:
    print(f"WORLD_SIZE: {info['world_size']}")
    print(f"LOCAL_RANK: {info['local_rank']}")
    print(f"RANK: {info['rank']}")


def is_distributed_training() -> bool:
    return get_distributed_info()["is_distributed"]


def get_int_env(name: str, default: int | None) -> int | None:
    value = os.environ.get(name)
    if value in {None, ""}:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def should_use_bf16(value: Any) -> bool:
    if value == "auto":
        return torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    return bool(value)


def should_use_fp16(value: Any) -> bool:
    if value == "auto":
        return torch.cuda.is_available() and not torch.cuda.is_bf16_supported()
    return bool(value)


def get_torch_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "auto":
        if not torch.cuda.is_available():
            return torch.float32
        return torch.bfloat16 if should_use_bf16("auto") else torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {dtype_name}")


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_path(root_dir: Path, path: Path) -> Path:
    return path if path.is_absolute() else root_dir / path


def is_cuda_oom(error: BaseException) -> bool:
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    message = str(error).lower()
    return "cuda" in message and "out of memory" in message


def print_cuda_oom_help() -> None:
    print("CUDA OOM during SFT training.")
    print("Suggestions:")
    print("- reduce max_pixels in the SFT config")
    print("- reduce per_device_train_batch_size or max_steps")
    print("- increase gradient_accumulation_steps")
    print("- enable use_qlora: true")
    print("- use the DeepSpeed ZeRO-2 config with multiple GPUs")
