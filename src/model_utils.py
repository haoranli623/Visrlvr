"""Model loading and generation helpers for Qwen2.5-VL evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import yaml


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def get_torch_dtype(dtype_name: str) -> torch.dtype:
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported torch dtype: {dtype_name}")
    if dtype_name == "bfloat16" and not torch.cuda.is_available():
        print("CUDA is not available; falling back from bfloat16 to float32.")
        return torch.float32
    return dtype_map[dtype_name]


def load_qwen25vl_model_and_processor(
    model_config_path: Path,
    max_pixels: int | None = None,
    adapter_path: Path | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load Qwen2.5-VL with the memory-safe project defaults."""

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    config = load_yaml(model_config_path)
    model_name = config["model_name"]
    effective_max_pixels = int(max_pixels or config.get("max_pixels", 401408))

    model_kwargs: dict[str, Any] = {
        "torch_dtype": get_torch_dtype(config.get("torch_dtype", "bfloat16")),
        "device_map": config.get("device_map", "auto"),
        "low_cpu_mem_usage": True,
    }
    if not config.get("use_flash_attention", False):
        model_kwargs["attn_implementation"] = "eager"
    else:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    processor = AutoProcessor.from_pretrained(
        model_name,
        max_pixels=effective_max_pixels,
        trust_remote_code=True,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        trust_remote_code=True,
        **model_kwargs,
    )
    if adapter_path is not None:
        from peft import PeftModel

        if not adapter_path.exists():
            raise FileNotFoundError(f"Missing PEFT adapter directory: {adapter_path}")
        model = PeftModel.from_pretrained(
            model,
            str(adapter_path),
            is_trainable=False,
        )
    model.eval()

    config["max_pixels"] = effective_max_pixels
    config["adapter_path"] = str(adapter_path) if adapter_path is not None else None
    return model, processor, config


def generate_qwen25vl_response(
    model: Any,
    processor: Any,
    image: Any,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
) -> str:
    """Run one image-text generation call with Qwen2.5-VL."""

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

    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
    }
    if temperature > 0:
        generation_kwargs["temperature"] = temperature

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **generation_kwargs)

    trimmed_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids, strict=False)
    ]
    return processor.batch_decode(
        trimmed_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


def get_model_input_device(model: Any) -> torch.device:
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        for device in device_map.values():
            if isinstance(device, str) and device not in {"cpu", "disk", "meta"}:
                return torch.device(device)
            if isinstance(device, int):
                return torch.device(f"cuda:{device}")

    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def is_cuda_oom(error: BaseException) -> bool:
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    return "out of memory" in str(error).lower() and "cuda" in str(error).lower()
