#!/usr/bin/env python
"""Stage 0 environment smoke test for VisRLVR.

This script checks the local Python/PyTorch/CUDA stack, verifies core package
imports, runs one dummy image+text inference with Qwen2.5-VL-3B-Instruct, and
attaches a PEFT LoRA adapter without starting any training.
"""

from __future__ import annotations

import importlib
import json
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml
from PIL import Image, ImageDraw


ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "model_qwen25vl_3b.yaml"
OUTPUT_PATH = ROOT_DIR / "outputs" / "env_check.json"

REQUIRED_IMPORTS = {
    "transformers": "transformers",
    "accelerate": "accelerate",
    "deepspeed": "deepspeed",
    "peft": "peft",
    "trl": "trl",
    "datasets": "datasets",
    "qwen_vl_utils": "qwen_vl_utils",
    "wandb": "wandb",
}


def _json_default(value: Any) -> str:
    return str(value)


def record_step(results: dict[str, Any], name: str, ok: bool, **details: Any) -> None:
    results["checks"][name] = {"ok": ok, **details}
    status = "OK" if ok else "FAILED"
    print(f"[{status}] {name}")
    if details:
        for key, value in details.items():
            if key not in {"traceback"}:
                print(f"  {key}: {value}")


def get_torch_dtype(dtype_name: str) -> torch.dtype:
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported torch dtype in config: {dtype_name}")
    if dtype_name == "bfloat16" and not torch.cuda.is_available():
        print("CUDA is not available; falling back from bfloat16 to float32.")
        return torch.float32
    return dtype_map[dtype_name]


def collect_system_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.replace("\n", " "),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "pytorch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpus": [],
    }

    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            props = torch.cuda.get_device_properties(index)
            info["gpus"].append(
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "total_gb": round(total_bytes / 1024**3, 2),
                    "free_gb": round(free_bytes / 1024**3, 2),
                    "allocated_gb": round(torch.cuda.memory_allocated(index) / 1024**3, 2),
                    "reserved_gb": round(torch.cuda.memory_reserved(index) / 1024**3, 2),
                    "capability": f"{props.major}.{props.minor}",
                }
            )

    return info


def check_imports() -> dict[str, Any]:
    import_results: dict[str, Any] = {}
    for display_name, module_name in REQUIRED_IMPORTS.items():
        try:
            module = importlib.import_module(module_name)
            import_results[display_name] = {
                "ok": True,
                "version": getattr(module, "__version__", "unknown"),
            }
        except Exception as exc:
            import_results[display_name] = {
                "ok": False,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }
    return import_results


def make_dummy_image() -> Image.Image:
    image = Image.new("RGB", (224, 224), color=(245, 245, 240))
    draw = ImageDraw.Draw(image)
    draw.rectangle((36, 48, 188, 176), outline=(40, 90, 180), width=5)
    draw.line((36, 176, 188, 48), fill=(210, 70, 60), width=4)
    draw.ellipse((88, 82, 136, 130), outline=(40, 150, 90), width=4)
    draw.text((48, 188), "VisRLVR smoke test", fill=(20, 20, 20))
    return image


def move_inputs_to_device(inputs: Any, model: Any) -> Any:
    if torch.cuda.is_available():
        return inputs.to(model.device)
    return inputs


def run_model_smoke_test(config: dict[str, Any]) -> dict[str, Any]:
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model_name = config["model_name"]
    torch_dtype = get_torch_dtype(config.get("torch_dtype", "bfloat16"))
    max_pixels = int(config.get("max_pixels", 401408))

    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "device_map": config.get("device_map", "auto"),
        "low_cpu_mem_usage": True,
    }
    if not config.get("use_flash_attention", False):
        model_kwargs["attn_implementation"] = "eager"

    processor = AutoProcessor.from_pretrained(
        model_name,
        max_pixels=max_pixels,
        trust_remote_code=True,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        trust_remote_code=True,
        **model_kwargs,
    )
    model.eval()

    image = make_dummy_image()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": "Briefly describe the main shapes in this image.",
                },
            ],
        }
    ]
    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[prompt],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = move_inputs_to_device(inputs, model)

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=32, do_sample=False)

    trimmed_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids, strict=False)
    ]
    response = processor.batch_decode(
        trimmed_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    return {
        "model": model,
        "processor": processor,
        "response": response,
        "model_device": str(model.device),
        "torch_dtype": str(torch_dtype),
        "max_pixels": max_pixels,
    }


def attach_lora(model: Any) -> dict[str, Any]:
    from peft import LoraConfig, get_peft_model

    lora_config = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    peft_model = get_peft_model(model, lora_config)
    trainable_params = 0
    total_params = 0
    for param in peft_model.parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    return {
        "peft_model_type": type(peft_model).__name__,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_percent": round(100 * trainable_params / max(total_params, 1), 4),
    }


def main() -> int:
    results: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checks": {},
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    system_info = collect_system_info()
    results["system"] = system_info
    record_step(
        results,
        "system_info",
        True,
        python=system_info["python"],
        pytorch=system_info["pytorch"],
        cuda_available=system_info["cuda_available"],
        cuda_version=system_info["cuda_version"],
        gpu_count=system_info["gpu_count"],
        gpus=system_info["gpus"],
    )

    import_results = check_imports()
    imports_ok = all(item["ok"] for item in import_results.values())
    record_step(results, "package_imports", imports_ok, packages=import_results)

    model_payload: dict[str, Any] | None = None
    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        record_step(results, "load_config", True, config_path=str(CONFIG_PATH.relative_to(ROOT_DIR)))
    except Exception as exc:
        record_step(
            results,
            "load_config",
            False,
            error=repr(exc),
            traceback=traceback.format_exc(),
        )
        config = None

    if config is not None:
        try:
            model_payload = run_model_smoke_test(config)
            record_step(
                results,
                "qwen25vl_image_text_inference",
                True,
                response=model_payload["response"],
                model_device=model_payload["model_device"],
                torch_dtype=model_payload["torch_dtype"],
                max_pixels=model_payload["max_pixels"],
            )
        except Exception as exc:
            record_step(
                results,
                "qwen25vl_image_text_inference",
                False,
                error=repr(exc),
                traceback=traceback.format_exc(),
            )

    if model_payload is not None:
        try:
            lora_details = attach_lora(model_payload["model"])
            record_step(results, "peft_lora_attach", True, **lora_details)
        except Exception as exc:
            record_step(
                results,
                "peft_lora_attach",
                False,
                error=repr(exc),
                traceback=traceback.format_exc(),
            )

    results["ok"] = all(step["ok"] for step in results["checks"].values())
    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        json.dump(results, output_file, indent=2, default=_json_default)
        output_file.write("\n")

    print(f"Saved environment check report to {OUTPUT_PATH.relative_to(ROOT_DIR)}")
    return 0 if results["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
