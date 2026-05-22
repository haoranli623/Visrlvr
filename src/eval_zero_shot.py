"""Zero-shot evaluation loop for Qwen2.5-VL on processed GeoQA."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image
import torch

from src.model_utils import (
    get_model_input_device,
    is_cuda_oom,
    load_qwen25vl_model_and_processor,
    load_yaml,
    generate_qwen25vl_response,
)
from src.prompts import build_geoqa_zero_shot_prompt
from src.verifier import verify_answer


ROOT_DIR = Path(__file__).resolve().parents[1]
ANSWER_TAG_RE = re.compile(r"<answer>\s*.+?\s*</answer>", re.IGNORECASE | re.DOTALL)
VALID_SPLITS = ("dev", "test")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "eval_zero_shot_geoqa.yaml")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--prompt_version", choices=["v1", "v2"], default=None)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--output_suffix", type=str, default=None)
    parser.add_argument("--adapter_path", type=Path, default=None)
    parser.add_argument(
        "--ablation_mode",
        choices=["normal", "text_only", "image_shuffled"],
        default=None,
    )
    parser.add_argument("--shuffle_seed", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_yaml(resolve_path(args.config))

    model_config_path = resolve_path(Path(config.get("model_config", "configs/model_qwen25vl_3b.yaml")))
    output_dir = resolve_path(args.output_dir or Path(config.get("output_dir", "outputs")))
    output_dir.mkdir(parents=True, exist_ok=True)

    generation_config = config.get("generation", {})
    temperature = args.temperature
    if temperature is None:
        temperature = float(generation_config.get("temperature", 0.0))
    max_new_tokens = args.max_new_tokens
    if max_new_tokens is None:
        max_new_tokens = int(generation_config.get("max_new_tokens", 512))
    max_pixels = int(config.get("max_pixels", load_yaml(model_config_path).get("max_pixels", 401408)))
    prompt_version = args.prompt_version or config.get("prompt_version", "v1")
    if prompt_version not in {"v1", "v2"}:
        raise ValueError(f"Unsupported prompt_version: {prompt_version}")
    validate_shard_args(args.num_shards, args.shard_id)
    adapter_path = resolve_path(args.adapter_path) if args.adapter_path else None
    adapter_tag = build_adapter_tag(adapter_path) if adapter_path else None
    output_suffix = args.output_suffix or adapter_tag
    ablation_mode = args.ablation_mode or config.get("ablation_mode", "normal")
    if ablation_mode not in {"normal", "text_only", "image_shuffled"}:
        raise ValueError(f"Unsupported ablation_mode: {ablation_mode}")
    shuffle_seed = args.shuffle_seed
    if shuffle_seed is None:
        shuffle_seed = int(config.get("shuffle_seed", 42))

    splits = list(VALID_SPLITS) if args.split == "all" else [args.split]
    print("Loading Qwen2.5-VL zero-shot model...")
    model, processor, model_config = load_qwen25vl_model_and_processor(
        model_config_path=model_config_path,
        max_pixels=max_pixels,
        adapter_path=adapter_path,
    )
    adapter_message = f", adapter={display_path(adapter_path)}" if adapter_path else ""
    print(
        f"Loaded {model_config['model_name']} with max_pixels={model_config['max_pixels']}, "
        f"temperature={temperature}, max_new_tokens={max_new_tokens}, "
        f"prompt_version={prompt_version}, ablation_mode={ablation_mode}{adapter_message}."
    )

    all_metrics = {}
    for split in splits:
        split_metrics = evaluate_geoqa_split(
            split=split,
            config=config,
            output_dir=output_dir,
            model=model,
            processor=processor,
            max_samples=args.max_samples,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            prompt_version=prompt_version,
            num_shards=args.num_shards,
            shard_id=args.shard_id,
            output_suffix=output_suffix,
            adapter_path=adapter_path,
            ablation_mode=ablation_mode,
            shuffle_seed=shuffle_seed,
        )
        all_metrics[split] = split_metrics

    metrics = {
        "model_name": model_config["model_name"],
        "adapter_path": display_path(adapter_path) if adapter_path else None,
        "adapter_tag": adapter_tag,
        "prompt_version": prompt_version,
        "max_pixels": model_config["max_pixels"],
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "output_suffix": output_suffix,
        "ablation_mode": ablation_mode,
        "shuffle_seed": shuffle_seed if ablation_mode == "image_shuffled" else None,
        "splits": all_metrics,
        "overall": aggregate_metrics(all_metrics),
    }
    metrics_path = output_dir / build_metrics_filename(
        prompt_version=prompt_version,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
        output_suffix=output_suffix,
        ablation_mode=ablation_mode,
        shuffle_seed=shuffle_seed,
    )
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Wrote metrics to {display_path(metrics_path)}")
    return 0


def evaluate_geoqa_split(
    split: str,
    config: dict[str, Any],
    output_dir: Path,
    model: Any,
    processor: Any,
    max_samples: int | None,
    temperature: float,
    max_new_tokens: int,
    prompt_version: str,
    num_shards: int,
    shard_id: int,
    output_suffix: str | None,
    adapter_path: Path | None,
    ablation_mode: str,
    shuffle_seed: int,
) -> dict[str, Any]:
    split_path = resolve_path(Path(config["data"][split]))
    all_records = read_jsonl(split_path)
    if ablation_mode == "image_shuffled":
        shuffled_image_paths = build_shuffled_image_paths(all_records, shuffle_seed)
    else:
        shuffled_image_paths = [record.get("image_path") for record in all_records]
    indexed_records = list(enumerate(all_records))
    if num_shards > 1:
        indexed_records = [
            (original_index, record)
            for original_index, record in indexed_records
            if original_index % num_shards == shard_id
        ]
    if max_samples is not None:
        indexed_records = indexed_records[:max_samples]

    output_path = output_dir / build_predictions_filename(
        split=split,
        prompt_version=prompt_version,
        num_shards=num_shards,
        shard_id=shard_id,
        output_suffix=output_suffix,
        ablation_mode=ablation_mode,
        shuffle_seed=shuffle_seed,
    )
    stats = {
        "split": split,
        "original_split": split,
        "original_total_samples": len(all_records),
        "total": len(indexed_records),
        "num_shards": num_shards,
        "shard_id": shard_id,
        "adapter_path": display_path(adapter_path) if adapter_path else None,
        "ablation_mode": ablation_mode,
        "shuffle_seed": shuffle_seed if ablation_mode == "image_shuffled" else None,
        "correct": 0,
        "parsed": 0,
        "formatted": 0,
        "output_chars": 0,
        "failed_inference_count": 0,
    }

    started_at = time.time()
    with output_path.open("w", encoding="utf-8") as handle:
        for index, (original_index, record) in enumerate(indexed_records, start=1):
            result = evaluate_one_record(
                record=record,
                original_index=original_index,
                model=model,
                processor=processor,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                prompt_version=prompt_version,
                adapter_path=adapter_path,
                ablation_mode=ablation_mode,
                used_image_path=shuffled_image_paths[original_index],
                shuffle_seed=shuffle_seed,
            )
            update_stats(stats, result)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")

            if index == 1 or index % 25 == 0 or index == len(indexed_records):
                accuracy = stats["correct"] / index if index else 0.0
                print(
                    f"[{split} shard {shard_id}/{num_shards}] "
                    f"{index}/{len(indexed_records)} accuracy={accuracy:.4f} "
                    f"ablation={ablation_mode}"
                )

    metrics = finalize_stats(stats, elapsed_seconds=time.time() - started_at)
    print(f"Wrote {split} predictions to {display_path(output_path)}")
    return metrics


def evaluate_one_record(
    record: dict[str, Any],
    original_index: int,
    model: Any,
    processor: Any,
    temperature: float,
    max_new_tokens: int,
    prompt_version: str,
    adapter_path: Path | None,
    ablation_mode: str,
    used_image_path: str | None,
    shuffle_seed: int,
) -> dict[str, Any]:
    prompt = build_geoqa_zero_shot_prompt(
        record["question"],
        record.get("choices"),
        prompt_version=prompt_version,
    )
    prediction = ""
    inference_error = None
    original_image_path = record.get("image_path")
    effective_image_path = original_image_path
    if ablation_mode == "text_only":
        effective_image_path = None
    elif ablation_mode == "image_shuffled":
        effective_image_path = used_image_path

    try:
        if ablation_mode == "text_only":
            prediction = generate_qwen25vl_text_response(
                model=model,
                processor=processor,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
        else:
            image = load_image(resolve_path(Path(effective_image_path)))
            prediction = generate_qwen25vl_response(
                model=model,
                processor=processor,
                image=image,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
        verifier_result = verify_answer(prediction, record["answer"])
    except Exception as exc:
        inference_error = repr(exc)
        if is_cuda_oom(exc):
            print_cuda_oom_help(record["id"])
        verifier_result = {
            "is_correct": False,
            "pred_answer": None,
            "gold_answer": record["answer"],
            "match_type": "none",
            "error": inference_error,
        }

    result = {
        "id": record["id"],
        "split": record["split"],
        "original_index": original_index,
        "image_path": record["image_path"],
        "question": record["question"],
        "choices": record.get("choices"),
        "gold_answer": record["answer"],
        "prompt_version": prompt_version,
        "adapter_path": display_path(adapter_path) if adapter_path else None,
        "prompt": prompt,
        "prediction": prediction,
        "pred_answer": verifier_result["pred_answer"],
        "is_correct": verifier_result["is_correct"],
        "match_type": verifier_result["match_type"],
        "verifier_error": verifier_result["error"],
        "inference_error": inference_error,
        "has_answer_tag": bool(ANSWER_TAG_RE.search(prediction)),
        "output_chars": len(prediction),
    }
    if ablation_mode != "normal":
        result.update(
            {
                "ablation_mode": ablation_mode,
                "original_image_path": original_image_path,
                "used_image_path": effective_image_path,
                "shuffle_seed": shuffle_seed if ablation_mode == "image_shuffled" else None,
            }
        )
    return result


def generate_qwen25vl_text_response(
    model: Any,
    processor: Any,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
) -> str:
    """Run one text-only generation call through the same Qwen chat template."""

    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(
        text=[text],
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


def update_stats(stats: dict[str, Any], result: dict[str, Any]) -> None:
    stats["correct"] += int(result["is_correct"])
    stats["parsed"] += int(result["pred_answer"] is not None)
    stats["formatted"] += int(result["has_answer_tag"])
    stats["output_chars"] += result["output_chars"]
    stats["failed_inference_count"] += int(result["inference_error"] is not None)


def finalize_stats(stats: dict[str, Any], elapsed_seconds: float) -> dict[str, Any]:
    total = stats["total"]
    return {
        "split": stats["split"],
        "original_split": stats["original_split"],
        "original_total_samples": stats["original_total_samples"],
        "num_shards": stats["num_shards"],
        "shard_id": stats["shard_id"],
        "adapter_path": stats["adapter_path"],
        "ablation_mode": stats["ablation_mode"],
        "shuffle_seed": stats["shuffle_seed"],
        "total_samples": total,
        "accuracy": stats["correct"] / total if total else 0.0,
        "parse_rate": stats["parsed"] / total if total else 0.0,
        "format_rate": stats["formatted"] / total if total else 0.0,
        "avg_output_chars": stats["output_chars"] / total if total else 0.0,
        "failed_inference_count": stats["failed_inference_count"],
        "elapsed_seconds": elapsed_seconds,
    }


def aggregate_metrics(split_metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    total = sum(metrics["total_samples"] for metrics in split_metrics.values())
    if total == 0:
        return {
            "total_samples": 0,
            "ablation_mode": None,
            "shuffle_seed": None,
            "accuracy": 0.0,
            "parse_rate": 0.0,
            "format_rate": 0.0,
            "avg_output_chars": 0.0,
            "failed_inference_count": 0,
        }

    return {
        "total_samples": total,
        "ablation_mode": next(iter(split_metrics.values())).get("ablation_mode"),
        "shuffle_seed": next(iter(split_metrics.values())).get("shuffle_seed"),
        "accuracy": weighted_average(split_metrics, "accuracy", total),
        "parse_rate": weighted_average(split_metrics, "parse_rate", total),
        "format_rate": weighted_average(split_metrics, "format_rate", total),
        "avg_output_chars": weighted_average(split_metrics, "avg_output_chars", total),
        "failed_inference_count": sum(
            metrics["failed_inference_count"] for metrics in split_metrics.values()
        ),
    }


def weighted_average(split_metrics: dict[str, dict[str, Any]], key: str, total: int) -> float:
    return sum(metrics[key] * metrics["total_samples"] for metrics in split_metrics.values()) / total


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing processed GeoQA file: {path}")
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def load_image(path: Path) -> Image.Image:
    if not path.exists():
        raise FileNotFoundError(f"Missing image file: {path}")
    with Image.open(path) as image:
        return image.convert("RGB")


def build_shuffled_image_paths(records: list[dict[str, Any]], shuffle_seed: int) -> list[str | None]:
    image_paths = [record.get("image_path") for record in records]
    if len(image_paths) <= 1:
        return image_paths

    shuffled_indices = list(range(len(image_paths)))
    random.Random(shuffle_seed).shuffle(shuffled_indices)
    if any(index == shuffled_index for index, shuffled_index in enumerate(shuffled_indices)):
        shuffled_indices = derange_indices(len(image_paths), shuffle_seed)
    return [image_paths[index] for index in shuffled_indices]


def derange_indices(count: int, shuffle_seed: int) -> list[int]:
    indices = list(range(count))
    for attempt in range(100):
        shuffled = indices[:]
        random.Random(shuffle_seed + attempt + 1).shuffle(shuffled)
        if all(index != shuffled_index for index, shuffled_index in enumerate(shuffled)):
            return shuffled
    return indices[1:] + indices[:1]


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


def build_adapter_tag(adapter_path: Path) -> str:
    if adapter_path.name == "final_adapter" and adapter_path.parent.name:
        raw_tag = adapter_path.parent.name
    else:
        raw_tag = adapter_path.name
    tag = re.sub(r"[^A-Za-z0-9]+", "_", raw_tag).strip("_").lower()
    return tag or "adapter"


def validate_shard_args(num_shards: int, shard_id: int) -> None:
    if num_shards < 1:
        raise ValueError("--num_shards must be >= 1")
    if shard_id < 0 or shard_id >= num_shards:
        raise ValueError("--shard_id must satisfy 0 <= shard_id < num_shards")


def build_predictions_filename(
    split: str,
    prompt_version: str,
    num_shards: int = 1,
    shard_id: int = 0,
    output_suffix: str | None = None,
    ablation_mode: str = "normal",
    shuffle_seed: int | None = None,
) -> str:
    suffix = build_output_suffix(
        prompt_version=prompt_version,
        num_shards=num_shards,
        shard_id=shard_id,
        output_suffix=output_suffix,
        ablation_mode=ablation_mode,
        shuffle_seed=shuffle_seed,
    )
    return f"zero_shot_geoqa_{split}_predictions_{suffix}.jsonl"


def build_metrics_filename(
    prompt_version: str,
    num_shards: int = 1,
    shard_id: int = 0,
    output_suffix: str | None = None,
    ablation_mode: str = "normal",
    shuffle_seed: int | None = None,
) -> str:
    suffix = build_output_suffix(
        prompt_version=prompt_version,
        num_shards=num_shards,
        shard_id=shard_id,
        output_suffix=output_suffix,
        ablation_mode=ablation_mode,
        shuffle_seed=shuffle_seed,
    )
    return f"zero_shot_geoqa_metrics_{suffix}.json"


def build_output_suffix(
    prompt_version: str,
    num_shards: int,
    shard_id: int,
    output_suffix: str | None,
    ablation_mode: str = "normal",
    shuffle_seed: int | None = None,
) -> str:
    parts = [prompt_version]
    if output_suffix:
        parts.append(output_suffix)
    if ablation_mode != "normal":
        parts.append(ablation_mode)
        if ablation_mode == "image_shuffled" and shuffle_seed is not None:
            parts.append(f"seed{shuffle_seed}")
    if num_shards > 1:
        parts.append(f"shard{shard_id}of{num_shards}")
    return "_".join(parts)


def print_cuda_oom_help(example_id: str) -> None:
    print(f"CUDA OOM while evaluating {example_id}.")
    print("Suggestions: reduce max_pixels in configs/eval_zero_shot_geoqa.yaml,")
    print("lower --max_new_tokens, use --max_samples for smoke tests, or restrict to fewer/larger GPUs.")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
