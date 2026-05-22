# VisRLVR

VisRLVR is a research engineering project for studying visual reasoning with
Qwen2.5-VL-3B, GRPO, and rule-based verifiable rewards on GeoQA geometry
questions, with downstream transfer evaluation on an out-of-distribution
MathVista subset.

This repository is currently at **Stage 5**: repository scaffold, environment
smoke test, data preparation infrastructure, rule-based verifier/reward
functions, zero-shot GeoQA evaluation, SFT data construction, and SFT training
smoke-test infrastructure. It does not run GRPO or reinforcement learning.

## Setup

Create the conda environment:

```bash
cd visrlvr
conda env create -f environment.yml
conda activate visrlvr
```

If you already have a CUDA-enabled Python environment, install the Python
dependencies directly:

```bash
cd visrlvr
python -m pip install -r requirements.txt
```

## Environment Check

Run the Stage 0 smoke test:

```bash
cd visrlvr
python scripts/00_check_env.py
```

The check performs the following actions:

- Prints Python, PyTorch, CUDA, GPU name, and GPU memory information.
- Imports `transformers`, `accelerate`, `deepspeed`, `peft`, `trl`, `datasets`,
  `qwen_vl_utils`, and `wandb`.
- Loads `Qwen/Qwen2.5-VL-3B-Instruct` with a conservative memory configuration.
- Creates a dummy image and runs one image-plus-text inference.
- Attaches a PEFT LoRA adapter to the model.
- Saves a structured report to `outputs/env_check.json`.

Expected terminal output includes successful `OK` lines for system information,
package imports, config loading, Qwen2.5-VL inference, and PEFT LoRA attachment.
The JSON report should end with:

```json
{
  "ok": true
}
```

Exact generated text may vary across hardware and dependency versions.

## Model Config

The default model config lives at `configs/model_qwen25vl_3b.yaml`:

```yaml
model_name: Qwen/Qwen2.5-VL-3B-Instruct
torch_dtype: bfloat16
use_flash_attention: false
device_map: auto
max_pixels: 401408
```

The `max_pixels` value is intentionally conservative for a first smoke test.
Use `CUDA_VISIBLE_DEVICES=0` for one GPU or `CUDA_VISIBLE_DEVICES=0,1` for two
GPUs before running the script.

## Data Schema

Stage 1 converts GeoQA and MathVista raw files into a shared JSONL format:

```json
{
  "id": "string",
  "dataset": "geoqa",
  "split": "train",
  "image_path": "string or null",
  "question": "string",
  "choices": ["string"],
  "answer": "string",
  "answer_type": "numeric",
  "solution": "string or null",
  "metadata": {}
}
```

Allowed dataset names are `geoqa` and `mathvista`. Allowed splits are `train`,
`dev`, `test`, and `ood`. Allowed answer types are `numeric`, `choice`,
`expression`, and `unknown`.

## Data Preparation

Place raw files under:

```text
data/raw/geoqa/
data/raw/mathvista/
```

The preparation scripts scan `json`, `jsonl`, and `csv` files. They infer likely
fields for question, answer, choices, solution, image path, split, and id. If
multiple fields look equally plausible, the scripts print candidate field names
and short examples for manual review. They do not download datasets.

For the official GeoQA3 release, the GeoQA preparation script first looks for:

```text
data/raw/geoqa/GeoQA/GeoQA3/train.pk
data/raw/geoqa/GeoQA/GeoQA3/dev.pk
data/raw/geoqa/GeoQA/GeoQA3/test.pk
```

Each official `.pk` file is expected to contain `list[dict]` records with
`subject`, `choices`, `label`, `answer`, `target_number`, `id`, and an embedded
numpy image array in `image`. The loader saves those embedded images as PNGs:

```text
data/processed/geoqa_images/{split}/{id}.png
```

GeoQA records are mapped as follows:

- `id`: `geoqa_{split}_{id}`
- `dataset`: `geoqa`
- `split`: `train`, `dev`, or `test`
- `image_path`: saved PNG path
- `question`: `subject`
- `choices`: `choices`
- `answer`: `target_number` as a string when available, otherwise `choices[label]`
- `answer_type`: `numeric`
- `solution`: `answer`
- `metadata`: `label`, `choice_nums`, `numbers`, `formal_point`, and `manual_program`

If the official `.pk` files are not present, the script falls back to the generic
JSON/JSONL/CSV loader.

Prepare GeoQA:

```bash
cd visrlvr
python scripts/01_prepare_geoqa.py
```

Expected outputs:

```text
data/processed/geoqa_train.jsonl
data/processed/geoqa_dev.jsonl
data/processed/geoqa_test.jsonl
data/processed/geoqa_images/train/*.png
data/processed/geoqa_images/dev/*.png
data/processed/geoqa_images/test/*.png
outputs/data_stats_geoqa.csv
outputs/data_preview.md
```

Prepare MathVista OOD:

```bash
cd visrlvr
python scripts/02_prepare_mathvista.py
```

Expected outputs:

```text
data/processed/mathvista_ood.jsonl
outputs/data_stats_mathvista.csv
outputs/data_preview.md
```

Inspect processed data:

```bash
cd visrlvr
python scripts/03_inspect_data.py
```

You can also inspect specific files:

```bash
python scripts/03_inspect_data.py data/processed/geoqa_train.jsonl data/processed/mathvista_ood.jsonl
```

## Answer Verifier And Rewards

Stage 2 implements rule-based answer verification and reward functions for
future RLVR/GRPO experiments. This stage does not load Qwen, start training, or
call any model.

The verifier supports:

- final answer extraction from `<answer>...</answer>`
- common English and Chinese answer patterns such as `answer is`, `therefore`,
  `答案`, and `故选`
- fallback extraction of the last numeric value in a completion
- numeric matching with absolute and relative tolerance
- symbolic matching through `sympy` when available

Run the unit tests:

```bash
cd visrlvr
pytest tests/test_verifier.py tests/test_rewards.py
```

Evaluate the verifier on processed GeoQA solution text:

```bash
cd visrlvr
python scripts/04_test_verifier_on_geoqa.py
```

Expected outputs:

```text
outputs/verifier_geoqa_report.json
outputs/verifier_geoqa_failures.jsonl
```

The GeoQA verifier check uses each processed sample's `solution` field as the
predicted text and `answer` as the gold answer. The success rate should be high
but may not be perfect because official solution strings vary in formatting and
some end with option letters rather than explicit numeric answers.

## Zero-Shot GeoQA Evaluation

Stage 3 evaluates `Qwen/Qwen2.5-VL-3B-Instruct` directly on processed GeoQA
`dev` and `test` splits without training. The evaluator loads the memory-safe
model config from `configs/model_qwen25vl_3b.yaml`, applies the image
`max_pixels` limit, prompts in Chinese, and verifies predictions with the Stage 2
answer verifier.

Smoke test on five dev samples:

```bash
cd visrlvr
python scripts/05_eval_zero_shot_geoqa.py --split dev --max_samples 5 --prompt_version v1
```

Prompt v2 keeps the same geometry task prompt but is stricter about output
format: the final answer must be numeric, must not be just `A/B/C/D`, and the
last line must use `<answer>数值</answer>`. Dev smoke test:

```bash
cd visrlvr
python scripts/05_eval_zero_shot_geoqa.py --split dev --max_samples 20 --prompt_version v2
```

Full dev/test zero-shot evaluation:

```bash
cd visrlvr
python scripts/05_eval_zero_shot_geoqa.py --split all --prompt_version v1
```

Two-GPU sharded dev evaluation:

```bash
cd visrlvr
CUDA_VISIBLE_DEVICES=0 python scripts/05_eval_zero_shot_geoqa.py --split dev --prompt_version v2 --num_shards 2 --shard_id 0
CUDA_VISIBLE_DEVICES=1 python scripts/05_eval_zero_shot_geoqa.py --split dev --prompt_version v2 --num_shards 2 --shard_id 1
python scripts/07_merge_zero_shot_shards.py --split dev --prompt_version v2 --num_shards 2
```

Optional generation controls:

```bash
python scripts/05_eval_zero_shot_geoqa.py --split test --temperature 0.0 --max_new_tokens 512
```

Evaluate a PEFT LoRA adapter, such as the Stage 5 smoke SFT adapter:

```bash
python scripts/05_eval_zero_shot_geoqa.py --split dev --max_samples 20 --adapter_path outputs/checkpoints/sft_smoke/final_adapter
```

Evaluation ablations can test whether the model relies on visual information or
language-only shortcuts. `text_only` removes the image from the model input while
keeping the question and choices unchanged. `image_shuffled` keeps the question
and choices but replaces the image with a deterministic same-split shuffled
image.

SFT full adapter dev text-only ablation:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/05_eval_zero_shot_geoqa.py --split dev --prompt_version v1 --adapter_path outputs/checkpoints/sft_full/final_adapter --ablation_mode text_only
```

SFT full adapter dev image-shuffled ablation:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/05_eval_zero_shot_geoqa.py --split dev --prompt_version v1 --adapter_path outputs/checkpoints/sft_full/final_adapter --ablation_mode image_shuffled --shuffle_seed 42
```

Two-GPU sharded SFT full adapter dev text-only ablation:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/05_eval_zero_shot_geoqa.py --split dev --prompt_version v1 --adapter_path outputs/checkpoints/sft_full/final_adapter --ablation_mode text_only --num_shards 2 --shard_id 0
CUDA_VISIBLE_DEVICES=1 python scripts/05_eval_zero_shot_geoqa.py --split dev --prompt_version v1 --adapter_path outputs/checkpoints/sft_full/final_adapter --ablation_mode text_only --num_shards 2 --shard_id 1
python scripts/07_merge_zero_shot_shards.py --split dev --prompt_version v1 --num_shards 2 --adapter_tag sft_full --ablation_mode text_only
```

Two-GPU sharded SFT full adapter dev image-shuffled ablation:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/05_eval_zero_shot_geoqa.py --split dev --prompt_version v1 --adapter_path outputs/checkpoints/sft_full/final_adapter --ablation_mode image_shuffled --shuffle_seed 42 --num_shards 2 --shard_id 0
CUDA_VISIBLE_DEVICES=1 python scripts/05_eval_zero_shot_geoqa.py --split dev --prompt_version v1 --adapter_path outputs/checkpoints/sft_full/final_adapter --ablation_mode image_shuffled --shuffle_seed 42 --num_shards 2 --shard_id 1
python scripts/07_merge_zero_shot_shards.py --split dev --prompt_version v1 --num_shards 2 --adapter_tag sft_full --ablation_mode image_shuffled --shuffle_seed 42
```

Expected outputs:

```text
outputs/zero_shot_geoqa_dev_predictions_{prompt_version}.jsonl
outputs/zero_shot_geoqa_test_predictions_{prompt_version}.jsonl
outputs/zero_shot_geoqa_metrics_{prompt_version}.json
outputs/zero_shot_geoqa_dev_predictions_{prompt_version}_shard0of2.jsonl
outputs/zero_shot_geoqa_dev_predictions_{prompt_version}_merged.jsonl
outputs/zero_shot_geoqa_metrics_{prompt_version}_merged.json
outputs/zero_shot_geoqa_dev_predictions_{prompt_version}_sft_smoke.jsonl
outputs/zero_shot_geoqa_metrics_{prompt_version}_sft_smoke.json
outputs/zero_shot_geoqa_dev_predictions_{prompt_version}_sft_full_text_only.jsonl
outputs/zero_shot_geoqa_dev_predictions_{prompt_version}_sft_full_image_shuffled_seed42.jsonl
outputs/zero_shot_geoqa_dev_predictions_{prompt_version}_sft_full_text_only_merged.jsonl
outputs/zero_shot_geoqa_metrics_{prompt_version}_sft_full_text_only_merged.json
outputs/zero_shot_geoqa_dev_predictions_{prompt_version}_sft_full_image_shuffled_seed42_merged.jsonl
outputs/zero_shot_geoqa_metrics_{prompt_version}_sft_full_image_shuffled_seed42_merged.json
```

Metrics include accuracy, parse rate, answer-tag format rate, average output
length, total samples, failed inference count, `ablation_mode`, `shuffle_seed`
for image-shuffled runs, and `adapter_path` when an adapter is provided.
Ablation prediction JSONL records include `original_image_path`,
`used_image_path`, `ablation_mode`, and `shuffle_seed` for analysis. If CUDA runs
out of memory, reduce `max_pixels` in `configs/eval_zero_shot_geoqa.yaml`, lower
`--max_new_tokens`, or run a smaller `--max_samples` smoke test first.

## SFT Data Construction

Stage 4 builds Qwen2.5-VL supervised fine-tuning data from processed GeoQA
`train` and `dev` JSONL files. This stage only constructs data; it does not load
a model or start training.

Build the full SFT dataset:

```bash
cd visrlvr
python scripts/08_build_sft_data.py
```

Optional smoke build:

```bash
python scripts/08_build_sft_data.py --max_train_samples 20 --max_dev_samples 10
```

Expected outputs:

```text
data/processed/sft_geoqa_train.jsonl
data/processed/sft_geoqa_dev.jsonl
outputs/sft_data_stats.json
outputs/sft_data_preview.md
```

Each SFT sample uses Qwen-style messages with an image and Chinese text prompt
from the user, then an assistant response that preserves useful GeoQA reasoning
and ends with a strict numeric answer tag such as `<answer>40</answer>`.

## SFT Training Smoke Test

Stage 5 adds a Qwen2.5-VL-3B LoRA/QLoRA SFT training pipeline. The smoke config
uses 32 train samples, 16 eval samples, LoRA rank 32, batch size 1, gradient
accumulation 2, and 10 max steps. It is intended to validate the training
pipeline, not final model quality.

Run the SFT smoke test:

```bash
cd visrlvr
python scripts/09_train_sft.py --config configs/sft_smoke.yaml
```

Run a 200-step pilot before full SFT:

```bash
python scripts/09_train_sft.py --config configs/sft_pilot.yaml
```

Run a 2-GPU Accelerate/DeepSpeed distributed pilot:

```bash
accelerate launch --num_processes 2 scripts/09_train_sft.py --config configs/sft_distributed_pilot.yaml
```

Expected outputs:

```text
outputs/checkpoints/sft_smoke/
outputs/checkpoints/sft_smoke/final_adapter/
logs/sft_smoke/
outputs/checkpoints/sft_pilot/
outputs/checkpoints/sft_pilot/final_adapter/
logs/sft_pilot/
outputs/checkpoints/sft_distributed_pilot/
outputs/checkpoints/sft_distributed_pilot/final_adapter/
logs/sft_distributed_pilot/
```

The full config in `configs/sft_full.yaml` is provided for later 2x3090
training with DeepSpeed ZeRO-2. Launch distributed SFT with `accelerate launch`
rather than plain `python` so Trainer uses one process per GPU instead of
single-process `torch.nn.DataParallel`.
When `training.report_to: wandb`, optional `training.wandb_project` and
`training.run_name` are forwarded to W&B as the project and run name.

## SFT Error Analysis

Stage 6 analyzes the full SFT adapter on GeoQA dev before GRPO/RLVR. It reads
saved prediction JSONL files only; it does not load a model or inspect test
errors for tuning.

Run the SFT dev error analysis:

```bash
python scripts/10_analyze_sft_errors.py
```

Expected outputs:

```text
outputs/sft_error_summary.json
outputs/sft_error_examples.md
outputs/sft_error_examples.jsonl
```

## GRPO Smoke Test

Stage 7 adds a small GRPO/RLVR training pipeline initialized from the full SFT
LoRA adapter. It uses GeoQA train prompts, the existing verifier-based reward,
and TRL `GRPOTrainer`. This stage is only for a tiny smoke test, not full GRPO.

Run the GRPO smoke test:

```bash
python scripts/11_train_grpo.py --config configs/grpo_smoke.yaml
```

Run the single-GPU GRPO pilot with group size 8:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/11_train_grpo.py --config configs/grpo_pilot_g8.yaml
```

Run the single-GPU GRPO pilot on the train-only hard subset:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/11_train_grpo.py --config configs/grpo_hard_pilot.yaml
```

Run the single-GPU GRPO pilot on the expanded train-only hard subset:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/11_train_grpo.py --config configs/grpo_hard_1000_pilot.yaml
```

Expected outputs:

```text
outputs/checkpoints/grpo_smoke/
outputs/checkpoints/grpo_smoke/final_adapter/
logs/grpo_smoke/
outputs/checkpoints/grpo_pilot_g8/
outputs/checkpoints/grpo_pilot_g8/final_adapter/
logs/grpo_pilot_g8/
outputs/checkpoints/grpo_hard_pilot/
outputs/checkpoints/grpo_hard_pilot/final_adapter/
logs/grpo_hard_pilot/
outputs/checkpoints/grpo_hard_1000_pilot/
outputs/checkpoints/grpo_hard_1000_pilot/final_adapter/
logs/grpo_hard_1000_pilot/
```

If `GRPOTrainer` fails to import, align the installed `trl` and `transformers`
versions before running the smoke test.

## GRPO Hard Subset Mining

Stage 8 mines a train-only hard subset for GRPO/RLVR. It samples rollouts from
the SFT full adapter on `data/processed/geoqa_train.jsonl`, computes group
reward statistics with the verifier-based reward, and keeps samples with
within-group reward variance. It does not use dev/test errors and does not
train.

Run the 200-sample smoke mining job:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/12_mine_grpo_hard_subset.py --config configs/grpo_hard_mining.yaml
```

Run the 1000-sample train-only mining job:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/12_mine_grpo_hard_subset.py --config configs/grpo_hard_mining_1000.yaml
```

Run the 1000-sample train-only mining job with two GPU shards:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/12_mine_grpo_hard_subset.py --config configs/grpo_hard_mining_1000.yaml --num_shards 2 --shard_id 0
CUDA_VISIBLE_DEVICES=1 python scripts/12_mine_grpo_hard_subset.py --config configs/grpo_hard_mining_1000.yaml --num_shards 2 --shard_id 1
python scripts/15_merge_grpo_hard_mining_shards.py --num_shards 2 --rollout_prefix outputs/grpo_hard_mining_train1000_rollouts --subset_prefix data/processed/grpo_geoqa_train_hard_1000 --summary_prefix outputs/grpo_hard_mining_train1000_summary
```

Expected outputs:

```text
outputs/grpo_hard_mining_train_rollouts.jsonl
data/processed/grpo_geoqa_train_hard.jsonl
outputs/grpo_hard_mining_summary.json
outputs/grpo_hard_mining_train1000_rollouts.jsonl
data/processed/grpo_geoqa_train_hard_1000.jsonl
outputs/grpo_hard_mining_train1000_summary.json
outputs/grpo_hard_mining_train1000_rollouts_shard0of2.jsonl
data/processed/grpo_geoqa_train_hard_1000_shard0of2.jsonl
outputs/grpo_hard_mining_train1000_summary_shard0of2.json
outputs/grpo_hard_mining_train1000_rollouts_merged.jsonl
data/processed/grpo_geoqa_train_hard_1000_merged.jsonl
outputs/grpo_hard_mining_train1000_summary_merged.json
```

## Reward V2 Offline Analysis

Stage 13 analyzes a candidate reward v2 on existing train-only hard-mining
rollouts. It does not change GRPO training defaults, train a model, or inspect
test errors.

Run the offline reward analysis:

```bash
python scripts/13_analyze_reward_v2.py
```

Expected outputs:

```text
outputs/reward_v2_analysis_summary.json
outputs/reward_v2_analysis_examples.md
```
