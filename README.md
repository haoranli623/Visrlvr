# VisRLVR

VisRLVR is a research engineering project for studying visual reasoning with
Qwen2.5-VL-3B, GRPO, and rule-based verifiable rewards on GeoQA geometry
questions, with downstream transfer evaluation on an out-of-distribution
MathVista subset.

This repository is currently at **Stage 0**: repository scaffold and environment
smoke test only. It does not process GeoQA or MathVista data, launch training,
or run reinforcement learning.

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
