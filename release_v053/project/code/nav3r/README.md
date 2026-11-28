# Nav3R

Nav3R extends STream3R with a Stage-1 sparse prior and Stage-2 streaming completion.

## Installation

1. Clone Repo
    ```bash
    git clone https://github.com/AIGeeksGroup/Nav3R
    cd Nav3R
    ```

2. Create Conda Environment 
    ```bash
    conda create -n nav3r python=3.11 cmake=3.14.0 -y
    conda activate nav3r
    ```

3. Install Python Dependencies

    **Important:** Install [Torch](https://pytorch.org/get-started/locally/) based on your CUDA version. For example, for *Torch 2.8.0 + CUDA 12.6*:

    ```
    # Install Torch
    pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126

    # Install other dependencies
    pip install -r requirements.txt
    pip install pydantic==2.10.6
    pip install setuptools==80.9.0

    cd mvsplat
    pip install -r requirements.txt

    # Install Nav3R as a package
    cd Nav3R
    pip install -e .
    ```
    
## Overview

- Stage-1 prior source: `none`, `gt`, `mvsplat`.
- Training default: `freeze=backbone` (freeze Stream3R backbone, keep hint branch trainable).
- Hint channels:
  - `in_chans=3`: RGB only.
  - `in_chans=4`: RGB + depth hint.
  - `in_chans=5`: RGB + depth hint + hint mask.

## Training

GT prior:

```bash
python stream3r/train.py experiment=nav3r/nav3r model.nav3r_prior_source=gt
```

MVSplat prior:

```bash
python stream3r/train.py experiment=nav3r/nav3r model.nav3r_prior_source=mvsplat
```

## Export FP32 Safetensors

GT prior:

```bash
python nav3r/export_fp32_safetensors.py \
  --checkpoint_dir logs/nav3r/runs/nav3r_1/checkpoints/your_ckpt_file \
  --output_ckpt weights/nav3r/model_gt_prior.ckpt \
  --output_safetensors weights/nav3r/model_gt_prior.safetensors \
  --verify_strict \
  --in_chans 5
```

MVSplat prior:

```bash
python nav3r/export_fp32_safetensors.py \
  --checkpoint_dir logs/nav3r/runs/nav3r_1/checkpoints/your_ckpt_file \
  --output_ckpt weights/nav3r/model_mvsplat_prior.ckpt \
  --output_safetensors weights/nav3r/model_mvsplat_prior.safetensors \
  --verify_strict \
  --in_chans 5
```

## Evaluation

Use GT prior in in-domain eval:

```bash
python nav3r/eval/in_domain.py \
  --weights weights/nav3r/model_gt_prior.safetensors \
  --output_dir eval_results/nav3r/in_domain/hm3d_gt_prior \
  --in_chans 5 \
  --prior_source gt \
```

Use MVSplat prior in in-domain eval:

```bash
python nav3r/eval/in_domain.py \
  --weights weights/nav3r/model_mvsplat_prior.safetensors \
  --output_dir eval_results/nav3r/in_domain/hm3d_mvsplat_prior \
  --in_chans 5 \
  --prior_source mvsplat \
  --mvsplat_ckpt mvsplat/checkpoints/re10k.ckpt
```
Use GT prior in out-of-domain eval:

```bash
python nav3r/eval/out_of_domain_mv_recon.py \
  --weights weights/nav3r/model_gt_prior.safetensors \
  --output_dir eval_results/nav3r/out_of_domain/mv_recon_gt_prior \
  --in_chans 5 \
  --prior_source gt
```

Use MVSplat prior in out-of-domain eval:

```bash
python nav3r/eval/out_of_domain_mv_recon.py \
  --weights weights/nav3r/model_mvsplat_prior.safetensors \
  --output_dir eval_results/nav3r/out_of_domain/mv_recon_mvsplat_prior \
  --in_chans 5 \
  --prior_source mvsplat \
  --mvsplat_ckpt mvsplat/checkpoints/re10k.ckpt
```

## Web Visualization App

### zplusm reconstruction demo (recommended)

```bash
python demo_nav3r.py
```

Default local URL:

```text
http://127.0.0.1:7860
```

On the provided Windows workspace, this command does not install local ML
dependencies. It automatically starts the app on the remote L40S and keeps an
SSH tunnel open while the PowerShell process is running.

This beginner-facing single-page demo follows the STream3R demo workflow:

- upload a video or 2+ images;
- run MVSplat sparse-prior generation and Nav3R reconstruction with one button;
- inspect the colored point cloud and camera frustums in the browser;
- download the final GLB/PLY and the diagnostic MVSplat sparse PLY.

It is locked to the delivered `20260723` zplusm configuration: six input
channels (`RGB + sparse depth + valid mask + continuous confidence`) with
local hint fusion. See
[`visualization/README_ZPLUSM_DEMO.md`](visualization/README_ZPLUSM_DEMO.md)
for the Chinese guide and remote SSH-tunnel instructions.

### Expert diagnostics app

The original two-tab Stage-1/Full diagnostic interface remains available:

```bash
python nav3r/visualization/app.py
```

Its default local URL is `http://127.0.0.1:7870`.
