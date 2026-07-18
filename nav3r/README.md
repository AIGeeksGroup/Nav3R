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

Start app:

```bash
python nav3r/visualization/app.py
```

Default local URL:

```text
http://127.0.0.1:7870
```

Tab `Stage1 MVSplat Sparse`:

- Upload 2+ images
- Click `Preview Uploads`
- Click `Reconstruct Stage-1`
- View reconstructed sparse cloud in browser
- Download `stage1_sparse.ply` and `stage1_sparse.glb`

Tab `Nav3R Full Two-Stage`:

- Upload 2+ images
- Set Nav3R weights (default: `weights/nav3r/model_mvsplat_prior.safetensors`)
- Click `Preview Uploads`
- Click `Reconstruct Nav3R`
- View full reconstruction in browser
- Download reconstructed `ply/glb` (and Stage-1 sparse `ply` when prior is `mvsplat`)
