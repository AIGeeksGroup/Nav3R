# Nav3R: Streaming Scene Reconstruction for Embodied Understanding and Navigation

This is the official repository for the paper:
> Nav3R: Streaming Scene Reconstruction for Embodied Understanding and Navigation
>
> Jiaming Zhao\*, [Ting Huang](https://believeht029.github.io/)\*, Qingxiang Liu\*, [Zeyu Zhang](https://steve-zeyu-zhang.github.io/)\*<sup>†</sup>, and [Hao Tang](https://ha0tang.github.io/)<sup>‡</sup>
>
> School of Computer Science, Peking University
>
> <sup>*</sup>Equal contribution. <sup>†</sup>Project lead. <sup>‡</sup>Corresponding author.
>
> ### [Paper](release_v053/paper_v053/root.pdf) | [Website](https://aigeeksgroup.github.io/Nav3R/) | [Model](https://huggingface.co/AIGeeksGroup/Nav3R)

## 🎥 Nav3R

Streaming reconstruction, real-robot, and navigation videos are on the [project website](https://aigeeksgroup.github.io/Nav3R/).


## ✏️ Citation
If you find our code or paper helpful, please consider starring ⭐ us and citing:
```bibtex
@misc{zhao2026nav3r,
  title        = {Nav3R: Streaming Scene Reconstruction for Embodied Understanding and Navigation},
  author       = {Zhao, Jiaming and Huang, Ting and Liu, Qingxiang and Zhang, Zeyu and Tang, Hao},
  year         = {2026},
  howpublished = {\url{https://github.com/AIGeeksGroup/Nav3R}}
}
```
---

## 🥳Introduction

Nav3R turns streaming scene reconstruction into controlled memory for embodied understanding and navigation. A separate geometric-hint branch conditions causal streaming reconstruction (STream3R) on depth, validity, and confidence. Offline hints come from sparse-view priors (MVSplat); online deployment uses sensor depth directly. Geometrically consistent updates are admitted to a bounded memory that protects goal evidence. A fine-tuned point backbone (PTv3) proposes verified goal clusters, and a gate inserts a cluster into the frozen MTU3D ObjectNav policy only when it is persistent and more confident than the policy's own candidates.

The paper evaluates reconstruction on held-out HM3D and 27 external sequences, Embodied Understanding on pre-registered confirmation sets of new HM3D episodes, and navigation on all 1,000 HM3D ObjectNav-v2 validation episodes, together with a qualitative quadruped real-robot sequence.

![Nav3R progressively reconstructs a persistent 3D scene from streaming observations](assets/nav3r_teaser.png)

## 📦Code and resources

| Resource | Location | Use |
| --- | --- | --- |
| Paper (current version v053) | `release_v053/paper_v053/` | LaTeX source, PDF, figures, and the Figure 2 generator |
| Paper pipeline: code, configs, pre-registrations, records | `release_v053/project/` | Snapshot of the project tree that produced every reported number; paths match the original server |
| Number check | `release_v053/docs/reports/release_prep_20261105/repro/` | Recomputes all 307 result numbers in the paper from a 25-file bundle, CPU only |
| Full restore | `release_v053/restore_from_hf.sh`, `release_v053/README.md` | Restores the complete project (about 190 GiB) from the Hugging Face archives |
| Reconstruction front end | `stream3r/`, `nav3r/`, `mvsplat/`, `configs/`, `eval/`, `app.py` | Streaming reconstruction with sparse-view hints: training, export, evaluation, and a Gradio demo (see `nav3r/README.md`) |
| Earlier releases | `supplements/`, `releases/` | Evidence for earlier paper versions; not needed for the current paper |
| Weights | [Hugging Face `AIGeeksGroup/Nav3R`](https://huggingface.co/AIGeeksGroup/Nav3R) | `nav3r/model_mvsplat_prior_zplusm.safetensors` (deployed reconstruction), `nav3r_v050/s1_ft_v2/` (point backbone and point head), `stream3r/` (STream3R), `nav3r/model_mvsplat_prior.safetensors` and `experiments/nav3r_binary5_retrained_baseline_20260912/` (binary-hint baseline of Table II) |
| Archives | Hugging Face datasets `AIGeeksGroup/Nav3R` and `ZplusM/Nav3R-archive` (private) | Original code, records and weights, including the cluster verifier; training captures, routes, and environments |

HM3D, MTU3D, Sonata, and other public assets are not redistributed; `release_v053/external_sha256.tsv.gz` lists the expected checksums.

## 🧩Method

![Nav3R framework: confidence-conditioned streaming reconstruction, persistent geometry memory with point-semantic goal proposals, and gated insertion into a frozen policy](assets/nav3r_framework.png)

(a) **Streaming reconstruction.** A hint PatchEmbed encodes projected depth, validity, and confidence and adds the hint tokens to the frozen RGB tokens of the causal streaming backbone, weighted by patch confidence.

(b) **Persistent geometry memory.** Calibrated points are admitted only if their depth residuals are small (median ≤ 0.10 m, P90 ≤ 0.20 m) and the camera has moved at least 0.05 m. Admitted points enter a 3 cm voxel map capped at 131,072 points, where goal voxels are protected from eviction. A fine-tuned PTv3 assigns each point a goal probability. Connected clusters of goal points form proposals, and a verifier scores each proposal.

(c) **Gated insertion.** The best proposal is appended to the frozen MTU3D object candidates only if its score is at least 0.6, exceeds the calibrated confidence of the policy's top object, and stays within 1 m over two consecutive decisions. Otherwise the frozen outputs are used unchanged. Point features never enter the policy.

## ⚙️Environment setup

**Reconstruction front end.** Use a Linux machine with an NVIDIA GPU:

```bash
git clone https://github.com/AIGeeksGroup/Nav3R.git
cd Nav3R

conda create -n nav3r python=3.11 cmake=3.14.0 -y
conda activate nav3r
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126  # match your CUDA version
pip install -r requirements.txt
pip install pydantic==2.10.6 setuptools==80.9.0
pip install -r mvsplat/requirements.txt
pip install -e .
```

**Full paper pipeline.** Restore the project and its conda environments from the Hugging Face archives (requires `hf`, `zstd`, `tar`, and read access to both private datasets):

```bash
bash release_v053/restore_from_hf.sh /path/to/new_empty_dir   # succeeds only if it prints RESTORE_OK
```

The pipeline scripts hard-code absolute paths and GPU indices. Place the restored tree at its original path (or bind it there with bwrap), add the public HM3D and model files listed in `external_sha256.tsv.gz`, and install the NVIDIA EGL configuration. See `release_v053/README.md`.

## 🔥Training

**Reconstruction.** The front end trains the hint branch with the Hydra recipe of `nav3r/README.md`:

```bash
python stream3r/train.py experiment=nav3r/nav3r model.nav3r_prior_source=mvsplat
```

The paper's six-channel model adds a 100-step frozen-backbone stage for the confidence channel and uses step 400 of a 500-step schedule. Its exact training code was not preserved; the released `nav3r/model_mvsplat_prior_zplusm.safetensors` is the reference checkpoint.

**Point branch, verifier, and gate.** Each stage is a self-contained package under `release_v053/project/runtime/publication/` with its pre-registration and scripts:

| Stage | Package |
| --- | --- |
| Capture of 600 training episodes with the deployed reconstruction | `bare_redo_train_capture_20261007_r1`, `bare_redo_train_capture_sup_20261007_r1` |
| Semantic replay labels | `bare_redo_gt_train_20261007_r1` |
| PTv3 and point-head fine-tuning, cluster verifier, Platt calibration, score threshold | `bare_redo_p1_20261007_r1` |
| Retention policy selection | `bare_redo_m5select_20261007_r1` |
| Stop-confirmation rule check (the frozen rule was kept) | `bare_redo_confirm_select_20261007_r1` |

Selection uses held-out partitions of the training episodes; the ObjectNav validation split is used only for evaluation.

## 📊Evaluation

**Navigation** on all 1,000 HM3D ObjectNav-v2 validation episodes (success within 0.10 m and 0.25 m; SPL and SoftSPL are fractions):

| Method | SR@0.10 ↑ | SPL@0.10 ↑ | SR@0.25 ↑ | SPL@0.25 ↑ | SoftSPL ↑ | DTG (m) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MTU3D | 65.40 | 0.1801 | 66.40 | 0.1879 | 0.2056 | 2.239 |
| Raw RGB-D memory | 69.40 | 0.1976 | 70.50 | 0.2037 | 0.2187 | 2.089 |
| **Nav3R** | 69.00 | 0.1949 | 70.10 | 0.2012 | 0.2171 | 2.091 |

Nav3R improves SR@0.10 by 3.60 points over MTU3D (95% CI [+1.71, +5.77]). Raw RGB-D memory accumulates noise-free simulator depth through the same point branch; it is a privileged geometric reference that Nav3R matches in navigation.

**Embodied Understanding** on pre-registered confirmation sets of new episodes (category-level overlap between designated and observed goal surfaces, %):

| Method | Fixed trajectory (359 episodes) | Active exploration (360 pairs) |
| --- | ---: | ---: |
| MTU3D | 31.2 | 35.6 |
| **Nav3R** | **33.9** | **39.3** |

The gains are +2.66 points ([+1.88, +3.49]) and +3.69 points ([+1.67, +5.79]).

**Reconstruction** against the five-channel binary-hint model (lower is better): Nav3R reduces all six aggregate errors, by 1.29–3.03% on six held-out HM3D scenes and by 3.58–4.68% on 27 external 7-Scenes and Neural RGB-D sequences.

Recompute every result number of the paper from the bundled per-episode and per-state records:

```bash
cd release_v053/docs/reports/release_prep_20261105/repro
python recompute_paper_tables.py --bundle bundle --tex ../../../../paper_v053/root.tex --out /tmp/nav3r_recompute
```

Full reruns use the restored packages: `bare_redo_closedloop_c1000_E1_20261011_r1` and `bare_redo_closedloop_c1000_e1p1_20261011_r1` (navigation), `bare_paper_ablations_20261012_r2` (navigation ablations), `bare_und_route_ext360_20261011_r1` and `bare_active_osg_conf360_20261012_r1` (understanding). The Table II rerun is described in `release_v053/README.md`. Results are not bit-identical across runs because the PTv3 encoder is nondeterministic.

## 🤖Visualization and real-robot demonstrations

The paper includes a qualitative real-world sequence of a quadruped robot approaching a chair, with egocentric RGB, external views, and reconstruction snapshots:

![Real-world sequence of a quadruped robot approaching a chair](assets/nav3r_realworld.png)

`app.py` is a Gradio streaming-reconstruction demo; it loads `weights/stream3r/model.safetensors`. The real-robot stack is not part of this repository.

## 🧪Verification

- The number check above exits with 0 only if all 307 numbers, 20 logic checks, 418 frozen checks, and the coverage scan pass. The receipt for paper v053 is in `release_v053/receipts/recompute_v053/`.
- `release_v053/receipts/restore_gate_r1/` records a fresh restore from the pinned archives, and `release_v053/receipts/trials/` records small reruns of every pipeline and the full Table II rerun.

## 🫶Acknowledgements

This project builds on STream3R, MVSplat, MTU3D, Sonata and Point Transformer V3, Habitat, and HM3D. We thank their authors and maintainers. Third-party code keeps its original license.
