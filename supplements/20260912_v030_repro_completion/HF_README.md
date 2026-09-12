# Nav3R v030 reproduction inputs — additive release, 2026-09-12

This directory supplements existing releases; it does not replace historical experiments or checkpoints. It contains no videos or large intermediate feature banks.

Code and detailed Chinese instructions are in [the GitHub supplement](https://github.com/AIGeeksGroup/Nav3R/tree/main/supplements/20260912_v030_repro_completion), initially merged through PR #7. The latest publication receipts and single-scene inference audit are in [GitHub PR #8](https://github.com/AIGeeksGroup/Nav3R/pull/8). The repositories require access permission while private.

Publication verified on 2026-09-12: all three archives and all 1,325 extracted files were independently downloaded into a fresh server cache and SHA-256 verified. The immutable **data revision** is `d8345658943f3adda9f36f6eb1276a7c1194294a`; later README changes do not replace this pinned data revision. All 2,633 pre-existing main paths were preserved.

## Contents

- `cache_regeneration.tar.gz`: original episode selections, records, labels, provenance, donor index and project-specific upstream adapters needed by the documented cache regeneration workflow. Public HM3D and third-party models must be obtained separately under their terms.
- `static_figures.tar.gz`: source point clouds, camera arrays, observations and fixed selections for Figures 1–3; these are data, not videos.
- `reconstruction_test_inputs.tar.gz`: the available historical preprocessed HM3D subset, **not the complete 63-scene dataset**. Consult `reconstruction_input_contract.json` for missing inputs.
- `asset_manifest.json`: archive sizes/hashes and all 1,325 extracted file hashes.
- `external_selected_input_contract.json`: exact public external evaluation selections and 330 file hashes.
- `static_source_verification.json`: numerical audit of the fixed figure sources.

## Restore on a research server

Use the immutable HF commit recorded in the GitHub supplement's `STATUS.json`:

```bash
cd supplements/20260912_v030_repro_completion
python tools/restore_completion.py --revision d8345658943f3adda9f36f6eb1276a7c1194294a --output /data/nav3r_v030_completion
python tools/verify_figure_inputs.py --assets /data/nav3r_v030_completion --output /data/figure_input_audit.json
```

The restore command requires a new output directory and verifies both archives and every extracted file. Do not confuse successful restoration or recomputation of historical metrics with a new model-training or closed-loop navigation reproduction.

## Explicit remaining limits

The full original HM3D reconstruction train/validation/test inputs are not recovered. Re-acquiring different trajectories is not an exact replacement. End-to-end regeneration of the large navigation feature caches and retraining are not yet independently validated. The original trained five-channel Binary baseline checkpoint remains a separate, deferred gap. This release does not claim that every paper experiment is already reproducible from scratch.

See `CACHE_REGENERATION_ZH.md` and `RECONSTRUCTION_AND_FIGURES_ZH.md` in the GitHub supplement for dependencies, commands and the precise boundaries of each verification.
