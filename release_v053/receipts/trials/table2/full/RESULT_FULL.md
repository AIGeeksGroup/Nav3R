# Table II full run, 2026-11-06

## Verdict

**All 33 sequences ran for Nav3R and Binary, and the paper's conclusions do not change.** All six gains stay positive, at nearly the same size, and the per-sequence win counts are unchanged.

- **Printed values:** 10 of the 12 printed values are not reproduced at 4 decimals. They differ by at most 0.15% relative.
- **Binary:** bit-identical to the September full run on all 33 sequences. It uses retrained weights, because the printed column's weights are lost.
- **Nav3R:** this is its first full rerun. It is close to the July records but not identical on any sequence.
- **Pack:** 71.3 MB, and it reproduced all 33 sequences exactly for both models, with the extracted inputs already deleted.

## Table II: printed vs new runs

| Data | Metric | Printed Binary | New Binary | Printed Nav3R | New Nav3R | Printed gain | New gain | Nav3R better (new / July) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HM3D (6) | Raw Acc | 0.6485 | 0.6481 | 0.6289 | 0.6285 | 3.03% | 3.02% | 5/6, 5/6 |
| HM3D (6) | Raw Comp | 1.0345 | 1.0348 | 1.0031 | 1.0034 | 3.03% | 3.04% | 5/6, 5/6 |
| HM3D (6) | Metric Acc | 0.5029 | 0.5021 | 0.4964 | 0.4959 | 1.29% | 1.25% | 5/6, 5/6 |
| HM3D (6) | Metric Comp | 1.0682 | 1.0682 | 1.0422 | 1.0422 | 2.44% | 2.43% | 5/6, 5/6 |
| External (27) | Raw Acc | 0.4831 | 0.4834 | 0.4658 | 0.4663 | 3.58% | 3.54% | 24/27, 24/27 |
| External (27) | Raw Comp | 0.5215 | 0.5217 | 0.4971 | 0.4973 | 4.68% | 4.68% | 27/27, 27/27 |

Would the conclusions change?

- **Sign:** no. All six gains are positive, and "improvements in all six aggregate reconstruction errors" still holds.
- **Size:** the stated ranges become 1.25 to 3.04% on HM3D (printed 1.29 to 3.03) and 3.54 to 4.68% external (printed 3.58 to 4.68). The largest change in any gain is 0.04 percentage points.
- **Aggregates:** Binary moved by at most 0.146% relative and Nav3R by at most 0.114%.

From the July records alone, all 12 values and 6 gains still recompute exactly as printed. Whether to change the printed table is your decision. Nothing was changed.

## Per-sequence comparison

| Comparison | Sequences identical | Numeric fields identical | Largest difference, Table II metrics |
|---|---:|---:|---|
| Binary new vs September full run (same weights) | 33/33 | 1,290/1,290 | 0 |
| Binary new vs July (lost weights) | 0/33 | 66/1,290 | 8.8e-3, 7-Scenes Metric Comp |
| Nav3R new vs July (same weights) | 0/33 | 68/1,356 | 8.1e-3, `stairs/seq-04` Metric Comp |
| Nav3R new vs Sep 12 single-scene record | 1/1 | 8/8 metrics | 0 |

Largest Nav3R relative difference by group: HM3D 0.46%, 7-Scenes 1.41%, Neural RGB-D 0.81%. No September full Nav3R record exists, so July is its only full comparison.

E4's preregistered 1e-3 gate would fail: 65 of 198 values exceed it, across 28 of 33 sequences. The per-sequence shift is therefore real, even though the aggregates barely move. The cause is untested. Code is ruled out for the versions compared on scene 1, which leaves Torch 2.3 vs 2.5 and L40S vs H100 as the likely candidates.

## Inputs

All required inputs are present in `data.tar.gz` (sha `defd8a3b`): 6 of 6 HM3D scenes at 25/25 files, 18 of 18 7-Scenes and 9 of 9 Neural RGB-D sequences with the manifest's exact frame counts. Nothing is missing.

Extracted 28,336 of 247,211 regular members, 10.96 GB, in one streaming pass. The `.pkl` loader caches were not needed.

| Check | Result |
|---|---|
| External selected files vs `external_selected_input_contract.json` | 330/330 sha256 match |
| HM3D files vs `asset_manifest.json` | 46/46 with a record match |
| HM3D files with no per-file hash on record | 104 of 150 |
| `frame_order_sha256`, frame counts, selected frames, all 6 HM3D scenes | All match the September records |

Those 104 files rest on the tar sha and the scene-level checks, plus indirect evidence: Binary is bit-identical on all 6 scenes.

## Pack

Files in `$R/trial/table2/full/`, not uploaded:

| File | Size | sha256 |
|---|---:|---|
| `table2_inputs.tar.zst` | 71,292,271 | `d6f4ae277d88468242c32835a87e73b93df2818cfdc260eb2adbdf6370da37cf` |
| `table2_inputs.files.sha256` (28,337 files) | 3,281,788 | |
| `table2_inputs.tar.zst.sha256` | 88 | |

**The pack holds zero-byte placeholders, by necessity.** The external evaluators count frames by listing `frame-*.color.png` and `images/`, but open only the selected ones. With selected files alone, `_validate_external_inventory` would reject the frame counts, and no code may be edited.

So the pack has 480 real files (73.2 MB), 27,856 zero-byte placeholders and a `README_PACK.txt`. Opening a placeholder is a hard error, so it cannot change a result silently, and no log shows one. Real frames would have added 10.9 GB. It serves these 33 sequences only.

It contains HM3D-derived frames, so keep it private.

Pack test, beyond the one HM3D and one external sequence asked for: `inputs/` was deleted first, the pack was unpacked fresh, and `sha256sum -c` passed. Then all 33 sequences ran for both models.

| Model | Sequences identical to primary run | Numeric fields identical |
|---|---:|---:|
| Nav3R | 33/33 | 1,356/1,356 |
| Binary | 33/33 | 1,290/1,290 |

## Exit codes and runtime

GPU 5, both models in parallel, peak about 8.2 GB each. Full list in `run_ledger.tsv`; `stage1.log`, `stage2.log`, `stage3.log`, `compare_full.json` and `compare_pack.json` sit beside it.

| Step | Exit | Seconds |
|---|---:|---:|
| Need list / extract / verify | 0 / 0 / 0 | 1.2 / 225.9 / 0.3 |
| Rebuild Binary (sha `307619dd`) | 0 | 17.0 |
| Nav3R HM3D / external | 0 / 0 | 296.0 / 387.0 |
| Binary HM3D / external | 0 / 0 | 294.7 / 384.2 |
| Compare | 0 | 0.1 |
| Stage / pack / manifest | 0 / 0 / 0 | 2.0 / 8.1 / 0.7 |
| Unpack / manifest check | 0 / 0 | 1.4 / 0.5 |
| Pack run: Nav3R HM3D / external | 0 / 0 | 308.0 / 408.5 |
| Pack run: Binary HM3D / external | 0 / 0 | 311.6 / 396.1 |
| Pack compare | 0 | 0.1 |

Run logs have 0 failure lines and 0 mentions of `_orig`.

## How it was run

- **Nav3R:** `hm3d_phase3am_frozen` and `external_phase3aq`, called directly with the E4 natural-arm arguments plus the overlay. The E4 runner itself still cannot run: its transfer manifest is missing and it has no overlay. All 33 audit rows show intervention `none` and 0 changed values.
- **Binary:** `trial_binary_eval.py` and `trial_binary_external_eval.py`. They differ from the frozen argv in 3 and 4 path arguments only. No protocol mismatch against the saved configs.
- **External runs:** working directory set to the folder holding `data/`, as the evaluator requires.
- **`_orig`:** only `data.tar.gz`, its member list, and the public-model links (ZPlusM, MVSplat, initializer, adapter).
- No pipeline code was edited, nothing was uploaded, and there were no other downloads.

## Not exercised

- The original Binary weights `a8150018`, which are lost. The Binary column can only be regenerated with the retrained weights.
- A run with public models re-fetched from HF. The links still read from this server.
- Any other machine, GPU or the July environment, so the cause of the Nav3R shift stays untested.
- Repeat runs for variance. The zero difference between primary and pack runs suggests this stack is deterministic.
- The other E4 arms, and retraining. Neither is part of Table II.

## Cleanup

Deleted: extracted inputs, pack stage, unpacked pack test, rebuilt Binary weights. This folder is now 79 MB. `$R/table2_full/dl/data.tar.gz` was not touched; deleting it is your call once the pack is uploaded.
