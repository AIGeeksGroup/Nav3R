# Table II restore trial, 2026-11-06

## Verdict

**Partial pass. The Table II evaluation runs from the restored archive only with two workarounds, and only on 1 of 33 sequences.**

- On `hm3d-QHhQZWdMpGJ`, Nav3R and Binary both ran real inference. Each reproduced its September H100 record bit for bit.
- Neither run matches the numbers printed in Table II exactly. Those come from the July runs: the Binary weights are lost, and Nav3R moved by up to 0.46% on this scene.
- The archive alone cannot run anything: the dependency overlay lost its compiled files, and no test inputs are in it.
- The other 5 HM3D scenes and all 27 external sequences cannot run without `data.tar.gz`. So the two External rows of Table II had no inference at all.

## Frozen versus reproduced, hm3d-QHhQZWdMpGJ (8 views, GPU 5)

Nav3R, weights `68d30653`:

| Metric | July record (Table II source) | Sep 12 rerun record | Trial, supplement recipe | Trial, E4 natural arm |
|---|---:|---:|---:|---:|
| Raw Acc | 0.27995736 | 0.27946001 | 0.27946001 | 0.27946001 |
| Raw Comp | 0.25660298 | 0.25619369 | 0.25619369 | 0.25619369 |
| Metric Acc | 0.27099495 | 0.26975243 | 0.26975243 | 0.26975243 |
| Metric Comp | 0.24189706 | 0.24101146 | 0.24101146 | 0.24101146 |

Binary, retrained weights `307619dd`, rebuilt from the public initializer and adapter:

| Metric | Historical `a8150018` (Table II source, weights lost) | Sep 12 `hm3d_eval_r1` | Trial |
|---|---:|---:|---:|
| Raw Acc | 0.26460001 | 0.26234337 | 0.26234337 |
| Raw Comp | 0.24060439 | 0.23920745 | 0.23920745 |
| Metric Acc | 0.25954098 | 0.25645658 | 0.25645658 |
| Metric Comp | 0.23474574 | 0.23251340 | 0.23251340 |

| Comparison | Result |
|---|---|
| Nav3R trial vs Sep 12 record (both recipes) | Identical: 73 of 73 numeric fields, runtime and peak memory excluded |
| Binary trial vs Sep 12 record | Identical: 62 of 62 numeric fields, same exclusions |
| Nav3R trial vs July record | Max difference 1.24e-3 (0.46%) on the 4 Table II metrics, 2.07e-3 over 8 metrics |
| Binary trial vs historical record | Max difference 3.08e-3 (1.19%) on the 4 Table II metrics, 3.23e-3 over 8 metrics. Different weights, so identity is not expected |

These were real runs, not copied files. Metrics files are timestamped today, and inference took 54.3 s against 37.7 s in the record.

The two Nav3R code versions gave identical results here, so that code difference is not what moved the July number. Torch 2.3.0 vs 2.5.0 and L40S vs H100 are the likely cause, but this was not tested.

**This scene cannot check the direction of the gain.** It is the one HM3D scene of six where Nav3R is worse than Binary on Raw Acc, in the frozen records and in this trial. That agrees with the records. It says nothing for or against the aggregate gain.

## Recomputation from records (no inference)

All 12 values and 6 gains of Table II recompute exactly from the per-sequence records in the restored tree (`stage_e.log`).

With the retrained Binary in place of the lost weights, gains would be 2.97, 3.06, 1.14, 2.43, 3.65 and 4.72%, against 3.03, 3.03, 1.29, 2.44, 3.58 and 4.68% in the paper. That mixes retrained Binary numbers (H100) with Nav3R numbers from July.

## What the evaluation needs, and where it is

| Input | Needed for | Where it is now |
|---|---|---|
| 25 files per HM3D scene: 8 RGB, 8 depth, 8 camera, 1 metadata (about 2.8 MB) | 6 scenes | Restored tree: 0 of 150 |
| `hm3d-QHhQZWdMpGJ` | Complete | `reconstruction_test_inputs.tar.gz`, public HF model repo, 114,750,287 bytes |
| `hm3d-Qpor2mEya8F` | 21 of 25 | Same tar. Depth 00170, 00213, 00255, 00298 are missing, and the run stops with an error at 00170 |
| 4 other HM3D scenes | 0 of 25 each | Only in `data.tar.gz` |
| 330 external files, 56,674,108 bytes | 27 sequences | Only in `data.tar.gz`, or re-fetched from upstream |
| Nav3R weights, MVSplat, Binary initializer and adapter | All runs | Public HF, except MVSplat, which comes from upstream |

`data.tar.gz`: private dataset `AIGeeksGroup/Nav3R`, 36,492,507,797 bytes, sha `defd8a3b`. The September preflight read all 162 selected frames from it. It was not downloaded in this trial.

`eval_results.tar.gz` holds old outputs and GT `.ply` files, not evaluator inputs.

HEAD requests (no content fetched) confirmed on public HF `main`, commit `b1e4e151`, with matching size and LFS sha: the tar (`48227952`), adapter (`bd46aee5`), ZPlusM (`68d30653`), initializer (`112dd82a`).

## Missing files

| Path (under `runtime/publication/` unless stated) | In $W? | Size | Tier | Effect |
|---|---|---|---|---|
| `nav3r_v030_supplement_20260911/reconstruction_dependency_overlay_r2_20260912/`: 2,391 of 4,530 files, including 19 numpy `.so`, 3 `numpy.libs`, 1 protobuf and 1 setproctitle `.so` | Yes | Directory 114.6 MB, 86.4 MB missing | none: the package is not a tier-1 directory, so only small text files were kept | **Blocker for every run.** numpy fails to import. Not on HF as far as found |
| `nav3r_v030_supplement_20260911/completion_r2_20260912/reconstruction_test_inputs.tar.gz` | Yes | 114,750,287 | none | **Blocker.** Public HF copy exists, but the file is not in the archive |
| `.../completion_verified_r2_20260912/reconstruction/` and `completion_hub_redownload_verified_20260912/reconstruction/` | Yes | Extracted form of the tar | none | Same content as the tar |
| HM3D test frames of 4 scenes, plus 4 depth files of `Qpor2mEya8F` | No | About 2.8 MB per scene | none | 5 of 6 HM3D scenes cannot run |
| External inputs: `icra2027_v011_new_experiments_20260831/remote_assets/e4/data/{7scenes,neural_rgbd}` | No, deleted 10-05 (17.1 GB extracted) | 56.7 MB selected | none | No external run |
| `.../remote_assets/e4/external_archives/{7scenes,neural_rgbd}.tar.gz` | No, deleted 10-05 | 37.9 GB | none | Only the sha is recorded (`66b05f2a`, `d226569c`). The log says `hf download` but not which repo |
| `.../remote_assets/e4/data/processed_hm3d_transfer_manifest.json` | No | Unknown, sha pinned `8e6f91e0` | none | `run_e4_confidence_sensitivity_h100.sh` exits 1 at its file check |
| `physbench_binary5_reproduction_20260912/formal_r1/*` | No, deleted 10-05 | Small receipts plus 4.76 GB model | none | `launch_evaluations.py` and `compare_reproduction.py` exit 1. Receipts are inside the restored `binary5_reproduction_small_delivery.tar.gz` |
| `physbench_binary5_reproduction_20260912/training_data/processed_hm3d/scans_test` | Dangling link in both trees | None | n/a | Points at the deleted `original_archive_extracted` |
| Binary weights `a8150018` | No | 4.76 GB | lost | Table II Binary column cannot be rerun with its original weights |

`hub_download_verification_r1/restored_from_hub.safetensors` is marked `public` in `external_sha256.tsv.gz`, but no such file is on HF. Its restored-tree link breaks after the wipe. It must be rebuilt from initializer and adapter, which this trial proved works (16.5 s, sha `307619dd`).

The conda environments are complete apart from `.pyc` files. `training_dependency_overlay_r1` kept all 28 `.so` files and worked.

## Workarounds used

1. **Overlay read from `_orig`**, not from the restored tree. Runs did not start without this.
2. **`reconstruction_test_inputs.tar.gz` taken from `_orig`**, extracted into the trial folder. Its sha matches the published HF sha, and all 1,065 files passed the per-file hashes in the restored `asset_manifest.json`.
3. **Thin Binary driver** `trial_binary_eval.py`, because `run_historical_eval.py` cannot be limited to one scene. Compared with the frozen argv, it differs in 4 arguments only: data root, weights path, output, scene list.
4. **E4 evaluator called directly**, with arguments copied from the E4 runner plus the overlay.
5. Public model links in the restored tree point at `_orig`, as `gate_prepare.py` sets them up.

After the runs I deleted my rebuilt weights (4.5 GB) and my extracted `inputs/` copy from this folder. `run_b_inputs.sh` recreates both in under 20 s while `_orig` exists.

No pipeline code was edited. Running Python left `__pycache__` in the restored tree. `run_historical_external_eval.py` created one empty probe directory there, which I removed. No package file in the original tree changed.

## Other defects found

- **E4 runner crashes without the overlay.** It has no overlay on PYTHONPATH and segfaults at `in_domain.py:853`, in `o3d.utility.Vector3dVector`, with env numpy 2.0.1 and open3d 0.17.0 (exit 139, reproduced twice). With the overlay's numpy 1.26.4 it runs. The env matches the original, so this is not a restore fault, but it was not tested outside the sandbox.
- **E4 smoke external manifest cannot pass the evaluator.** `_load_external_manifest` rejects it: wrong `status`, no `total_sequence_count`. Exit 1 before any data is read.
- **E4 has no results.** Only `e4_confidence_archived_natural_references` exists in `results/`. Table II rests on those archived references, not on an E4 run.
- **E4's own 1e-3 reproduction gate would fail on this scene:** Metric Acc 1.24e-3, Raw NC 2.07e-3, Metric NC 1.84e-3.
- `numpy-2.2.6.dist-info` sits beside numpy 2.0.1 code in the env, in both trees. The E4 freeze file records 2.2.6.

## Commands

Sandbox: `bash $R/restore_test/sbx.sh bash $HOME/trial/table2/<script>`, with `HF_HUB_OFFLINE=1`. Scripts and logs are in this folder; `run_ledger.tsv` has every exit code. GPU 5, peak 8.0 GB.

| Step | Command | Exit | Seconds |
|---|---|---:|---:|
| A | `launch_evaluations.py` | 1 | under 1 |
| A | `compare_reproduction.py` | 1 | under 1 |
| A | `run_e4_confidence_sensitivity_h100.sh smoke` | 1 | under 1 |
| B | Extract tar, verify 1,065 hashes | 0 | 0.9 |
| B | `restore_adapter_weight.py` | 0 | 16.5 |
| C1 | `run_reconstruction_check.py`, restored overlay | 1 | 4.1 |
| C2 | E4 evaluator, no overlay | 139 | 36.8 |
| C2 | E4 evaluator, restored overlay | 1 | 0.1 |
| C3 | `trial_binary_eval.py`, restored overlay | 1 | 0.1 |
| D1 | `run_reconstruction_check.py --dependency-overlay <_orig overlay>` | 0 | 96.3 |
| D2 | E4 evaluator, `_orig` overlay on PYTHONPATH | 0 | 78.5 |
| D3 | `trial_binary_eval.py --overlay <_orig overlay>` | 0 | 78.9 |
| D5 | E4 evaluator, no overlay, fault handler | 139 | 31.1 |
| D6 | Nav3R on `hm3d-Qpor2mEya8F` | 1 | 28.4 |
| D7 | External, E4 smoke manifest | 1 | 9.0 |
| E1 | External, formal manifest: `FileNotFoundError` on `e4/data/7scenes` | 1 | 8.6 |
| E2 | `run_historical_external_eval.py`: `FileNotFoundError` on `original_archive_extracted` | 1 | 0.1 |

## Not exercised

- 5 of 6 HM3D scenes and all 27 external sequences, so no aggregate and no gain was reproduced by inference.
- `out_of_domain_mv_recon.py` never reached model loading or metrics.
- The original Binary weights.
- A run from HF alone: overlay, tar and public models were read from the original tree on this server. The public files were confirmed on HF by HEAD only (MVSplat not checked).
- A different machine or GPU: this is the same host, driver and H100 type as the records.
- The contents of `data.tar.gz`, and any rebuild of the overlay from `reconstruction_overlay_requirements.txt`.
- Nav3R has still never been rerun beyond this one scene on the new stack.

## Recommended before the wipe

1. Add the complete `reconstruction_dependency_overlay_r2_20260912/` (114.6 MB) to the archive.
2. Add `reconstruction_test_inputs.tar.gz`, or at least record it as a required public input. If that public copy is ever removed, the archive has none.
3. With one download of `data.tar.gz`, cut a Table II input pack of about 75 MB (6 scenes at 2.8 MB plus 56.7 MB external) and keep it private with hashes.
4. Then run all 33 sequences for both models. September timing was about 6 to 7 minutes per dataset group. This would measure how far Nav3R really moved from Table II.
