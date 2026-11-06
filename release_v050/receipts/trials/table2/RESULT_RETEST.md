# Table II retest on fixed archive, 2026-11-06

## Verdict

**Pass for the retest as scoped.** On archive revision `6904cecc` (90/90 manifests, RESTORE_OK), the overlay and test tar come from the restored tree and all three evaluations run. Nothing was read from `_orig` for those two.

- The overlay works without its `.pyc` files.
- The numbers are still identical to the September records.
- Both blockers from `RESULT.md` are closed. Coverage has not changed: this is still 1 of 33 sequences.

## Results, hm3d-QHhQZWdMpGJ (8 views, GPU 5)

| Step | Exit | Wall s | Inference s | Peak MB |
|---|---:|---:|---:|---:|
| Tar sha256 check | OK | under 1 | | |
| Extract tar | 0 | 0.7 | | |
| Verify 1,065 per-file hashes | 0 (0 bad) | 0.2 | | |
| Rebuild Binary weights (sha `307619dd`) | 0 | 16.8 | | |
| D1 Nav3R, `run_reconstruction_check.py` | 0 | 75.0 | 40.5 | 8031.8 |
| D2 Nav3R, E4 natural arm with overlay | 0 | 72.8 | 41.9 | 8031.8 |
| D3 Binary, `trial_binary_eval.py` | 0 | 71.4 | 39.8 | 8024.7 |
| Compare | 0 | 0.0 | | |

Tar sha `48227952da326323e4fa517ff481e68a9de49a9528e64c49b53f6b847ea08bde` matches both the published receipt and `asset_manifest.json`.

| Metric | Nav3R Sep 12 record | D1 and D2 | Binary Sep 12 record | D3 |
|---|---:|---:|---:|---:|
| Raw Acc | 0.27946001 | 0.27946001 | 0.26234337 | 0.26234337 |
| Raw Comp | 0.25619369 | 0.25619369 | 0.23920745 | 0.23920745 |
| Metric Acc | 0.26975243 | 0.26975243 | 0.25645658 | 0.25645658 |
| Metric Comp | 0.24101146 | 0.24101146 | 0.23251340 | 0.23251340 |

| Comparison | Result |
|---|---|
| D1 vs Sep 12 record | Identical, 73/73 numeric fields, max difference 0 |
| D2 vs Sep 12 record | Identical, 73/73 numeric fields, max difference 0 |
| D3 vs Sep 12 record | Identical, 62/62 numeric fields, max difference 0 |
| Nav3R vs July record (Table II source) | Unchanged from the first trial: max 1.24e-3 on the 4 Table II metrics |
| Binary vs historical record (Table II source) | Unchanged from the first trial: max 3.08e-3. Different weights |

Runtime and peak memory are excluded from the field counts. These are new runs: metrics files are timestamped 05:44 to 05:46 today.

## Overlay without .pyc

- Before the runs the overlay had 0 `.pyc`, 0 links, and all 24 `.so` files.
- `PYTHONDONTWRITEBYTECODE=1` was set, so every import compiled from source. After the runs it still had 0 `.pyc`, and the shared tree was not changed.
- numpy resolved to 1.26.4 from the restored overlay path, and `_multiarray_umath` is mapped from that same path in `/proc/self/maps`.
- Run logs contain 0 mentions of `_orig`.

## New finding

**4 overlay files were not restored:** `skvideo/datasets/data/{bigbuckbunny,bikes,carphone_distorted,carphone_pristine}.mp4`, 2,161,427 bytes in total. They are in $W, tier none, dropped by the `.mp4` skip rule. The other 2,539 non-`.pyc` files match by name and size.

They are `skvideo` sample videos. None of the three runs needed them, and no log mentions `skvideo` or a traceback. No action is needed for Table II. The overlay in the archive is therefore not byte-complete, which only matters if someone claims it is.

## `_orig` still in use

The overlay and tar are clean. Four public files still resolve into `_orig` through the `gate_prepare.py` links. The brief named only the initializer, so the other three are listed for your decision:

| File | Check in this retest |
|---|---|
| Binary initializer `model_mvsplat_prior.safetensors` | sha verified by `restore_adapter_weight.py`; on public HF (HEAD, earlier today) |
| Binary adapter `binary5_retrained_adapter.safetensors` | sha verified by `restore_adapter_weight.py`; on public HF (HEAD, earlier today) |
| ZPlusM `model.safetensors` | sha asserted by `run_reconstruction_check.py`; on public HF (HEAD, earlier today) |
| MVSplat `re10k.ckpt` | sha asserted by `run_reconstruction_check.py`; upstream source not checked |

D1 cannot run without ZPlusM and `re10k.ckpt`, and the rebuild needs the adapter, so there was no version of this retest without them.

## Not exercised

- 5 of 6 HM3D scenes and all 27 external sequences. They still need `data.tar.gz`, which stayed untouched. The tar holds only one complete scene.
- Any aggregate or gain, by inference.
- A run with the public models actually re-fetched from HF.
- The packaged entry points `launch_evaluations.py`, `compare_reproduction.py` and the E4 runner. They were not rerun, and the file gaps behind their first-trial failures were outside this fix. D2 still calls the E4 evaluator directly.
- A different machine or GPU.

`RESULT.md` is kept as the record of the first trial. Its two blockers are superseded by this file; its other findings stand.

Rebuilt weights and extracted inputs were deleted after the run. No pipeline code was edited, and no downloads were made. Logs: `retest/retest.log`, `retest/run_ledger.tsv`, `retest/compare.json`.
