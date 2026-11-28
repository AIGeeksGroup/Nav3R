# Training-chain trial from the Hugging Face restore (2026-11-06)

## Verdict

The Nav3R point-branch training chain runs from the restored archive, with **one blocker**.

- **Blocker:** `STAGE=rows` crashes at startup, because a 645,898-byte verifier checkpoint is not in the archive. `--check-proposer 0` avoids it, or the file can be added before the wipe.
- **Everything else ran.** The prepared clouds were regenerated in full (600/600 episodes match the frozen summary). The verifier retrained byte-identically from the frozen rows.
- **This is not a full retrain.** S1 stopped at step 400 of 1851, and fresh rows covered 13 of 600 episodes.

## Missing files

Both exist in `$W`. Neither is in any tier list: `tier()` in `build_save_list.py` returns `none` for them.

| File (under `runtime/publication/`) | Bytes | sha256 | Stops | Tier |
|---|---|---|---|---|
| `bare_s1_pointsem_finetune_20260921_r1/runs/verifier_ft_e2_purity30/verifier_mlp_hand_ptv3.pt` | 645,898 | `ee4b3147342a28ffebdc15670da530c23d5823363bc65327b45aa37897f72937` | `STAGE=rows` with default arguments (`FileNotFoundError` at `p1_proposals.py:57`) | none (weights, tier-1 class) |
| `bare_f3_input_fusion_20260919_r1/runs_strict/s_q_mlp_s42/best_head.pt` | 804,240 | `5438dfc725d53319787214d004f43a1516c0e755a55a8a6585c2e518020c58b7` | `tests/t_chain_v2_1.py` (rc=1) | none (weights, tier-1 class) |

- **Why they were left out:** `tier()` keeps a `.pt` only under a `WEIGHTS` directory. `runs/s1_ft_e2` is listed; its sibling `runs/verifier_ft_e2_purity30` is not. `.pt` is also not in the small-text rule.
- **Authentic copies:** both sha256 values match the pins in `bare_depthspin_rerun_20261006_r1/package_config.json`.
- **Likely side effect (inferred, not run):** that package pins these files for arms `head_q_dec` and `p3mh_M5t09`, so its sha checks should fail after the wipe.
- **Static scan:** 255 distinct paths in 193 text files of the 10 chain packages. Exactly these two exist in the original and not in the restored tree. The scan reads literal paths only.
- **Wider class:** 340 of 365 `.pt/.pth/.ckpt` files in `publication/` are absent from the restored tree (24.11 GiB, 299 under 16 MiB). Most look exploratory and may be deliberate. This is a count only; I did not check whether any is needed elsewhere.

Recommendation: add both files (1.4 MB in total) before the wipe. Nothing was uploaded.

## Setup

- **Restore:** `RESTORE_OK`, 85 manifests, 0 failed, 178 GiB. `gate_prepare.py`: 0 links made, 5875 already present.
- **Runner:** every stage ran as `bash $R/restore_test/sbx.sh bash $HOME/trial/train/drivers/<stage>.sh`.
- **Python:** `$W/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python`, cwd = package dir. The GT stage used the `habitat39` env; `mh_eval` used `miniconda3/envs/physbench-objectnav-main`.
- **GPUs:** 5 for non-habitat, 4 for habitat. Highest usage seen was about 54 GiB of 80.
- **Exact commands:** `stage_log.tsv` has every command, exit code and runtime. Scripts are in `drivers/`.
- **Sample:** 13 episodes (6 training, 4 selection, 3 confirmation; 96 clouds), including 2 with rollbacks. List in `sample_idents.txt`.

## Results by stage

`rc` = exit code. Time is wall clock on a shared machine.

| Stage | Command (short form) | rc | Time | Compared with frozen | Result |
|---|---|---|---|---|---|
| prepare, sample | `s1_prepare_clouds_v2_1.py --gt-root $GT --out ... --procs 6 --episodes $SAMPLE` | 0 | 50 s | Per-episode clouds, points, label histogram, rollbacks | 13/13 equal |
| prepare, full | same, `--procs 24`, all episodes | 0 | 595 s | Same, plus ident index | **600/600 equal**; 5,170 clouds; 514,271,092 points; 8 rollbacks; index byte-identical |
| S1, sample | `s1_finetune_pointsem_v1.py ... --epochs 6 --eval-every 20 --sel-limit 12` | 0 | 107 s | None possible | 61 steps; best stayed at step 0, so the saved checkpoint equals the init |
| S1, original args on regenerated clouds | `... --epochs 2 --eval-every 400`, stopped by my driver after step 400 | 143 (my kill) | 767 s | Frozen log | Partition and class counts equal; LR equal; loss within 0.0003 at every printed step, equal to 4 digits at 250-400; step-0 mIoU 0.46163 vs 0.46170; step-400 mIoU 0.48269 vs 0.48289 |
| gate, sample | `s1_eval_ckpt_v2.py ...` for 4 checkpoints | 0 | 36-39 s each | None (27 clouds) | Ran for trial, frozen, old and R2-init |
| gate, full | same, 742 confirmation clouds | 0 | 419-685 s each | `gate_*.json` | Deployed mIoU: new 0.53564 vs 0.53562; old 0.53513 vs 0.53510; R2-init 0.45716 vs 0.45718. Per-class support equal (new). Same gate decision |
| rows, as written | `p1_stream_rows_v2_1.py ...` | **1** | 17 s | n/a | **Crashes on the missing verifier** |
| rows, archive only | same + `--check-proposer 0`, frozen S1 | 0 | 371 s | Frozen rows | See "Rows" below |
| rows, cross-check on | default args + private overlay of the missing file, 2 episodes | 0 | 103 s | Deployed `PointProposer` | 3/3 decisions match |
| rows, fine-tuned S1 | step-400 checkpoint, 13 episodes, `--check-proposer 0` | 0 | 330 s | None | Hand-off works |
| rule-D flags | `p1_rule_d_flags_v2_1.py ...` | 0 | 42 s full | `rule_d_flags_v2_1.jsonl` | **5,170/5,170 rows identical** |
| verifier, frozen rows | `p1_train_verifier_v2_1.py` | 0 | 9 s | `.pt` sha256 | **Byte-identical** (seed 123, epoch 1, selection AUROC 0.935889) |
| Platt, frozen rows | `p1_calibrate_v2_1.py` | 0 | 18 s | `calibration.json` | Identical: a=0.3573775190704389, b=-1.1643000513971726 |
| theta E1+P1, frozen rows | `p1_theta_q_e1p1_v1.py` | 0 | 19-20 s | `theta_q_e1p1.json` | theta 0.6, persist 2; all 16 cells and the diagnostic identical (frozen and retrained verifier) |
| theta v2_1, frozen rows | `p1_theta_q_v2_1.py` | 0 | 20 s | `theta_q.json` | theta 0.3; grids identical |
| tail on 13-episode rows | verifier, Platt, both theta scripts (frozen, sample and fine-tuned S1) | 0 | 5-22 s each | None | All ran; 0 alignment errors |
| unmodified chain script | `STAGE=ruled`, `STAGE=verifier` of `run_p1v2_chain_v2_1.sh` | 0 | 33 s, 60 s | Output files | Verifier, calibration, results and sensitivity files **byte-identical**; `theta_q.json` differs only in its `rule_d` provenance block |
| M0 check | `m0_replay_check_v2.py --limit-episodes 30` | 0 | 299 s | `m0_check_full.json` rows | 278/278 rows identical. All 5,170 decisions also passed the fatal sha check inside full prepare |
| capture, 2 episodes | `capture_one.py OUT IDX 4` (production `config()`, output path moved) | 0 | 159 s, 765 s | Frozen record and caches | See "Capture and GT" below |
| GT export and labels | `gt_cloud_export_v2.py`, `train_semantic_labels_v2.py`, `--shard 105 --nshards 145` | 0 | 39 s, 81 s | Frozen GT and labels | **19/19 clouds bit-identical; 19/19 label rows identical** |
| m5select | `mh_eval_v2_3.py` on frozen replay; `m5_ta_rows_v2.py` full; `m5_replay_v2.py` on 2 TA episodes | 0 | 11 s, 23 s, 641 s | Frozen outputs | Eval and TA rows differ only in `provenance`; M5t09 adopted again. 243 replay rows: differences only in timing, `props` (5) and `n_above_tau` (3) |
| sup capture | `m0_replay_check_v2.py --run-glob cap_sup_chunk* --limit-episodes 8` | 0 | 73 s | Recorded map sha | 53/53. Sup feeds the identity head, not this chain |
| `t_crash_resume_v2_1.py` | package test | 0 | 180 s | Frozen JSON | PASS; same 24 vs 23 cluster counts as the frozen note |
| `t_chain_v2_1.py` | package test | **1** | 73 s | n/a | Fails on the missing old head |
| `t_chain_v2_1.py` + overlay | same, old head exposed | 0 | 132 s | Frozen JSON | PASS; all 6 negative cases and all compared values equal |

### Rows: differences are run-to-run noise

I ran the same command twice to measure the noise floor.

| Pair | Decisions fully equal | Map sha equal | Clusters with different size | `cfeat` bit-exact |
|---|---|---|---|---|
| trial vs frozen | 71/96 | 82/96 | 56 | 60/358 |
| repeat vs first trial | 68/96 | 79/96 | 70 | 183/358 |
| repeat vs frozen | 70/96 | 81/96 | 60 | 60/358 |

- Decision keys are identical. Cluster totals are 359 vs 359, with 358 shared cluster keys.
- `purity_target` difference is 0 on every compared cluster.
- Two runs of the same command differ from each other as much as from frozen, so the mismatch is PTv3 nondeterminism, not an archive fault.
- Caveat: same-day runs agree bit-exactly more often than either does with October (183 vs 60). The cause is unknown; the size of the difference is the same.
- Regenerated rows will therefore not be identical to the frozen rows, and retraining on them will not give a byte-identical verifier. The frozen rows are saved, so the paper's verifier is safe.

### Capture and GT

| Episode | Result | Actions | Map sha | Inflow arrays | Head caches | Audits |
|---|---|---|---|---|---|---|
| idx 9 (fc85a4ebdc9d) | failure, DTG 3.3729 | 97/97 identical | 6/6 | bit-exact | qfeat <= 0.002, logits <= 2.2e-4 | pass |
| idx 4 (edd97f958883) | success, DTG 0.0507 | 128/128 identical | 6/6 | bit-exact | qfeat <= 0.0039, logits <= 5.8e-5 | pass |

Headline metrics (success, SPL, final DTG, steps, collisions, path length) are identical for both. Audits are the production assertions in `run_redo_capture_v1.py`.

## Workarounds

The shared restored tree was not changed: 0 new or changed files in the 10 packages I checked. No pipeline code was edited.

1. **`--check-proposer 0`** on archive-only rows. This is the only change to the rows command, and it needs no borrowed file.
2. **Files borrowed from the original.** Both missing files were linked from `$HOME/_orig` through a private nested-bwrap overlay of their directories, for two runs only: `rows_frozenS1_check_overlay` and `test_chain_overlay`. I did not link them into the shared tree, so the other trial agents can still see the gap. Those two runs prove nothing about the archive alone.
3. **Output redirection.** Chain commands were copied into drivers with outputs moved to the trial folder. For the unmodified chain script and the tests, writable copies of `runs/`, `logs/` and `tests/` were bound over the originals.
4. **GT scripts** refuse to write outside their package, so the trial folder was bound over the package's `smoke/` directory.
5. **Capture** used a driver with the production `config()`, changing only the output path.

## Failed or stopped runs

- **My sequencing error:** the first `trialS1` tail started before its rows finished and read 8 of 13 episodes. I caught this from the episode count and reran it. The invalid output is in `runs/verifier_trialS1_partial8_INVALID`; the `*_trialS1` entries in `stage_log.tsv` without `_rerun` are that invalid run.
- **Full M0 check:** I stopped my own run after 1,132 s (rc=143). It took 5,774 s in October, and full prepare already applied the same sha check. I ran 30 episodes instead.
- **`m5_ta_rows_sample`** rc=1: the script refuses `--episodes` with selection components, by design. The full production command then passed.
- **First GT attempt** rc=1: the package write guard refused my output path; see workaround 4.
- **Fine-tune replay** rc=143: stopped by my driver on purpose, 45 s after the step-400 evaluation. The checkpoint save had finished first.

## Not exercised

- Full 1851-step S1 run. The final frozen checkpoint and its 0.5455 selection mIoU were not reproduced.
- Rows for all 600 episodes (13 only), so verifier, Platt and theta were not run on fresh full-size rows.
- Sample metrics are not meaningful: for example, confirmation AUROC is about 0.5 on 13 episodes. Those runs show only that the code path works.
- Chain script stages `check`, `prepare`, `finetune`, `gate`, `rows` and `cleanup` as a script. Their commands ran through drivers, except `cleanup`.
- Prepared cloud content hashes: the frozen clouds were deleted, so I compared counts, histograms and downstream metrics.
- Training of the R2 head, old S1 `s1_ft_e2`, identity head and confirmation selection. Their outputs were only loaded. Old S1 cannot be retrained from the archive, because its 69 GiB prepared clouds were deliberately not saved. The current chain does not read them.
- Any machine other than H100-1. System libraries came from the host, and public models and HM3D came from links to the original, not a fresh download.
- Closed-loop navigation and the understanding evaluations.

## Storage

- Deleted my 27 GiB of regenerated clouds and the trial overlays and checkpoints. The trial folder is now about 55 MB.
- Kept logs, comparisons, summaries, small rows and `evidence/`.
- An empty `/dev/shm/nav3r_redo_capture_20261007` directory remains. It may have been created by my capture runs; I left it in place.
