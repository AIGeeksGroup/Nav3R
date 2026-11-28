# Understanding (fixed-state, EXT360) trial from the archive restored from Hugging Face

Date 2026-11-06, server H100-1. Restored tree: `$R/restore_test/root` (`manifests checked: 85, failed: 0`, `RESTORE_OK`). All pipeline runs went through `sbx.sh`.

## Verdict

The fixed-state understanding experiment runs from the restored archive. Replay, validation and scoring worked for 5 episodes with no pipeline code changed. All 21 of 21 Nav3R states match the frozen per-state records exactly (max abs difference 0.0, all metrics, all three radii).

- All 10 control arms ran end to end on 2 episodes and passed validation. 8 arms match on 7/7 states. `nav3r_repro` and `nogate` match on 6/7: one state flips by 2 points, which is normal PTv3 run-to-run noise (details below).
- Route capture re-ran for 2 episodes, plus once with the network removed: trajectory, 125 and 160 frame rows, and all GT clouds are byte-identical. MTU3D head outputs differ slightly (logits at most 4.9e-4), so those capture files are not byte-identical.
- Capture feeds replay and scoring: on today's captures every numeric score field equals the frozen value.
- Re-scoring all 2040 states from the restored replay gives `summary.json` identical to the frozen one: +2.66 [+1.88, +3.49]. Re-running the analysis on restored arm scores gives an `analysis.json` identical to the frozen one.
- No file needed by this chain was missing. 10 files of an older sibling package are in no tier (section 4). Public models and HM3D were read from the originals through links, so re-downloading them is NOT proven.

Limit of this claim: this is 5 of 359 episodes (2 of 359 for arms and captures), on the same machine and drivers. Exact equality is not guaranteed per state: the two frozen runs themselves agree on overlap@0.10 for only 2003 of 2040 states.

## 1. Exact commands

Variables are in `scripts/env.sh`. Every line below ran as `bash $R/restore_test/sbx.sh bash <script>` through `scripts/run_step.sh`, which logs to `logs/<step>.log` and `logs/<step>.rc`. Timestamps are in `logs/commands.log`.

```bash
~/.hf-cli/venv/bin/python -I $R/restore_test/gate_prepare.py $R/restore_test/root $R/pack/external_sha256.tsv.gz   # run by me: "external links 5875 already present 0"
# step1: real pipeline, panel rebuild + 3-episode smoke replay + validation
cd $PK && $MPY -B run_pipeline.py --route ext360 --prefix trialund_ --nshards 1 --smoke-only
# step2: unmodified replay on the 2 chosen episodes, then package merge/validate and unmodified scoring
cd $PK && CUDA_VISIBLE_DEVICES=5 $MPY -B replay_actual.py --route ext360 --panel $PK/panel.json --components $PUB/bare_redo_und_readout_20261007_r1/components.json --out $PK/trialund_replay2_r1/shard00 --episodes $A_ID,$B_ID --shard 0 --nshards 1
$MPY -B scripts/drv_merge_score.py trialund_replay2_r1 $A_ID,$B_ID replay2_merge_validate_score.json   # EXT.merge_replay, EXT.validate_replay, then score_actual.py --panel sub_panel --expect-scenes 2
# step3 and step8: one real arm pipeline each
cd $FX && $MPY -B run_abl_pipeline.py --arm ARM --smoke $A_ID,$B_ID --tag trialund     # ARM = nav3r_repro nogate ptv3z fshuf coord ws1 ws2 ws3
cd $FX && $MPY -B run_abl_pipeline.py --arm raw --smoke $A_ID,$B_ID --tag trialund --rawframes $RF/trialund_frames_r1
cd $FX && $MPY -B run_abl_pipeline_v1_2.py --arm every --smoke $A_ID,$B_ID --tag trialund
# step7: re-render RAW frames (deleted after the frozen read-out), GPU 4
cd $RF && CUDA_VISIBLE_DEVICES=4 $HPY -B render_rawframes_v1.py --out $RF/trialund_frames_r1 --ids $A_ID,$B_ID
# step4, step10, step12: real route capture, GPU 4
cd $KR && $HPY -B run_und_capture_v1_2.py smoke --arm und_route --gpu 4 --indices 50 --kind formal --tag trialund_cap_i50_g4
cd $KR && strace --seccomp-bpf -f -qq -e trace=openat,open,execve -e status=successful ... $HPY -B run_und_capture_v1_2.py smoke --arm und_route --gpu 4 --indices 19 --kind formal --tag trialund_cap_i19_g4
cd $KR && bwrap --dev-bind / / --unshare-net --chdir $KR $HPY -B run_und_capture_v1_2.py smoke --arm und_route --gpu 4 --indices 50 --kind formal --tag trialund_cap_i50_nonet_g4
# step9: capture -> replay -> score on today's capture
$MPY -B scripts/step9_chain.py panel|replay|post TAG ID     # registers one extra route name at runtime, then calls build_panel, replay_actual.main, merge, validate, score_actual.main
# step5: full rescoring of the frozen replay, CPU
cd $PK && $MPY -B score_actual.py --route ext360 --panel $PK/panel.json --replay $PK/replay_full_r1/merged --out $PK/trialund_rescore_full_r1 --expect-scenes 36 --skip-point-sets
# step6: analysis and CPU tests
cd $FX && $MPY -B analyze_und_abl_fixed_v1.py --out $FX/trialund_analysis_selftest --self-test
cd $FX && $MPY -B analyze_und_abl_fixed_v1.py --out $FX/trialund_analysis_full --arm-dir ARM=DIR ...      # same arm dirs as the frozen analysis.json
cd $FX && CUDA_VISIBLE_DEVICES= $MPY -B tests/test_cpu_abl.py $FX/build/trialund_cpu_tests.json --full-capture
# step11: CPU extras
cd $KR && $HPY -B make_selection360_v1.py --check-only
cd $PK && $MPY -B make_panel.py --route orig180 --out $PK/trialund_orig180_panel.json --compare-original $PUB/bare_understanding_iou_e1p1_20261009_r1/panel.json
```

Episodes: A = `818bebb375e0` (bed, mL8ThkuaVTM, selection index 19, frozen chunk0016), B = `8a9f4c0bace5` (toilet, DYehNKdT76V, index 50, chunk0048). B has 2 rolled-back merges, so the rollback path ran. The 3 pipeline smoke episodes are the frozen smoke ids `00075b88d9e4`, `03a2b603168f`, `06b3bccc7c47`. I picked A and B because they are short and have point-selected states.

## 2. Exit codes and runtime

| step | exit | seconds |
|---|---|---|
| run_pipeline.py, panel + 3-episode smoke + validation | 0 | 122 |
| replay + merge/validate + score, 2 episodes | 0 | 98 |
| score the 3 smoke episodes | 0 | 20 |
| arm nav3r_repro | 0 | 112 |
| arm nogate | 0 | 94 |
| arm ptv3z | 0 | 96 |
| arm fshuf | 0 | 87 |
| arm coord | 0 | 100 |
| arm ws1 | 0 | 83 |
| arm ws2 | 0 | 94 |
| arm ws3 | 0 | 99 |
| RAW frame render, first attempt: my error, see section 5 | 1 | 1 |
| RAW frame render, 2 episodes | 0 | 18 |
| arm raw | 0 | 130 |
| arm every | 0 | 109 |
| capture index 50 (B), label, GT, validation | 0 | 287 |
| capture index 19 (A) under strace | 0 | 339 |
| capture index 50 (B), no network | 0 | 223 |
| capture -> replay -> score, B | 0 | 25 |
| capture -> replay -> score, A | 0 | 33 |
| replay of A and B under strace | 0 | 51 |
| full rescoring, 2040 states | 0 | 1393 |
| self-test + analysis + CPU tests (each exit 0 in the log) | 0 | 40 |
| selection check + orig180 panel (each exit 0 in the log) | 0 | 12 |

## 3. Frozen versus reproduced

### Nav3R, per state

Frozen = `scores_actual_r2/state_scores.jsonl`. "Identical" means every field of the state record is equal apart from output paths: all overlap, precision, recall and count fields, instance and category, at 0.05, 0.10 and 0.15 m. IoU below is category overlap at 0.10 m, frozen / reproduced.

| episode | decision | category | point-selected | Nav3R points | Nav3R IoU | MTU3D IoU | result |
|---|---|---|---|---|---|---|---|
| 818bebb375e0 | 0 | bed | False / False | 1458 / 1458 | 0.000000 / 0.000000 | 0.000000 / 0.000000 | identical |
| 818bebb375e0 | 2 | bed | False / False | 554 / 554 | 0.756173 / 0.756173 | 0.756173 / 0.756173 | identical |
| 818bebb375e0 | 4 | bed | True / True | 12248 / 12248 | 0.682489 / 0.682489 | 0.669839 / 0.669839 | identical |
| 818bebb375e0 | 5 | bed | True / True | 12656 / 12656 | 0.679558 / 0.679558 | 0.640962 / 0.640962 | identical |
| 8a9f4c0bace5 | 0 | toilet | False / False | 2296 / 2296 | 0.000000 / 0.000000 | 0.000000 / 0.000000 | identical |
| 8a9f4c0bace5 | 3 | toilet | False / False | 930 / 930 | 0.581325 / 0.581325 | 0.581325 / 0.581325 | identical |
| 8a9f4c0bace5 | 4 | toilet | True / True | 1360 / 1360 | 0.462830 / 0.462830 | 0.569322 / 0.569322 | identical |
| 00075b88d9e4 | 0 | chair | False / False | 1009 / 1009 | 0.000000 / 0.000000 | 0.000000 / 0.000000 | identical |
| 00075b88d9e4 | 1 | chair | False / False | 1026 / 1026 | 0.157309 / 0.157309 | 0.157309 / 0.157309 | identical |
| 00075b88d9e4 | 3 | chair | False / False | 1393 / 1393 | 0.141583 / 0.141583 | 0.141583 / 0.141583 | identical |
| 00075b88d9e4 | 4 | chair | True / True | 6803 / 6803 | 0.456669 / 0.456669 | 0.141583 / 0.141583 | identical |
| 00075b88d9e4 | 5 | chair | True / True | 17921 / 17921 | 0.396833 / 0.396833 | 0.145266 / 0.145266 | identical |
| 03a2b603168f | 0 | sofa | False / False | 896 / 896 | 0.000000 / 0.000000 | 0.000000 / 0.000000 | identical |
| 03a2b603168f | 2 | sofa | False / False | 843 / 843 | 0.000000 / 0.000000 | 0.000000 / 0.000000 | identical |
| 03a2b603168f | 4 | sofa | False / False | 843 / 843 | 0.000000 / 0.000000 | 0.000000 / 0.000000 | identical |
| 03a2b603168f | 5 | sofa | False / False | 1321 / 1321 | 0.000000 / 0.000000 | 0.000000 / 0.000000 | identical |
| 03a2b603168f | 7 | sofa | False / False | 1687 / 1687 | 0.000000 / 0.000000 | 0.000000 / 0.000000 | identical |
| 06b3bccc7c47 | 0 | bed | False / False | 714 / 714 | 0.000000 / 0.000000 | 0.000000 / 0.000000 | identical |
| 06b3bccc7c47 | 2 | bed | False / False | 2315 / 2315 | 0.000000 / 0.000000 | 0.000000 / 0.000000 | identical |
| 06b3bccc7c47 | 4 | bed | False / False | 175 / 175 | 0.186104 / 0.186104 | 0.186104 / 0.186104 | identical |
| 06b3bccc7c47 | 5 | bed | False / False | 7918 / 7918 | 0.613265 / 0.613265 | 0.613265 / 0.613265 | identical |

Deployment rows, 31 decisions: `map_sha` equal 31, `package_sha` equal 31, `point_selected` equal 31, MTU3D native arrays equal 31, proposer reason equal 31, winner size equal 31. Cluster files byte-identical: 5 of 5.
The rows are not all byte-identical. Audit floats differ by at most 1.5e-3, winner floats by at most 4.8e-5, and the count `n_p_gt_0.1` by 5 at B decision 3. The frozen smoke and frozen full runs also differ from each other in audit and winner floats, and none of these fields reach the scores.

### Panel, rescoring, analysis

| check | result |
|---|---|
| Panel rebuilt from the restored route | byte-identical, sha `0a6c0571...`, 2040 states, 359 episodes; `panel_meta` equal |
| Full rescoring of frozen replay | 2040/2040 states identical, `summary.json` identical, order identical |
| Primary endpoint | baseline 0.312469, Nav3R 0.339090, difference +0.026622, CI [+0.018789, +0.034933]: equal to all digits |
| `analyze_und_abl_fixed_v1.py --self-test` | passed, exit 0 |
| Full analysis on restored arm scores | `analysis.json` equal to the frozen one for all arms and Holm |
| `tests/test_cpu_abl.py --full-capture` | ALL PASSED (360 episodes, 3054 decisions in the capture rule test) |
| `make_selection360_v1.py --check-only` | exit 0 |
| `make_panel.py --route orig180` | 1010/1010 rows identical to the frozen 180-episode panel |

### Control arms, 2 episodes, 7 states, real `run_abl_pipeline*.py --smoke`

| arm | frozen dir | exit | seconds | validated | selected states | states identical | max diff |
|---|---|---|---|---|---|---|---|
| nav3r_repro | nav3r_repro_r1 | 0 | 112 | True | 3 | 6/7 | 2 |
| nogate | nogate_r1 | 0 | 94 | True | 3 | 6/7 | 2 |
| ptv3z | ptv3z_r1 | 0 | 96 | True | 0 | 7/7 | 0 |
| fshuf | fshuf_r2 | 0 | 87 | True | 3 | 7/7 | 0 |
| coord | coord_r2 | 0 | 100 | True | 0 | 7/7 | 0 |
| ws1 | ws1_r2 | 0 | 83 | True | 0 | 7/7 | 0 |
| ws2 | ws2_r2 | 0 | 94 | True | 0 | 7/7 | 0 |
| ws3 | ws3_r2 | 0 | 99 | True | 0 | 7/7 | 0 |
| raw | raw_r1 | 0 | 130 | True | 3 | 7/7 | 0 |
| every | every_v1_2_r1 | 0 | 109 | True | 3 | 7/7 | 0 |

Over all arms, 110 decisions: `map_sha` equal 110, `package_sha` equal 110, `point_selected` equal 110, proposer reason equal 110, winner size equal 108.

The one non-identical state is A decision 5 in `nav3r_repro` and `nogate`: 12658 vs 12656 selected points. The "max diff 2" is that point count. Category overlap at 0.05 m moves 0.71860 vs 0.71916 (5.6e-4). At 0.10 and 0.15 m nothing changes. Both values also occur in the frozen records (published 12656, frozen `nogate` 12658), so this is threshold noise, not an archive problem.

Noise floor from the frozen records (frozen `nav3r_repro_r1` vs published, 2040 states): `point_selected` equal 2036, overlap@0.10 equal 2003, point count equal 1981, largest single-state overlap change 0.31; `map_sha` equal on 2814 of 2931 rows. Aggregate difference +0.00014 [-0.00047, +0.00092]. A full rerun will therefore not be state-for-state identical, even though these 21 states were.

RAW frames: all 285 re-rendered frames matched their manifest keys. Both per-episode frame files have the same sha256 as the frozen `frames_r1/<id>.json` records, and attempts are equal.

### Route capture versus frozen route

| capture | exit | seconds | validated | steps | SPL | decision steps | frame rows equal | GT clouds sha equal | tx sidecar sha equal | max float diff (ground logits) |
|---|---|---|---|---|---|---|---|---|---|---|
| B index 50 | 0 | 287 | True | 127 / 127 | equal | equal | 125/125 | 3/3 | 6/6 | 0.000226 |
| A index 19 (strace) | 0 | 339 | True | 161 / 161 | equal | equal | 160/160 | 4/4 | 6/6 | 8.58e-05 |
| B index 50, no network | 0 | 223 | True | 127 / 127 | equal | equal | 125/125 | 3/3 | 6/6 | 0.000491 |

Capture files are not byte-identical overall. Inflow, head cache and support files differ only through MTU3D floats: query locations at most 5.1e-6, decision logits at most 3.5e-5, ground logits at most 4.9e-4, fp16 `qfeat` at most 3.9e-3. Their sha256 therefore differ, and so do the sha fields that quote them. All other inflow arrays, including the merged points and poses, are equal. Label files differ only in `source_pair_sha256` and `support_sha256`.

Capture -> replay -> score: B 3 states and A 4 states, `validate_replay` passed, all numeric score fields equal to the frozen values (max diff 0), winner clusters byte-identical. My comparator counts these states as not identical only because `support_sha256` differs, for the reason above.

## 4. Missing files

No file was missing for the fixed-state chain: no run stopped on a missing file, and I linked nothing in from `_orig` by hand. The only `_orig` links are the 5875 that `gate_prepare.py` made, plus its `hf_home` directory link.

A static check of the pack lists against `$W` found these files in NO tier. They exist in `$W`. Nothing in this trial used them.

Package `runtime/publication/bare_understanding_aabb_fix_e1p1_20261009_r1/`:

| file | bytes | tier | needed by |
|---|---|---|---|
| `replay_full_r1/deployment_shard00.jsonl` | 24289945 | none | old 180-episode line: `score_points.py main()`, `paired_scoring_r2`, `bare_understanding_actual_clusters_20261011_r1/run_pipeline.py`, `candidate_split` package |
| `cluster_diagnosis_r1/811c23d2..._0006_clusters.npz` | 1164745 | none | three-case diagnosis in `score_points.py main()` |
| `cluster_diagnosis_r1/930fb953..._0004_clusters.npz` | 1186411 | none | same |
| `cluster_diagnosis_r1/9ad24a7b..._0006_clusters.npz` | 1205743 | none | same |
| `cluster_diagnosis_r1/analysis/actual_clusters.pdf` | 250119 | none | figure output |
| `cluster_diagnosis_r1/analysis/actual_clusters.png` | 1452907 | none | figure output |
| `cluster_diagnosis_r1/repair_prototype/prototype.pdf` | 233233 | none | figure output |
| `cluster_diagnosis_r1/repair_prototype/prototype.png` | 574094 | none | figure output |
| `visualization_r1/box_comparison.pdf` | 323712 | none | figure output |
| `visualization_r1/box_comparison.png` | 1429139 | none | figure output |

Total about 30.6 MiB. The symlink `paired_scoring_r2/replay_full_r1` resolves, but `deployment_shard00.jsonl` is absent inside it, so a dangling-link check will not catch this. These files serve the older 180-episode line, not the EXT360 numbers. Adding them to tier 1 before the wipe would be cheap; the 24 MB jsonl matters most.

Same scan over the other understanding-family packages, none used here (`.pyc` and symlinks ignored):

| package | files not in archive | MiB | example |
|---|---|---|---|
| bare_e7x_understanding144_20260929_r1 | 6 | 174.4 | `runs/e7bare_chunk124_g6_a1/rollout/records_mtu3d_baseline_294455.jsonl` |
| physbench_understanding_v182_extended108_20260914_canonical_r1 | 1 | 136.1 | `runs/formal_merged/rollout/records_complete.jsonl` |
| physbench_understanding_v182_extended108_20260914 | 4 | 123.0 | `runs/formal45/rollout/records_nav3r_zplusm_mtu3d_399510.jsonl` |
| physbench_understanding_long_history36_combined_delivery_20260915_r1 | 3 | 62.9 | `source_snapshot.zip` |
| physbench_understanding_long_history_legacy36_20260915_r1 | 2 | 61.9 | `runs/formal_long_g0s0_attempt1_correct/rollout/records_nav3r_zplusm_mtu3d_260183.jsonl` |
| cleanup_old_und_20261007 | 2 | 45.2 | `delete_log_v1.jsonl` |
| bare_understanding_candidate_split_e1p1_20261010_r1 | 8 | 31.7 | `reviewed_small_artifacts_v1.zip` |
| bare_und_improve_20261001_r1 | 7 | 12.3 | `runs/ta_heads_v1.pt` |
| physbench_understanding_v182_val36_20260914 | 1 | 5.1 | `reproduction_delivery_r1/source_bundle.tar.gz` |
| bare_original_e1p1_understanding_report_20261011_r1 | 6 | 4.6 | `delivery/chair_original_vs_baseline.png` |

I did not judge whether any of these were left out on purpose. The closure audit may already explain them.

### What this chain needs from outside the archive (strace)

Replay opened one external file: `runtime/ptv3/checkpoints/sonata.pth`. Capture, label and GT opened 19 external files, all listed in `external_sha256.tsv.gz`, and no unlisted file (the 3 unlisted paths are `hf_home` directories, not files):

| file | bytes | tier |
|---|---|---|
| `runtime/fastsam/checkpoints/FastSAM-x.pt` | 144972346 | public |
| `runtime/habitat/data/scene_datasets/hm3d/val/00820-mL8ThkuaVTM/mL8ThkuaVTM.basis.glb` | 24964048 | 5 |
| `runtime/habitat/data/scene_datasets/hm3d/val/00820-mL8ThkuaVTM/mL8ThkuaVTM.basis.navmesh` | 21224 | 5 |
| `runtime/mtu3d/checkpoints/stage1-pretrain-all/pytorch_model.bin` | 348120545 | public |
| `runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin` | 713221725 | public |
| `runtime/mvsplat/checkpoints/re10k.ckpt` | 48019233 | public |
| `runtime/objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2/val/content/mL8ThkuaVTM.json.gz` | 57160 | 5 |
| `runtime/physbench_envs/hf_home/hub/models--facebook--dinov2-large/blobs/399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23` | 1217522888 | public |
| `runtime/physbench_envs/hf_home/hub/models--facebook--dinov2-large/blobs/5def28dd2a0ecb2561a4649703f13c4dc595ee95` | 549 | public |
| `runtime/physbench_envs/hf_home/hub/models--facebook--dinov2-large/blobs/ff5b47c2edcd1d3556d63c01a65d93b58b9efce1` | 436 | public |
| `runtime/physbench_envs/hf_home/hub/models--facebook--dinov2-large/refs/main` | 40 | public |
| `runtime/physbench_envs/hf_home/hub/models--openai--clip-vit-large-patch14/blobs/580c79c6862f31d1f9bd08dd1a415ba0d0502cd9` | 2224003 | public |
| `runtime/physbench_envs/hf_home/hub/models--openai--clip-vit-large-patch14/blobs/702bb12920b291cade3706cf215c1604d2255d93` | 905 | public |
| `runtime/physbench_envs/hf_home/hub/models--openai--clip-vit-large-patch14/blobs/9bfb42aa97dcd61e89f279ccaee988bccb4fabae` | 389 | public |
| `runtime/physbench_envs/hf_home/hub/models--openai--clip-vit-large-patch14/refs/main` | 40 | public |
| `runtime/physbench_envs/hf_home/hub/version.txt` | 1 | public |
| `runtime/ptv3/checkpoints/sonata.pth` | 434008287 | public |
| `runtime/publication/physbench_understanding_semantic36_4h_20260914/assets/authorized_20260914T092259Z/extracted/00820-mL8ThkuaVTM/mL8ThkuaVTM.semantic.glb` | 52789600 | 5 |
| `runtime/zplusm/checkpoints/model.safetensors` | 4765514564 | public |

The scene-specific rows are one scene's files; other episodes need their own scene, navmesh, semantic and episode files.

Executed outside the archive: bash, fc-list, jq, lscpu, mkdir, nvidia-modprobe. System files read: EGL and GLVND config in `/usr/share/egl`, `/usr/share/glvnd`, `/usr/share/nvidia`, plus `/usr/lib/x86_64-linux-gnu` and fonts. README step 3 covers EGL and `jq`.

Capture also opens `/etc/hosts` and `/run/systemd/resolve/stub-resolv.conf`, so it attempts a name lookup. It does not need the network: the capture with the network namespace removed (only `lo`, name resolution fails) passed with the same route, frames and GT.

## 5. Workarounds

- No pipeline code in the restored tree was edited. Nothing under `$W` was changed outside `$R/trial/und` and `$R/restore_test/root`: the chain packages in `$W` have 0 files changed today (checked after the last run).
- The tree must sit at the original absolute path, here via the `sbx.sh` bind mount.
- Public models and HM3D come from the originals through `gate_prepare.py` links.
- GPU numbers are hard-coded. `replay_actual.py` and `replay_abl.py` assert `CUDA_VISIBLE_DEVICES==5`, the pipelines call `nvidia-smi --id=5`, read-out forbids 4/6/7, and rendering requires 4/6/7. I ran on those GPUs, so nothing needed changing, but a machine with fewer than 6 GPUs will need edits. The README mentions this.
- Output paths are forced into the packages (`H in out.parents`), so outputs went to the restored tree under `trialund_*` and `smoke_*_trialund`. Small outputs are copied to `outputs/`.
- `run_pipeline.py --smoke-only` does not score, so I ran `score_actual.py` on it separately. `--prefix trialund_` avoided the existing frozen outputs.
- Sample size is limited with existing flags (`--episodes`, `--smoke`, `--indices`, sub-panel with `--expect-scenes`), not code changes.
- Two thin drivers, in `scripts/`, import package code without editing it: `drv_merge_score.py`, and `step9_chain.py`, which adds a route name to `ext_common.ROUTES` at runtime so replay can read today's capture.
- `step7_render` exit 1 was my mistake: I passed `--out` outside the package and it asserts against that. Rerun with a valid path passed.
- `score_actual.py` has sha `a789d580...`, not the `c9a6ad5a...` in the frozen `freeze.json`. That is the documented ADDENDUM_2 change and is the version that made `scores_actual_r2`.
- The `SSD Load Failure` line in capture logs also appears in frozen `navigation.log`, so it is not new.
- GPU 4 dropped below the room I needed, so the two later captures waited until it had at least 27000 MiB free, keeping 14 GiB free.

## 6. Not exercised

- Full 359-episode replay. Nav3R replay covered 5 episodes; arms, captures and RAW render covered 2. The 2040-state check re-scored the frozen replay; it did not re-run it.
- Fresh public models and HM3D. They were not restored from HF, so downloading them and matching `external_sha256.tsv.gz` is untested.
- A different machine, driver or CUDA stack. `sbx.sh` keeps `/` visible, so system libraries, EGL and `jq` came from this server.
- Capture `schedule` and `repair` modes, and `post_exclude_v1.py`. `smoke --kind formal` was used, which keeps the 500-step budget but skips cleanup, so frame deletion and support pruning did not run.
- EVERY re-capture (`run_every_capture_v1_1.py`). The EVERY arm read the archived re-capture.
- `audit_and_render.py` and figures. `bare_redo_und_readout_20261007_r1` R5/R6 stages: only R4, common modules and `components.json` ran.
- `report_ext360_v1.py`: not on the server. The analysis self-test compares against values hard-coded from that report.
- The active understanding experiments, which another agent covers.

## 7. Files

`$R/trial/und/`: `RESULT.md`, `scripts/`, `logs/` (`commands.log`, per-step logs and exit codes), `cmp_*.json`, `strace_*_summary.json`, `outputs/`. Raw strace output was deleted after summarising. Run outputs in the restored tree are under `trialund_*`, `smoke_*_trialund` and `smoke_runs/trialund_cap_*`; they will go when the tree is deleted.
