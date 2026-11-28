# Active exploration understanding: trial run from the Hugging Face restore (2026-11-06)

## Result

The experiment runs end to end from the restored archive. No file was missing.

On 2 real CONF360 episodes, in 4 arms and 6 runs:

- Every run exited 0.
- Actions, success, SPL and all 1,348 observed frames match the frozen record exactly.
- 9 of the 11 per-episode scorings match the frozen record exactly.
- The other 2 are repeats of the Nav3R arm on episode 351. Their primary value is 0.62110 against the frozen 0.61946, a difference of 0.00164 on one episode.
- That difference is run-to-run numerical variation, not an archive problem: repeats on the same restored tree also disagree with each other, and one of them matches the frozen value exactly.

This is a 2-of-360 trial. It does not re-derive the paper's number from new captures. The paper's number was recomputed from the restored frozen scores, and it came out byte-identical.

## What ran

Definitions: `H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju`, `W=$H/workspace/physbench_nav3r_objectnav_20260814`, `R=$W/runtime/publication/release_prep_20261105_r1`, `HPY=$W/runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python`. Inside the sandbox, `$H/trial/active` is this folder.

| Step | Command | Exit | Time |
|---|---|---|---|
| Pre-launch hashes (freeze, pins, package configs) | `bash $R/restore_test/sbx.sh $HPY -B $H/trial/active/preflight.py` | 0: 224 ok, 0 bad (run before and after) | not timed |
| CPU self-tests (8 suites) | `bash $R/restore_test/sbx.sh bash $H/trial/active/cpu_tests.sh` | all 0 | under 90 s |
| Capture | `bash $R/restore_test/sbx.sh $HPY -B $H/trial/active/drv_capture.py ARM 4 96,351 TAG` | see below | see below |
| Scoring and comparison | `bash $R/restore_test/sbx.sh bash $H/trial/active/score_arm.sh ARM [TAG IDX]` | all 0 | 12-26 s |
| Frozen analyses on restored scores | `bash $R/restore_test/sbx.sh bash $H/trial/active/analysis_rerun.sh` | 0, 0 | 67 s, 174 s |
| Scorer on a frozen run dir | `bash $R/restore_test/sbx.sh bash $H/trial/active/frozen_rescore_test.sh` | scorer exit 1, as expected | not timed |

`drv_capture.py` repeats the checks of the frozen `run()`, then calls the frozen `launch()` and `validate()`, plus `arm_audit()` for ablation arms. The worker command is the frozen one: `bash -s -- POLICY ADAPTER 4 INDICES rollout`.

Scoring uses the frozen scorers: `active_redesign_20261012/score_active_ref_v1.py` for E1 and e1p1, and the `bare_active_und_abl_conf360_20261019_r1` copy for ablation arms.

| Arm | Tag | Episodes | Worker exit | Seconds | Capture validation |
|---|---|---|---|---|---|
| E1 (baseline) | a | 96, 351 | 0 | 206.0 | passed, 14 decisions |
| e1p1 (Nav3R) | a | 96, 351 | 0 | 548.8 | passed, 12 |
| e1p1 | b | 351 | 0 | 527.2 | passed, 6 |
| e1p1 | c | 96, 351 | 0 | 649.7 | passed, 12 |
| abl_raw | a | 96, 351 | 0 | 369.8 | passed, 12; arm audit passed |
| abl_fshuf | a | 96, 351 | 0 | 752.5 | passed, 12; arm audit passed |

Tag a is `trial_active_a`, and so on. All captures ran on GPU 4, shared with other jobs, so these times are upper bounds. The lowest free memory I sampled on GPU 4 was about 20 GiB.

Episodes: index 96 is mL8ThkuaVTM, bed. Index 351 is q3zU7Yy5E5s, chair. I chose them as short episodes (6 decisions in e1p1) where a point cluster is selected, and where the arms differ strongly in the frozen record.

## Frozen versus reproduced, per episode

Primary = category overlap at 0.10 m, last natural decision, deployed read-out.

| Arm | Run | Idx | Actions same | Success, SPL same | Frames sha same | Point sets same | Primary frozen | Primary reproduced | Score leaves differing |
|---|---|---|---|---|---|---|---|---|---|
| E1 | a | 96 | yes (124) | yes (1, 0.77039) | 99/99 | 6/6 | 0.59337 | identical | 0/595 |
| E1 | a | 351 | yes (181) | yes (1, 0.36199) | 130/130 | 8/8 | 0.00000 | identical | 0/808 |
| e1p1 | a | 96 | yes (122) | yes (1, 0.80120) | 121/121 | 6/6 | 0.66831 | identical | 0/561 |
| e1p1 | c | 96 | yes | yes | 121/121 | 6/6 | 0.66831 | identical | 0/561 |
| e1p1 | a | 351 | yes (130) | yes (1, 0.47799) | 128/128 | 5/6 | 0.61946 | identical | 0/509 |
| e1p1 | b | 351 | yes | yes | 128/128 | 4/6 | 0.61946 | **0.62110** | **44/509** |
| e1p1 | c | 351 | yes | yes | 128/128 | 4/6 | 0.61946 | **0.62110** | **44/509** |
| abl_raw | a | 96 | yes (126) | yes (1, 0.77039) | 125/125 | 6/6 | 0.75284 | identical | 0/553 |
| abl_raw | a | 351 | yes (128) | yes (1, 0.52530) | 126/126 | 6/6 | 0.74277 | identical | 0/501 |
| abl_fshuf | a | 96 | yes (120) | yes (1, 0.80120) | 119/119 | 6/6 | 0.12210 | identical | 0/639 |
| abl_fshuf | a | 351 | yes (125) | yes (1, 0.55759) | 123/123 | 6/6 | 0.04558 | identical | 0/621 |

Score leaves are every numeric or boolean field of every scored state: all radii, reference and original metrics, and the point-file hash. "Identical" means exact float equality.

The frozen pattern also reproduces: Nav3R beats E1 on both episodes (+0.0749 on 96, +0.62 on 351), raw is highest, and feature shuffle collapses the gain.

### Where runs differ on episode 351 (Nav3R arm)

Selected point count per decision. Decisions 0-3 are identical in all runs.

| Decision | Frozen | a | b | c | Scored? |
|---|---|---|---|---|---|
| 4 | 8182 | 8192 | 8189 | 8188 | no |
| 5 (last) | 9414 | 9414 | 9380 | 9380 | yes |

- Decision 4 gave four different point sets in four runs. Their counts differ by up to 10 of about 8,190 points.
- Decision 5 has two values. Frozen and run a agree; b and c agree. This changes the last state in b and c: category overlap +0.00164, precision +0.00168, original F1 +0.00159. Recall and the original success flag are unchanged.
- Runs on the same restored tree differ from each other, and run a equals frozen at decision 5, so the archive is not the cause.
- It is consistent with the known PTv3 nondeterminism. Runs b and c, the two with 9380, are also the two where `ptv3_trusted_voxels` differs from frozen (by up to 2, in 12 point-map updates), so the split starts upstream of the proposal. The threshold count `n_p_gt_0.3` differs by up to 18 across runs. I did not root-cause it.
- Run-to-run stability varies by episode: episode 96 stayed bit-identical at the point level across frozen, a and c. E1, abl_raw and abl_fshuf were also identical at the point level, each with a single run.

Other differences, none of which changed an action or a success value:

- Logits differ by up to 6.6e-4 across all runs. Two frozen runs of three other episodes differ by up to 1.7e-4 with identical points (18 decisions), so this noise exists without any archive. My maximum is about 4 times larger; those are different episodes, so I cannot say it is the same distribution.
- Candidate locations differ by up to 8.4e-4 m, and bearing by up to 0.13 degrees over 22 steps on episode 351. The discrete actions do not change.
- `write_observation.calls` and `max_source` differ on episode 351 when it ran second in the shard. These audit counters accumulate across episodes in a worker. Frozen ran 351 first.
- Wall-clock fields were excluded from the comparison.

## Restored frozen analyses

Both re-ran on the restored score files and the output files are **byte-identical** (same sha256) to the frozen JSONs:

- `ANALYSIS_CONF360_PRIMARY.json`: +3.69 [+1.67, +5.79], n=313, p=0.001085. 616 leaves, 0 differing.
- `ANALYSIS_UND_ABL_CONF360.json`: 7,775 leaves, 0 differing. Includes the embedded self-test. Nav3R-minus-X: RAW -4.13, WS +5.81, FSHUF +8.53, EVERY -1.96, NOGATE +3.95.

## Observed frames (deleted 2026-10-28)

- **Scoring a frozen run dir fails.** `chunk_096` has 0 frames, and the scorer stops with `FileNotFoundError` on the first frame, exit 1. Manifests and selected points survive, but the scorer needs the frame files, so frozen selected points cannot be re-scored as they stand.
- **A fresh capture needs no deleted frame.** The recorder writes frames during the rollout. All 1,348 regenerated frames match the frozen manifests by file sha256. So re-running navigation restores the deleted frames bit-exactly on these episodes.
- The manifests also keep pose and agent position per frame, so rendering them directly without navigation looks possible. It would need a scorer change, because the scorer checks each file's hash. I did not try it.

## Missing files

**None.** No run stopped on a missing file. The pre-launch hash checks (224) passed, the worker stderr logs of run a match the frozen ones in all 4 arms after removing timestamps and pids, and there are 0 error lines in the navigation logs apart from the `SSD Load Failure` line that the frozen logs also contain. The `No Glob path` warnings in scorer logs also appear in frozen logs (36 per episode in both).

I linked nothing in by hand. `gate_prepare.py` reported 0 new links, 5,875 already present.

Not covered by the archive, by design or by nature, and still taken from this server:

- Public models and HM3D via `_orig` links: MTU3D checkpoints, the ZPlusM `model.safetensors`, HM3D scenes, the ObjectNav dataset, and `hf_home` (8.7 GiB: DINOv2-large, CLIP ViT-L/14). They were not re-downloaded in this test. The hash fields in the run records match the frozen ones.
- System libraries from `/usr/lib`: NVIDIA driver 580.159.04 (`libcuda`, `libEGL_nvidia`), glibc, `libgbm`. These are the only shared objects outside the restored tree in the two processes I inspected, for the `trial_active_b` run.

## Workarounds and changes

- No pipeline file in the restored tree was edited; the second preflight confirms this for all hashed files.
- A thin driver replaces the controller, because `chunk_jobs()` always covers all 360 episodes and has no subset option.
- `score_arm.sh` calls the scorer directly, because `run_rescore_v1.py` loops over every run dir.
- New files in the disposable restored tree: `<package>/<arm>/runs/trial_active_{a,b,c}`, `<package>/ref_scores_trial_active/`, `bare_active_und_abl_conf360_20261019_r1/ANALYSIS_UND_ABL_TRIAL_RECOMPUTED.json`, and the dry-run outputs of the chunk pipeline in `abl_raw/runs/trial_active_a`.
- Nothing changed in the original packages (0 files newer than 2026-11-05). Nothing was uploaded, pushed, installed or downloaded.

## Also passed

- The regenerated patched worker text equals the frozen one for E1, e1p1, abl_raw and abl_fshuf.
- `und_abl_chunk_pipeline.py --process ... --dry-run` passed on the abl_raw trial.
- `und_abl_smoke_check.py --worker-tests` passed, which covers wrong-scene donor files for all 360 episodes and 3 donors.

## Not exercised

- 358 of the 360 episodes, and the analysis on freshly captured scores (it needs all pairs).
- Arms abl_ws1/2/3, abl_nogate, abl_everyobs as live runs. Their code has CPU tests only.
- The controllers' `run()`, `control()` and resume logic (only their self-tests ran), `setup()` (it refuses to overwrite a freeze), `und_abl_smoke_check.py --check`, and `run_rescore_v1.py` itself (only its `ext360_common` import).
- Real frame deletion (dry run only).
- The EXT360 and original 36-episode active packages.
- A host without this server's public-model links or NVIDIA driver, and any GPU other than GPU 4.

## For the release

A full re-run will not be bit-identical. Frozen data already shows this: 2 of 270 e1p1 episodes have different actions in the frozen CONF360 capture and the frozen closed-loop navigation run of the same arm. A reproduction gate should require exact actions on most episodes and a small per-episode tolerance on overlap, not equality of files. On this sample the Nav3R arm moved by at most 0.00164 on one episode.

## Files here

`compare_<arm>_<tag>.json` holds the full comparison. `logs/table.out` and `logs/spread.out` are the readable tables. `runs/<arm>_<tag>/` holds compact outputs without frames. Logs are in `logs/`, and the scripts are in this folder.
