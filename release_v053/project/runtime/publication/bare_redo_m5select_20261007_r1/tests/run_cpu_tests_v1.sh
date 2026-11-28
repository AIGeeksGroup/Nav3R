#!/bin/bash
# build-m5 CPU tests as run on 2026-10-07 (OLD placeholder components = code-path tests only; outputs refuse to overwrite).
# GPU tests: tests/run_gpu_tests_v1.sh (GPU 5) + the first TA replay (tests/replay_ta_stub, command in README_M5SELECT_ZH.md).
set -uo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
X=$R/publication/bare_redo_m5select_20261007_r1
PYT=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
PYN=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/miniconda3/envs/physbench-objectnav-main/bin/python
cd $X; export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
C="--components components_OLD_PLACEHOLDER.json --allow-code-test-components"
$PYT tests/t_mapstate_equiv_v1.py --run-glob "$R/publication/bare_redo_train_capture_20261007_r1/runs/cap_train_chunk*" --episodes 2efecb87d3a4,1917a9bff8c2,0a6ed8aba7b4 --out tests/t_mapstate_equiv_v1.json
$PYT m5_ta_rows_v2.py $C --episodes 1917a9bff8c2,10e5f8e5a481,0a6ed8aba7b4 --out $X/tests/ta_rows_ta_stub.json
$PYT tests/t_head_apply_v1.py components_OLD_PLACEHOLDER.json tests/ta_rows_ta_stub.json tests/t_head_apply_v1.json
$PYT m5_ta_rows_v2.py $C --allow-non-ta --run-glob $R/publication/bare_redo_train_capture_20261007_r1/runs/smoke_cap_g4 --out $X/tests/ta_rows_smoke.json
$PYN tests/t_label_align_v1.py components_OLD_PLACEHOLDER.json tests/ta_rows_smoke.json tests/t_label_align_v1.json
$PYN mh_eval_v2.py $C --labels-stub --replay-dir tests/replay_ta_stub --ta-rows tests/ta_rows_ta_stub.json --out $X/tests/mh_eval_ta_stub.json
$PYN tests/t_gate_synth_v1.py tests/replay_ta_stub tests/replay_gate_synth
$PYN mh_eval_v2.py $C --labels-stub --replay-dir tests/replay_gate_synth --ta-rows tests/ta_rows_ta_stub.json --out $X/tests/mh_eval_gate_synth.json
$PYN tests/t_drop_synth_v1.py tests/replay_ta_stub tests/replay_drop_synth
$PYN mh_eval_v2.py $C --labels-stub --replay-dir tests/replay_drop_synth --ta-rows tests/ta_rows_ta_stub.json --out $X/tests/mh_eval_drop_synth.json
$PYN tests/t_arm_fragment_v1.py components_OLD_PLACEHOLDER.json tests/t_arm_fragment_v1.json
