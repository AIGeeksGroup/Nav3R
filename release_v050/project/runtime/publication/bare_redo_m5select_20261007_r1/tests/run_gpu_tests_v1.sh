#!/bin/bash
# build-m5 GPU tests (GPU 5 only, pure PTv3/torch, OLD placeholder components = code-path tests only)
set -uo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
X=$R/publication/bare_redo_m5select_20261007_r1
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
cd $X
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMP="--components components_OLD_PLACEHOLDER.json --allow-code-test-components"
# T2: smoke capture episode with REAL build-gt smoke GT v2 (non-TA; has a rolled-back first merge), policies M0, M6, M1a
$PY m5_replay_v2.py $COMP --allow-non-ta --run-glob "$R/publication/bare_redo_train_capture_20261007_r1/runs/smoke_cap_g4" --policies M0,M6,M1a --out $X/tests/replay_smoke_gt > tests/replay_smoke_gt.log 2>&1
# T3: dedup off on one TA episode (compare with tests/replay_ta_stub)
$PY m5_replay_v2.py $COMP --label-stub --no-dedup --policies M0,M5t09,M4 --episodes 1917a9bff8c2 --out $X/tests/replay_ta_stub_nodedup > tests/replay_ta_stub_nodedup.log 2>&1
$PY tests/t_compare_dedup_v1.py tests/replay_ta_stub tests/replay_ta_stub_nodedup tests/t_compare_dedup_v1.json > tests/t_compare_dedup_v1.log 2>&1
# T4: full 12-policy grid on one TA episode (cost / memory measurement)
$PY m5_replay_v2.py $COMP --label-stub --episodes 1917a9bff8c2 --out $X/tests/replay_ta_stub_full12 > tests/replay_ta_stub_full12.log 2>&1
echo ALLDONE >> tests/replay_ta_stub_full12.log
