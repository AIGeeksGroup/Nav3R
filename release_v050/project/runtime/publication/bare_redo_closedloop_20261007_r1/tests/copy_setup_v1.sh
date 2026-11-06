#!/bin/bash
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
X=$R/publication/bare_redo_closedloop_20261007_r1
case "$X" in */bare_redo_closedloop_20261007_r1) ;; *) echo refusing; exit 1;; esac
DS=$R/publication/bare_depthspin_rerun_20261006_r1
CAP=$R/publication/bare_redo_train_capture_20261007_r1
cd $X
for f in f3_head_infer.py p1_proposals.py mh_policy_patch.py writeoff_control.py selection1000.json navfix_expected_fp.json depthspin_validate_v1.py; do
  test ! -e $f; cp $DS/$f $f; done
test ! -e redo_runner_entry_v1.py; cp $CAP/redo_runner_entry_v1.py redo_runner_entry_v1.py
sha256sum f3_head_infer.py p1_proposals.py mh_policy_patch.py writeoff_control.py selection1000.json navfix_expected_fp.json depthspin_validate_v1.py redo_runner_entry_v1.py
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
$PY components_v1.py check components_OLDPLACEHOLDER.json --deep
$PY run_redo_closedloop_v1.py setup --components components_OLDPLACEHOLDER.json --caps 10,0,10,10 2>&1 | tail -40
ls -la
