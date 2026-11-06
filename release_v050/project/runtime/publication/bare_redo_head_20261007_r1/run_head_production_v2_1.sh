#!/bin/bash
# Lead production run of the identity-head pipeline v2_1 (train600 + sup145), README_v2_1_ZH.md order.  Stops at the first
# failure.  Log: logs_prod/head_prod.log ; exit code in logs_prod/head_prod.exit
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
H=$R/publication/bare_redo_head_20261007_r1
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
cd "$H"; mkdir -p logs_prod
export PYTHONDONTWRITEBYTECODE=1
sha256sum -c sha256_v2_1.txt --quiet
for d in qrows/qrows_v2_1.pt strict_labels trainer_inputs runs_strict strict_median_runs_v2 dec_override; do [ ! -e "$d" ] || { echo "$d exists"; exit 3; }; done
mkdir -p qrows
echo "== pack $(date -u)"; $PY pack_q_rows_v2_1.py --out qrows/qrows_v2_1.pt
echo "== relabel $(date -u)"; $PY relabel_strict_v2_1.py qrows/qrows_v2_1.pt strict_labels
echo "== export $(date -u)"; $PY export_trainer_inputs_v2.py qrows/qrows_v2_1.pt trainer_inputs
echo "== train $(date -u)"; GPU=5 bash train_q_heads_v2.sh
echo "== median $(date -u)"; $PY median_seed_v2.py runs_strict strict_median_runs_v2
echo "== theta_D $(date -u)"; mkdir -p dec_override && $PY dec_override_calibration_v2.py dec_override/dec_override_calibration_v2.json
echo "== done $(date -u)"
