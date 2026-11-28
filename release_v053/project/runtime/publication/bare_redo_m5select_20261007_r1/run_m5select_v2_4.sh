#!/bin/bash
# build-m5 production chain v2_4 (fill v2_3: P1 artifacts from build-p1 v2_1; D10: OSG truncated at cf_step; review RISK-4: stage-C bare outcomes; lead decisions 2026-10-07: F1 nav-proxy gate; no --allow-missing-ta and no
# rule-D-off pass-through -- both need the lead / user explicitly, outside this script).  NOT launched by build-m5.  Preconditions (all must hold; the scripts check them again):
#   capture bare_redo_train_capture_20261007_r1 finished (all 184 TA identities complete), GT v2 + labels v2 full run done,
#   build-head (median-seed head + theta_D) and build-p1 (S1 gate passed, verifier, Platt, theta_q) finished,
#   PREREG_M5SELECT_DRAFT_ZH.md confirmed by the lead and its sha recorded.
# Stages (STAGE=<name> bash run_m5select_v2.sh):
#   fill   : components_NEW_TEMPLATE_v2_3.json -> components_NEW.json (+ confirm_rule, bare_outcomes) (shas + values from the finished components; mtu3d env, CPU)
#   rows   : TA identity-head rows from the same capture (CPU, mtu3d env)               -> runs/ta_rows_v2.json
#   replay : 12-policy replay, NSH processes on GPU 5 only (pure PTv3/torch, no habitat) -> runs/replay_v2/shard_KK.jsonl
#   eval   : mh_eval_v2_3 selection + TA confirmation gate (F1 nav proxy) + adoption -> runs/mh_eval_v2_3.json
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
X=$R/publication/bare_redo_m5select_20261007_r1
PYT=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
PYN=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/miniconda3/envs/physbench-objectnav-main/bin/python
COMP=$X/components_NEW.json
NSH=${NSH:-4}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
cd $X; mkdir -p runs logs
case "${STAGE:?set STAGE}" in
  fill)   CUDA_VISIBLE_DEVICES= $PYT m5_fill_components_v2_3.py > logs/fill.log 2>&1; cat logs/fill.log ;;
  rows)   CUDA_VISIBLE_DEVICES= $PYT m5_ta_rows_v2.py --components $COMP --out $X/runs/ta_rows_v2.json > logs/ta_rows_v2.log 2>&1; tail -5 logs/ta_rows_v2.log ;;
  replay) FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 5)
          [ "$FREE" -ge $((NSH * 6000 + 8000)) ] || { echo "GPU 5 has only ${FREE} MiB free"; exit 1; }
          for k in $(seq 0 $((NSH-1))); do
            CUDA_VISIBLE_DEVICES=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PYT m5_replay_v2.py --components $COMP --out $X/runs/replay_v2 --shard $k --nshards $NSH > logs/replay_v2_shard$k.log 2>&1 &
          done; wait ;;
  eval)   $PYN mh_eval_v2_3.py --components $COMP --replay-dir $X/runs/replay_v2 --ta-rows $X/runs/ta_rows_v2.json --out $X/runs/mh_eval_v2_3.json > logs/mh_eval_v2_3.log 2>&1; tail -25 logs/mh_eval_v2_3.log ;;
  *) echo "unknown STAGE"; exit 2 ;;
esac
