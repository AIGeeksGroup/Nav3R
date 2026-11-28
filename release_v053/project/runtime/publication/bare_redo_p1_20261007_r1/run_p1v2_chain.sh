#!/bin/bash
# build-p1 production chain (NOT launched by build-p1; run after the capture AND GT/label v2 are complete and the lead has
# confirmed PREREG_P1V2_DRAFT_ZH.md).  Pure PTv3/torch: GPU 5 only (no habitat).  Stages are explicit: STAGE=<name> ./run_p1v2_chain.sh
#   check    : M0 replay sha check on every complete episode (CPU)                     -> runs/m0_check_full.json
#   prepare  : S1 prepared clouds v2 (CPU, temporary ~25-35 GB)                        -> prepared_train_v2/
#   finetune : UNCHANGED s1_finetune_pointsem_v1.py, original args (GPU 5, ~1 h)      -> runs/s1_ft_v2/
#   gate     : confirmation gate evals (new S1 / old S1 / R2-init, both precisions)     -> runs/gate_*.json   (then STOP: lead reads the gate)
#   rows     : streaming M5t09 rows with the NEW S1 (NSH processes on GPU 5)            -> runs/rows_m5t09_v2/
#   verifier : verifier v2 (top-16, purity30, 3 seeds) + Platt v2 + theta_q v2          -> runs/verifier_v2_purity30/
#   cleanup  : delete prepared_train_v2/ (only after finetune + gate)
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
S=$R/publication/bare_redo_p1_20261007_r1
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
GT=${GT:-$R/publication/bare_redo_gt_train_20261007_r1/gt_clouds/train}      # GT replay v2 (v1 file format) - confirm path with build-gt
LAB=${LAB:-$R/publication/bare_redo_gt_train_20261007_r1/out}                # label v2 (v1 labels_*.jsonl format) - confirm path with build-gt
R2HEAD=$R/publication/bare_r2_pointwise_semantics_20260920_r1/runs/pointsem_v2_prelim/best_pointsem.pt
OLDS1=$R/publication/bare_s1_pointsem_finetune_20260921_r1/runs/s1_ft_e2
NSH=${NSH:-4}
export CUDA_VISIBLE_DEVICES=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
cd $S; mkdir -p runs logs
for f in s1_finetune_pointsem_v1.py:bare_s1_pointsem_finetune_20260921_r1 r1_train_verifier_v1.py:bare_r2_pointwise_semantics_20260920_r1 r1_calibrate_proposals_v1.py:bare_r2_pointwise_semantics_20260920_r1; do
  n=${f%%:*}; o=${f##*:}; [ "$(sha256sum $n | cut -d' ' -f1)" == "$(sha256sum $R/publication/$o/$n | cut -d' ' -f1)" ] || { echo "copy $n differs"; exit 3; }
done
case "${STAGE:?set STAGE}" in
  check)    $PY m0_replay_check_v2.py --out runs/m0_check_full.json > logs/m0_check_full.log 2>&1 ;;
  prepare)  $PY s1_prepare_clouds_v2.py --gt-root $GT --out $S/prepared_train_v2 --procs 24 > logs/prepare_v2.log 2>&1 ;;
  finetune) mkdir -p $S/prepared_val36_EMPTY; [ -z "$(ls -A $S/prepared_val36_EMPTY)" ] || { echo "val36 dir must stay empty (audit m5)"; exit 4; }
            $PY s1_finetune_pointsem_v1.py --prepared-train $S/prepared_train_v2 --prepared-val36 $S/prepared_val36_EMPTY --gt-index $S/prepared_train_v2_ident_index \
                --head-init $R2HEAD --out $S/runs/s1_ft_v2 --epochs 2 --eval-every 400 > logs/s1_ft_v2.log 2>&1 ;;
  gate)     for c in "new:$S/runs/s1_ft_v2/best_backbone.pt:$S/runs/s1_ft_v2/best_pointsem.pt" "old:$OLDS1/best_backbone.pt:$OLDS1/best_pointsem.pt" "r2init::$R2HEAD"; do
              IFS=: read -r name bb hd <<< "$c"
              $PY s1_eval_ckpt_v2.py --prepared $S/prepared_train_v2 --ident-index $S/prepared_train_v2_ident_index --partition confirmation --backbone "$bb" --head "$hd" --precision both --out runs/gate_$name.json >> logs/gate.log 2>&1
            done; echo "gate evals written - STOP, apply the prereg gate rule before STAGE=rows" ;;
  rows)     for k in $(seq 0 $((NSH-1))); do
              $PY p1_stream_rows_v2.py --backbone-state $S/runs/s1_ft_v2/best_backbone.pt --pointsem $S/runs/s1_ft_v2/best_pointsem.pt --gt-root $GT --out $S/runs/rows_m5t09_v2 --shard $k --nshards $NSH > logs/rows_shard$k.log 2>&1 &
            done; wait ;;
  verifier) V=$S/runs/verifier_v2_purity30
            $PY p1_train_verifier_v2.py --rows runs/rows_m5t09_v2 --out $V > logs/verifier_v2.log 2>&1
            $PY p1_calibrate_v2.py --rows runs/rows_m5t09_v2 --labels $LAB --out $V/calibration.json > logs/calibration_v2.log 2>&1
            $PY p1_theta_q_v2.py --rows runs/rows_m5t09_v2 --verifier $V/verifier_mlp_hand_ptv3.pt --calibration $V/calibration.json --success-key ${SUCCESS_KEY:-success_010m} --out $V/theta_q.json > logs/theta_q_v2.log 2>&1 ;;
  cleanup)  [ -f runs/s1_ft_v2/result.json ] && [ -f runs/gate_new.json ] && rm -rf $S/prepared_train_v2 ;;
  *) echo "unknown STAGE"; exit 2 ;;
esac
