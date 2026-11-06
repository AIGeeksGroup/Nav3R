#!/bin/bash
# build-p1 production chain v2_1 (review-redo fixes RISK-2/3/4, MINOR-3).  NOT launched by build-p1.  Run only after the capture,
# GT/label v2, the redo identity head + theta_D (build-head) and the adopted confirmation rule + bare_outcomes_C.json (confirm-select)
# are final, and the lead has confirmed PREREG_P1V2_DRAFT_v2_1_ZH.md.  Pure PTv3/torch: GPU 5 only.  STAGE=<name> ./run_p1v2_chain_v2_1.sh
#   check    : M0 replay sha check, every complete episode (CPU)                      -> runs/m0_check_full.json
#   prepare  : S1 prepared clouds v2_1 (CPU, fatal on any error, temporary ~25-35 GB)  -> prepared_train_v2/
#   finetune : UNCHANGED s1_finetune_pointsem_v1.py, original args (GPU 5)            -> runs/s1_ft_v2/
#   gate     : confirmation gate evals (new / old S1 / R2-init, both precisions)      -> runs/gate_*.json  (STOP: apply the prereg gate)
#   rows     : crash-safe streaming M5t09 rows with the NEW S1 (NSH processes)        -> runs/rows_m5t09_v2_1/episodes/<identity>/
#   ruled    : rule-D flags of the redo head (CPU)                                    -> runs/rule_d_flags_v2_1.jsonl
#   verifier : verifier v2_1 + Platt v2_1 + theta_q v2_1 (rule D mandatory) + rule-D-off sensitivity
#   cleanup  : delete prepared_train_v2/ (only after finetune + gate)
# Required env for ruled/verifier: HEAD (redo identity head checkpoint), THETA_D_SRC (build-head dec_override_calibration_v2.json),
# OUTCOMES (bare_outcomes_C.json of bare_redo_confirm_select_20261007_r1), CONFIRM_RULE (adopted variant name = components' rule).
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
S=$R/publication/bare_redo_p1_20261007_r1
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
GT=${GT:-$R/publication/bare_redo_gt_train_20261007_r1/gt_clouds/train}
LAB=${LAB:-$R/publication/bare_redo_gt_train_20261007_r1/out}
R2HEAD=$R/publication/bare_r2_pointwise_semantics_20260920_r1/runs/pointsem_v2_prelim/best_pointsem.pt
OLDS1=$R/publication/bare_s1_pointsem_finetune_20260921_r1/runs/s1_ft_e2
ROWS=$S/runs/rows_m5t09_v2_1; V=$S/runs/verifier_v2_1_purity30; RD=$S/runs/rule_d_flags_v2_1.jsonl
NSH=${NSH:-4}
export CUDA_VISIBLE_DEVICES=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
cd $S; mkdir -p runs logs
for f in s1_finetune_pointsem_v1.py:bare_s1_pointsem_finetune_20260921_r1 r1_train_verifier_v1.py:bare_r2_pointwise_semantics_20260920_r1 r1_calibrate_proposals_v1.py:bare_r2_pointwise_semantics_20260920_r1; do
  n=${f%%:*}; o=${f##*:}; [ "$(sha256sum $n | cut -d' ' -f1)" == "$(sha256sum $R/publication/$o/$n | cut -d' ' -f1)" ] || { echo "copy $n differs"; exit 3; }
done
case "${STAGE:?set STAGE}" in
  check)    $PY m0_replay_check_v2.py --out runs/m0_check_full.json > logs/m0_check_full.log 2>&1
            $PY -c "import json,sys; s=json.load(open('runs/m0_check_full.json'))['summary']; sys.exit(0 if s['all_sha_match_v2'] else 5)" ;;
  prepare)  $PY s1_prepare_clouds_v2_1.py --gt-root $GT --out $S/prepared_train_v2 --procs 24 > logs/prepare_v2_1.log 2>&1 ;;
  finetune) mkdir -p $S/prepared_val36_EMPTY; [ -z "$(ls -A $S/prepared_val36_EMPTY)" ] || { echo "val36 dir must stay empty (audit m5)"; exit 4; }
            $PY s1_finetune_pointsem_v1.py --prepared-train $S/prepared_train_v2 --prepared-val36 $S/prepared_val36_EMPTY --gt-index $S/prepared_train_v2_ident_index \
                --head-init $R2HEAD --out $S/runs/s1_ft_v2 --epochs 2 --eval-every 400 > logs/s1_ft_v2.log 2>&1 ;;
  gate)     for c in "new:$S/runs/s1_ft_v2/best_backbone.pt:$S/runs/s1_ft_v2/best_pointsem.pt" "old:$OLDS1/best_backbone.pt:$OLDS1/best_pointsem.pt" "r2init::$R2HEAD"; do
              IFS=: read -r name bb hd <<< "$c"
              $PY s1_eval_ckpt_v2.py --prepared $S/prepared_train_v2 --ident-index $S/prepared_train_v2_ident_index --partition confirmation --backbone "$bb" --head "$hd" --precision both --out runs/gate_$name.json >> logs/gate.log 2>&1
            done; echo "gate evals written - STOP, apply the prereg gate rule before STAGE=rows" ;;
  rows)     pids=""; for k in $(seq 0 $((NSH-1))); do
              $PY p1_stream_rows_v2_1.py --backbone-state $S/runs/s1_ft_v2/best_backbone.pt --pointsem $S/runs/s1_ft_v2/best_pointsem.pt --gt-root $GT --out $ROWS --shard $k --nshards $NSH > logs/rows_v2_1_shard$k.log 2>&1 & pids="$pids $!"
            done; rc=0; for p in $pids; do wait $p || rc=1; done; exit $rc ;;   # a failed shard can simply be re-run (crash-safe resume)
  ruled)    $PY p1_rule_d_flags_v2_1.py --head-checkpoint "${HEAD:?}" --theta-d-source "${THETA_D_SRC:?}" --out $RD > logs/rule_d_v2_1.log 2>&1 ;;
  verifier) : "${OUTCOMES:?}" "${CONFIRM_RULE:?}"
            $PY p1_train_verifier_v2_1.py --rows $ROWS --out $V > logs/verifier_v2_1.log 2>&1
            $PY p1_calibrate_v2_1.py --rows $ROWS --labels $LAB --out $V/calibration.json > logs/calibration_v2_1.log 2>&1
            $PY p1_theta_q_v2_1.py --rows $ROWS --verifier $V/verifier_mlp_hand_ptv3.pt --calibration $V/calibration.json --rule-d $RD --outcomes $OUTCOMES \
                --expected-confirm-rule "$CONFIRM_RULE" --success-key ${SUCCESS_KEY:-success_010m} --out $V/theta_q.json > logs/theta_q_v2_1.log 2>&1
            $PY p1_theta_q_v2_1.py --rows $ROWS --verifier $V/verifier_mlp_hand_ptv3.pt --calibration $V/calibration.json --rule-d-off-sensitivity --outcomes $OUTCOMES \
                --expected-confirm-rule "$CONFIRM_RULE" --success-key ${SUCCESS_KEY:-success_010m} --out $V/theta_q_sensitivity_rule_d_off.json > logs/theta_q_v2_1_sens.log 2>&1 ;;
  cleanup)  [ -f runs/s1_ft_v2/result.json ] && [ -f runs/gate_new.json ] && rm -rf $S/prepared_train_v2 ;;
  *) echo "unknown STAGE"; exit 2 ;;
esac
