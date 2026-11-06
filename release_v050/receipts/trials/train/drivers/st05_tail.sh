source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
export CUDA_VISIBLE_DEVICES=5
SHA=$(awk '{print $1}' $S/sha256_prereg_p1_e1p1_select.txt | head -1)
run ruled_sample $PY p1_rule_d_flags_v2_1.py --head-checkpoint $HEAD --theta-d-source $THETA_D_SRC --out $T/runs/rule_d_sample.jsonl --episodes $SAMPLE
$PY $T/drivers/cmp_ruled.py $T/runs/rule_d_sample.jsonl $S/runs/rule_d_flags_v2_1.jsonl
for tag in trialS1 frozenS1; do
  V=$T/runs/verifier_$tag; ROWS=$T/runs/rows_$tag
  run verifier_$tag $PY p1_train_verifier_v2_1.py --rows $ROWS --out $V
  run calibrate_$tag $PY p1_calibrate_v2_1.py --rows $ROWS --labels $LAB --out $V/calibration.json
  run theta_e1p1_$tag $PY p1_theta_q_e1p1_v1.py --rows $ROWS --verifier $V/verifier_mlp_hand_ptv3.pt --calibration $V/calibration.json --outcomes $OUTCOMES --labels $LAB --prereg $S/PREREG_P1_E1P1_SELECT_ZH.md --prereg-sha256 $SHA --n-boot 2000 --out $V/theta_q_e1p1.json
  run theta_v2_1_$tag $PY p1_theta_q_v2_1.py --rows $ROWS --verifier $V/verifier_mlp_hand_ptv3.pt --calibration $V/calibration.json --rule-d $T/runs/rule_d_sample.jsonl --outcomes $OUTCOMES --expected-confirm-rule C0 --success-key success_010m --out $V/theta_q.json
done
