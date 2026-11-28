source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
export CUDA_VISIBLE_DEVICES=5
# rerun of the trialS1 tail: the first attempt (st05_tail) started while rows_trialS1 was still writing and read 8 of 13 episodes.  Its output is kept as verifier_trialS1_partial8_INVALID.
SHA=$(awk '{print $1}' $S/sha256_prereg_p1_e1p1_select.txt | head -1)
mv $T/runs/verifier_trialS1 $T/runs/verifier_trialS1_partial8_INVALID
V=$T/runs/verifier_trialS1; ROWS=$T/runs/rows_trialS1
run verifier_trialS1_rerun $PY p1_train_verifier_v2_1.py --rows $ROWS --out $V
run calibrate_trialS1_rerun $PY p1_calibrate_v2_1.py --rows $ROWS --labels $LAB --out $V/calibration.json
run theta_e1p1_trialS1_rerun $PY p1_theta_q_e1p1_v1.py --rows $ROWS --verifier $V/verifier_mlp_hand_ptv3.pt --calibration $V/calibration.json --outcomes $OUTCOMES --labels $LAB --prereg $S/PREREG_P1_E1P1_SELECT_ZH.md --prereg-sha256 $SHA --n-boot 2000 --out $V/theta_q_e1p1.json
run theta_v2_1_trialS1_rerun $PY p1_theta_q_v2_1.py --rows $ROWS --verifier $V/verifier_mlp_hand_ptv3.pt --calibration $V/calibration.json --rule-d $T/runs/rule_d_sample.jsonl --outcomes $OUTCOMES --expected-confirm-rule C0 --success-key success_010m --out $V/theta_q.json
