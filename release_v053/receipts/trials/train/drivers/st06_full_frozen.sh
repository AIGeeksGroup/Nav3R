source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
export CUDA_VISIBLE_DEVICES=5
SHA=$(awk '{print $1}' $S/sha256_prereg_p1_e1p1_select.txt | head -1)
V=$T/runs/full_verifier; mkdir -p $V
run full_verifier $PY p1_train_verifier_v2_1.py --rows $FR --out $V
run full_calibrate $PY p1_calibrate_v2_1.py --rows $FR --labels $LAB --out $V/calibration.json
run full_ruled $PY p1_rule_d_flags_v2_1.py --head-checkpoint $HEAD --theta-d-source $THETA_D_SRC --out $T/runs/rule_d_full.jsonl
run full_theta_e1p1_frozenV $PY p1_theta_q_e1p1_v1.py --rows $FR --verifier $FV/verifier_mlp_hand_ptv3.pt --calibration $FV/calibration.json --outcomes $OUTCOMES --labels $LAB --prereg $S/PREREG_P1_E1P1_SELECT_ZH.md --prereg-sha256 $SHA --sens-ref $FV/theta_q_sensitivity_rule_d_off.json --out $T/runs/full_theta_e1p1_frozenV.json
run full_theta_e1p1_retrainV $PY p1_theta_q_e1p1_v1.py --rows $FR --verifier $V/verifier_mlp_hand_ptv3.pt --calibration $V/calibration.json --outcomes $OUTCOMES --labels $LAB --prereg $S/PREREG_P1_E1P1_SELECT_ZH.md --prereg-sha256 $SHA --sens-ref $FV/theta_q_sensitivity_rule_d_off.json --out $T/runs/full_theta_e1p1_retrainV.json
run full_theta_v2_1_frozenV $PY p1_theta_q_v2_1.py --rows $FR --verifier $FV/verifier_mlp_hand_ptv3.pt --calibration $FV/calibration.json --rule-d $T/runs/rule_d_full.jsonl --outcomes $OUTCOMES --expected-confirm-rule C0 --success-key success_010m --out $T/runs/full_theta_v2_1_frozenV.json
run full_m0_check $PY m0_replay_check_v2.py --out $T/runs/m0_check_full.json
$PY $T/drivers/cmp_ruled.py $T/runs/rule_d_full.jsonl $S/runs/rule_d_flags_v2_1.jsonl
$PY $T/drivers/cmp_full.py
