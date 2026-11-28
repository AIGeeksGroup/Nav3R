source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
export CUDA_VISIBLE_DEVICES=5
# hand-off with a genuinely fine-tuned checkpoint: the step-400 best checkpoint of the replay run -> rows -> verifier -> Platt -> theta (archive only, no file from the original)
F=$T/runs/s1_ft_full_head; ROWS=$T/runs/rows_ftS1; V=$T/runs/verifier_ftS1
SHA=$(awk '{print $1}' $S/sha256_prereg_p1_e1p1_select.txt | head -1)
run rows_ftS1 $PY p1_stream_rows_v2_1.py --backbone-state $F/best_backbone.pt --pointsem $F/best_pointsem.pt --gt-root $GT --out $ROWS --episodes $SAMPLE --check-proposer 0
run verifier_ftS1 $PY p1_train_verifier_v2_1.py --rows $ROWS --out $V
run calibrate_ftS1 $PY p1_calibrate_v2_1.py --rows $ROWS --labels $LAB --out $V/calibration.json
run theta_e1p1_ftS1 $PY p1_theta_q_e1p1_v1.py --rows $ROWS --verifier $V/verifier_mlp_hand_ptv3.pt --calibration $V/calibration.json --outcomes $OUTCOMES --labels $LAB --prereg $S/PREREG_P1_E1P1_SELECT_ZH.md --prereg-sha256 $SHA --n-boot 2000 --out $V/theta_q_e1p1.json
