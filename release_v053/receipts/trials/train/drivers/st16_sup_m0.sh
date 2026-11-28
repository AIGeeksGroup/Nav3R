source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
# sup145 capture: the M0 replay sha check on the first episodes of its own chunks (the sup capture feeds the identity head, not this chain; this only proves the archived inflow is replayable)
run m0_check_sup_sample $PY m0_replay_check_v2.py --run-glob "$PUB/bare_redo_train_capture_sup_20261007_r1/runs/cap_sup_chunk*" --limit-episodes 8 --out $T/runs/m0_check_sup_sample.json
