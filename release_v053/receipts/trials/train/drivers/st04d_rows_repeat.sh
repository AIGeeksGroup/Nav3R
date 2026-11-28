source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
export CUDA_VISIBLE_DEVICES=5
# noise floor: the same command as rows_frozenS1_nocheck, run again.  repeat-vs-first says how much of the trial-vs-frozen difference is plain run-to-run PTv3 nondeterminism.
run rows_frozenS1_repeat $PY p1_stream_rows_v2_1.py --backbone-state $FS1/best_backbone.pt --pointsem $FS1/best_pointsem.pt --gt-root $GT --out $T/runs/rows_frozenS1_rep --episodes $SAMPLE --check-proposer 0
$PY $T/drivers/cmp_rows.py $T/runs/rows_frozenS1_rep $T/runs/rows_frozenS1 > $T/runs/cmp_rows_repeat_vs_first.json
$PY $T/drivers/cmp_rows.py $T/runs/rows_frozenS1_rep $FR > $T/runs/cmp_rows_repeat_vs_frozen.json
tail -c 620 $T/runs/cmp_rows_repeat_vs_first.json; echo; tail -c 620 $T/runs/cmp_rows_repeat_vs_frozen.json
