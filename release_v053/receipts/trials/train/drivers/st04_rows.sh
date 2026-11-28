source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
export CUDA_VISIBLE_DEVICES=5
run rows_frozenS1 $PY p1_stream_rows_v2_1.py --backbone-state $FS1/best_backbone.pt --pointsem $FS1/best_pointsem.pt --gt-root $GT --out $T/runs/rows_frozenS1 --episodes $SAMPLE
$PY $T/drivers/cmp_rows.py $T/runs/rows_frozenS1 $FR > $T/runs/cmp_rows_frozenS1.json; tail -c 1500 $T/runs/cmp_rows_frozenS1.json
run rows_trialS1 $PY p1_stream_rows_v2_1.py --backbone-state $T/runs/s1_ft_sample/best_backbone.pt --pointsem $T/runs/s1_ft_sample/best_pointsem.pt --gt-root $GT --out $T/runs/rows_trialS1 --episodes $SAMPLE
