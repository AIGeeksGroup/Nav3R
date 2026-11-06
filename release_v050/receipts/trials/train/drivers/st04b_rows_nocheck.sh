source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
export CUDA_VISIBLE_DEVICES=5
# ARCHIVE ONLY: --check-proposer 0 is the one deviation from the chain's rows command (it skips the cross-check that needs the missing verifier).  No file borrowed from the original.
run rows_frozenS1_nocheck $PY p1_stream_rows_v2_1.py --backbone-state $FS1/best_backbone.pt --pointsem $FS1/best_pointsem.pt --gt-root $GT --out $T/runs/rows_frozenS1 --episodes $SAMPLE --check-proposer 0
$PY $T/drivers/cmp_rows.py $T/runs/rows_frozenS1 $FR > $T/runs/cmp_rows_frozenS1.json; tail -c 900 $T/runs/cmp_rows_frozenS1.json
run rows_trialS1_nocheck $PY p1_stream_rows_v2_1.py --backbone-state $T/runs/s1_ft_sample/best_backbone.pt --pointsem $T/runs/s1_ft_sample/best_pointsem.pt --gt-root $GT --out $T/runs/rows_trialS1 --episodes $SAMPLE --check-proposer 0
