source $HOME/trial/train/drivers/common.sh
# every file of the chain's packages that exists in the original and is absent from the restored tree, with its size
OUT=$T/runs/orig_vs_restored_missing.tsv; : > $OUT
for d in publication/bare_redo_p1_20261007_r1 publication/bare_redo_train_capture_20261007_r1 publication/bare_redo_train_capture_sup_20261007_r1 publication/bare_redo_gt_train_20261007_r1 publication/bare_redo_m5select_20261007_r1 publication/bare_redo_confirm_select_20261007_r1 publication/bare_redo_head_20261007_r1 publication/bare_r2_pointwise_semantics_20260920_r1 publication/bare_depthspin_rerun_20261006_r1 ptv3/sonata staging/memory_fix_20260921/code staging/recon_fix_20260920/code; do
  (cd $O/runtime/$d && find . -type f -printf '%s\t%P\n') | while IFS=$'\t' read -r sz rel; do
    [ -e "$RT/$d/$rel" ] || printf '%s\t%s\t%s\n' "$d" "$sz" "$rel" >> $OUT
  done
done
wc -l $OUT
cut -f1 $OUT | sort | uniq -c
grep -v "__pycache__\|\.pyc$" $OUT | cut -c1-200 | head -60
echo "--- s1_finetune dir, what the chain needs from it"
ls -la $PUB/bare_s1_pointsem_finetune_20260921_r1 | head -30
ls $PUB/bare_s1_pointsem_finetune_20260921_r1/prepared_train 2>/dev/null | wc -l
ls $O/runtime/publication/bare_s1_pointsem_finetune_20260921_r1/prepared_train 2>/dev/null | wc -l
