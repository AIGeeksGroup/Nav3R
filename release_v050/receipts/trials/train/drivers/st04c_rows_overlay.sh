source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
export CUDA_VISIBLE_DEVICES=5
# WORKAROUND RUN (uses one file from the ORIGINAL): the chain's rows command unchanged (default --check-proposer 3).  The missing verifier is exposed by a private
# nested-bwrap overlay of its directory, so the shared restored tree stays unchanged and the gap stays visible to the other trial agents.
VD=$PUB/bare_s1_pointsem_finetune_20260921_r1/runs/verifier_ft_e2_purity30
OV=$T/overlay/verifier_ft_e2_purity30; rm -rf $OV; mkdir -p $OV; cp -p $VD/* $OV/
ln -s $O/runtime/publication/bare_s1_pointsem_finetune_20260921_r1/runs/verifier_ft_e2_purity30/verifier_mlp_hand_ptv3.pt $OV/verifier_mlp_hand_ptv3.pt
ls -la $OV
TWO=$(echo $SAMPLE | cut -d, -f1,7)
run rows_frozenS1_check_overlay bwrap --bind / / --dev-bind /dev /dev --proc /proc --bind $OV $VD --chdir $S --setenv PYTHONDONTWRITEBYTECODE 1 \
    $PY p1_stream_rows_v2_1.py --backbone-state $FS1/best_backbone.pt --pointsem $FS1/best_pointsem.pt --gt-root $GT --out $T/runs/rows_frozenS1_check --episodes $TWO
grep -h -o '"check_clusters_equal_deployed": [a-z]*' $T/runs/rows_frozenS1_check/episodes/*/decisions.jsonl | sort | uniq -c
