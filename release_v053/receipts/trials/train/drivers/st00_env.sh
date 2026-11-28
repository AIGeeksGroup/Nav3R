source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
echo "--- python"; ls -la $PY; $PY -V
$PY -c "
import sys, torch, numpy, scipy
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'exe', sys.executable)
import torch_scatter; print('torch_scatter', torch_scatter.__file__)
import spconv; print('spconv', spconv.__file__)
"
echo "--- byte-identity checks of the chain (same logic as run_p1v2_chain_v2_1.sh)"
for f in s1_finetune_pointsem_v1.py:bare_s1_pointsem_finetune_20260921_r1 r1_train_verifier_v1.py:bare_r2_pointwise_semantics_20260920_r1 r1_calibrate_proposals_v1.py:bare_r2_pointwise_semantics_20260920_r1; do
  n=${f%%:*}; o=${f##*:}
  a=$(sha256sum $n | cut -d' ' -f1); b=$(sha256sum $PUB/$o/$n | cut -d' ' -f1)
  [ "$a" == "$b" ] && echo "same $n" || echo "COPY DIFFERS $n ($a vs $b)"
done
echo "--- paths named by the chain and the theta step"
for p in $PY $GT $LAB $R2HEAD $OLDS1/best_backbone.pt $OLDS1/best_pointsem.pt $OUTCOMES $HEAD $THETA_D_SRC $RT/ptv3/checkpoints/sonata.pth $RT/ptv3/bare_v182b_scene_split_S2_20260919.json \
   $RT/ptv3/sonata $RT/staging/memory_fix_20260921/code $RT/staging/recon_fix_20260920/code $PUB/bare_depthspin_rerun_20261006_r1/p1_proposals.py $PUB/bare_depthspin_rerun_20261006_r1/package_config.json \
   $PUB/bare_depthspin_rerun_20261006_r1/arms_depthspin.json $PUB/bare_depthspin_rerun_20261006_r1/f3_head_infer.py $S/prepared_train_v2_ident_index/index_p1v2.jsonl $FS1/best_backbone.pt $FS1/best_pointsem.pt $FV/verifier_mlp_hand_ptv3.pt \
   $PUB/bare_f3_input_fusion_20260919_r1/runs_strict/s_q_mlp_s42/best_head.pt ; do
  if [ -e "$p" ]; then echo "ok      ${p#$W/}"; else echo "MISSING ${p#$W/}  (orig: $(ls -la ${p/$W/$O} 2>&1 | cut -c1-140))"; fi
done
echo "--- file counts restored vs orig"
for d in bare_redo_train_capture_20261007_r1 bare_redo_train_capture_sup_20261007_r1 bare_redo_gt_train_20261007_r1 bare_redo_m5select_20261007_r1 bare_redo_confirm_select_20261007_r1 bare_redo_head_20261007_r1 bare_redo_p1_20261007_r1 bare_r2_pointwise_semantics_20260920_r1; do
  a=$(find $PUB/$d -type f 2>/dev/null | wc -l); b=$(find $O/runtime/publication/$d -type f 2>/dev/null | wc -l); echo "$d restored_files=$a orig_files=$b"
done
