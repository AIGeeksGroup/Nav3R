source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
export CUDA_VISIBLE_DEVICES=5
# the chain's STAGE=finetune command with the original arguments, on the regenerated clouds; stopped by this driver after the first
# selection evaluation (step STOP_STEP) so that it can be compared with the frozen log.  Not a full 1851-step training run.
STOP_STEP=${STOP_STEP:-400}
L=$T/logs/finetune_full_head.log
mkdir -p $T/prep/val36_EMPTY
t0=$(date +%s)
$PY s1_finetune_pointsem_v1.py --prepared-train $T/prep/prepared_train_v2 --prepared-val36 $T/prep/val36_EMPTY --gt-index $T/prep/prepared_train_v2_ident_index --head-init $R2HEAD --out $T/runs/s1_ft_full_head --epochs 2 --eval-every 400 > $L 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  if grep -q "\"step\": $STOP_STEP, \"selection_goal_mIoU\"" $L; then echo "step $STOP_STEP eval seen; waiting 45 s so the best-checkpoint save can finish, then stopping"; sleep 45; kill $pid; break; fi
  sleep 5
done
wait $pid; rc=$?
t1=$(date +%s)
ls -la --time-style=full-iso $T/runs/s1_ft_full_head/
$PY -c "
import torch
a=torch.load('$T/runs/s1_ft_full_head/best_backbone.pt',map_location='cpu',weights_only=False)['state']
b=torch.load('$FS1/best_backbone.pt',map_location='cpu',weights_only=False)['state']
print('tensors',len(a),'same keys',a.keys()==b.keys())
d=max(float((a[k].float()-b[k].float()).abs().max()) for k in a)
print('max abs diff vs frozen final S1 backbone',d)
"
printf '%s\t%s\t%s\t%s\n' finetune_full_head_stopped_at_$STOP_STEP "$rc" "$((t1-t0))" "s1_finetune_pointsem_v1.py original args; killed by driver after the step-$STOP_STEP eval" >> $T/stage_log.tsv
$PY $T/drivers/cmp_ftlog.py $L $S/logs/s1_ft_v2.log
