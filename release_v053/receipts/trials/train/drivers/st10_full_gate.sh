source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
export CUDA_VISIBLE_DEVICES=5
# the chain's STAGE=gate commands at full size (frozen backbones), on the regenerated clouds
for c in "new:$FS1/best_backbone.pt:$FS1/best_pointsem.pt" "old:$OLDS1/best_backbone.pt:$OLDS1/best_pointsem.pt" "r2init::$R2HEAD"; do
  IFS=: read -r name bb hd <<< "$c"
  run gate_full_$name $PY s1_eval_ckpt_v2.py --prepared $T/prep/prepared_train_v2 --ident-index $T/prep/prepared_train_v2_ident_index --partition confirmation --backbone "$bb" --head "$hd" --precision both --out $T/runs/gate_full_$name.json
done
$PY -c "
import json
for n in ('new','old','r2init'):
    a=json.load(open('$T/runs/gate_full_%s.json'%n)); b=json.load(open('$S/runs/gate_%s.json'%n))
    print(n,'n_clouds',a['n_clouds'],b['n_clouds'],'train',a['train_precision']['goal_mIoU'],b['train_precision']['goal_mIoU'],'deployed',a['deployed_precision']['goal_mIoU'],b['deployed_precision']['goal_mIoU'])
"
