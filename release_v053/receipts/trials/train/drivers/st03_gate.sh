source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
export CUDA_VISIBLE_DEVICES=5
for c in "trial:$T/runs/s1_ft_sample/best_backbone.pt:$T/runs/s1_ft_sample/best_pointsem.pt" "frozen:$FS1/best_backbone.pt:$FS1/best_pointsem.pt" "old:$OLDS1/best_backbone.pt:$OLDS1/best_pointsem.pt" "r2init::$R2HEAD"; do
  IFS=: read -r name bb hd <<< "$c"
  run gate_sample_$name $PY s1_eval_ckpt_v2.py --prepared $T/prep/prepared_sample --ident-index $T/prep/prepared_sample_ident_index --partition confirmation --backbone "$bb" --head "$hd" --precision both --out $T/runs/gate_sample_$name.json
done
