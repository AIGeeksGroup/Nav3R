source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
export CUDA_VISIBLE_DEVICES=5
mkdir -p $T/prep/val36_EMPTY
run finetune_sample $PY s1_finetune_pointsem_v1.py --prepared-train $T/prep/prepared_sample --prepared-val36 $T/prep/val36_EMPTY --gt-index $T/prep/prepared_sample_ident_index --head-init $R2HEAD --out $T/runs/s1_ft_sample --epochs 6 --eval-every 20 --sel-limit 12
