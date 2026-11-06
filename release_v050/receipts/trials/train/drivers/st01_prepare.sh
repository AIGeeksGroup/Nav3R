source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
run prepare_sample $PY s1_prepare_clouds_v2_1.py --gt-root $GT --out $T/prep/prepared_sample --procs 6 --episodes $SAMPLE
$PY $T/drivers/cmp_prepare.py $T/prep/prepared_sample_prepare_summary.json $S/prepared_train_v2_prepare_summary.json
