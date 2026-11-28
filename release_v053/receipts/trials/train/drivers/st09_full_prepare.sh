source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
# the chain's STAGE=prepare command at full size, output in the trial folder (28 GiB, deleted at the end of the trial)
run prepare_full $PY s1_prepare_clouds_v2_1.py --gt-root $GT --out $T/prep/prepared_train_v2 --procs 24
$PY $T/drivers/cmp_prepare.py $T/prep/prepared_train_v2_prepare_summary.json $S/prepared_train_v2_prepare_summary.json
cmp $T/prep/prepared_train_v2_ident_index/index_p1v2.jsonl $S/prepared_train_v2_ident_index/index_p1v2.jsonl && echo IDENT_INDEX_IDENTICAL
