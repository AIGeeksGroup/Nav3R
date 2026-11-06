source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
# RETEST 1: the UNMODIFIED run_p1v2_chain_v2_1.sh, STAGE=rows, default arguments (default --check-proposer 3, default NSH=4).
# The chain has no sample flag, but rows resumes by skipping published episodes: a writable copy of runs/ with 4 episodes removed makes it compute exactly those 4.
# Only runs/ and logs/ are bound over.  Neither retested file is under them, so both are read from the restored tree.
VF=$PUB/bare_s1_pointsem_finetune_20260921_r1/runs/verifier_ft_e2_purity30/verifier_mlp_hand_ptv3.pt
echo "--- verifier as seen in the sandbox"; stat -c '%F %s %n' $VF; sha256sum $VF | cut -c1-16
OV=$T/overlay/rows_retest; rm -rf $OV; mkdir -p $OV; cp -a $S/runs $OV/runs; cp -a $S/logs $OV/logs
FOUR=$(echo $SAMPLE | cut -d, -f1,5,7,11)
for i in ${FOUR//,/ }; do rm -rf $OV/runs/rows_m5t09_v2_1/episodes/$i; done
echo "published before run: $(ls $OV/runs/rows_m5t09_v2_1/episodes | wc -l) of 600"
run retest_chain_rows bwrap --bind / / --dev-bind /dev /dev --proc /proc --bind $OV/runs $S/runs --bind $OV/logs $S/logs --chdir $S --setenv PYTHONDONTWRITEBYTECODE 1 --setenv STAGE rows bash $S/run_p1v2_chain_v2_1.sh
echo "published after run: $(ls $OV/runs/rows_m5t09_v2_1/episodes | wc -l) of 600"
for k in 0 1 2 3; do echo "--- shard $k"; grep -v "^Loading\|^Model params" $OV/logs/rows_v2_1_shard$k.log | cut -c1-200; done
G=$T/runs/retest_rows; rm -rf $G; mkdir -p $G/episodes
for i in ${FOUR//,/ }; do cp -a $OV/runs/rows_m5t09_v2_1/episodes/$i $G/episodes/; done
echo "--- cross-check rows"; grep -h -o '"check_clusters_equal_deployed": [a-z]*' $G/episodes/*/decisions.jsonl | sort | uniq -c
$PY $T/drivers/cmp_rows.py $G $FR > $T/runs/cmp_retest_rows.json; tail -c 560 $T/runs/cmp_retest_rows.json; echo
$PY -c "
import sys; sys.path.insert(0,'$S')
import p1v2_1_rows as RW
d,e,c,X=RW.load_rows('$OV/runs/rows_m5t09_v2_1'); print('loader accepts mixed dir: episodes',len(e),'decisions',len(d),'clusters',len(c),'run_ids',len({v['run_id'] for v in e.values()}))
"
