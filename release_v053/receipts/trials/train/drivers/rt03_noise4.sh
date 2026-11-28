source $HOME/trial/train/drivers/common.sh
# noise floor on the SAME 4 episodes as the retest: earlier repeat run vs earlier first run (same command, 1 process), and each vs frozen
FOUR=$(echo $SAMPLE | cut -d, -f1,5,7,11)
for n in first rep; do
  src=$T/runs/rows_frozenS1; [ $n = rep ] && src=$T/runs/rows_frozenS1_rep
  D=/tmp/tt_noise4_$n; rm -rf $D; mkdir -p $D/episodes
  for i in ${FOUR//,/ }; do cp -a $src/episodes/$i $D/episodes/; done
done
sum() { $PY -c "
import json,sys
d=json.load(open('$1')); t=d['totals']; print('$2','dec',t['dec_all_equal'],'/',t['dec'],'sha',t['m5_sha_equal'],'clusters',t['clusters_mine'],t['clusters_frozen'],'cfeat_exact',t['cfeat_bitexact'],'/',t['cluster_keys_equal'],'cluster_n_diff',d['fields_with_diffs'].get('cluster_n',0),'purity',d['worst_abs_diff']['purity'],'mean_p',round(d['worst_abs_diff']['mean_p'],4))
"; }
$PY $T/drivers/cmp_rows.py /tmp/tt_noise4_rep /tmp/tt_noise4_first/ > $T/runs/cmp4_rep_vs_first.json; sum $T/runs/cmp4_rep_vs_first.json rep_vs_first
$PY $T/drivers/cmp_rows.py /tmp/tt_noise4_first $FR > $T/runs/cmp4_first_vs_frozen.json; sum $T/runs/cmp4_first_vs_frozen.json first_vs_frozen
$PY $T/drivers/cmp_rows.py $T/runs/retest_rows /tmp/tt_noise4_first > $T/runs/cmp4_retest_vs_first.json; sum $T/runs/cmp4_retest_vs_first.json retest_vs_first
sum $T/runs/cmp_retest_rows.json retest_vs_frozen
rm -rf /tmp/tt_noise4_first /tmp/tt_noise4_rep
