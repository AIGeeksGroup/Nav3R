source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
export CUDA_VISIBLE_DEVICES=5
# RETEST 2: tests/t_chain_v2_1.py unmodified.  It writes inside tests/, so a writable copy of tests/ is bound over it.  The old head is NOT overlaid: it is read from the restored tree.
VH=$PUB/bare_f3_input_fusion_20260919_r1/runs_strict/s_q_mlp_s42/best_head.pt
echo "--- old head as seen in the sandbox"; stat -c '%F %s %n' $VH; sha256sum $VH | cut -c1-16
cmp $S/tests/t_chain_v2_1.py $O/runtime/publication/bare_redo_p1_20261007_r1/tests/t_chain_v2_1.py && echo "test script identical to original"
TOV=$T/overlay/tests_retest; rm -rf $TOV; mkdir -p $T/overlay; cp -a $S/tests $TOV; rm -rf $TOV/chain_v2_1 $TOV/crash_resume
run retest_t_chain bwrap --bind / / --dev-bind /dev /dev --proc /proc --bind $TOV $S/tests --chdir $S --setenv PYTHONDONTWRITEBYTECODE 1 \
    $PY tests/t_chain_v2_1.py --rows tests/stream_v2_1 --out-json $S/tests/t_chain_v2_1.json > $T/logs/retest_t_chain.log 2>&1
echo "rc recorded in stage_log"; tail -3 $T/logs/retest_t_chain.log | cut -c1-200
$PY -c "
import json
a=json.load(open('$TOV/t_chain_v2_1.json')); b=json.load(open('$S/tests/t_chain_v2_1.json'))
print('PASS trial',a['PASS'],'frozen',b['PASS'])
print('negative cases equal',a['negative_cases_ok']==b['negative_cases_ok'],a['negative_cases_ok'])
for k in ('theta_q','coverage_exclusions','vetoed_rule_d_at_0_3','truncated_by_C','truncated_identity_partition'):
    print(k,a['theta_q_production'].get(k),b['theta_q_production'].get(k))
print('calibrate equal',a['calibrate']['tail']==b['calibrate']['tail'],'rule_d rc',a['rule_d']['rc'])
"
cp -p $TOV/t_chain_v2_1.json $T/evidence/t_chain_v2_1_retest.json
