source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
export CUDA_VISIBLE_DEVICES=5
# WORKAROUND RUN (uses one file from the ORIGINAL): t_chain_v2_1.py with the missing old deployed head exposed by a private overlay of its directory; the shared restored tree is unchanged.
VD=$PUB/bare_f3_input_fusion_20260919_r1/runs_strict/s_q_mlp_s42
OV=$T/overlay/s_q_mlp_s42; rm -rf $OV; mkdir -p $OV; cp -p $VD/* $OV/
ln -s $O/runtime/publication/bare_f3_input_fusion_20260919_r1/runs_strict/s_q_mlp_s42/best_head.pt $OV/best_head.pt
TOV=$T/overlay/tests; rm -rf $TOV/chain_v2_1
run test_chain_overlay bwrap --bind / / --dev-bind /dev /dev --proc /proc --bind $TOV $S/tests --bind $OV $VD --chdir $S --setenv PYTHONDONTWRITEBYTECODE 1 \
    $PY tests/t_chain_v2_1.py --rows tests/stream_v2_1 --out-json $S/tests/t_chain_v2_1.json
$PY -c "
import json
a=json.load(open('$TOV/t_chain_v2_1.json')); b=json.load(open('$S/tests/t_chain_v2_1.json'))
print('PASS trial',a['PASS'],'frozen',b['PASS'])
print('negative cases trial',a['negative_cases_ok']); print('negative cases frozen',b['negative_cases_ok'])
for k in ('theta_q','coverage_exclusions','vetoed_rule_d_at_0_3','truncated_by_C','truncated_identity_partition'):
    print(k,a['theta_q_production'].get(k),b['theta_q_production'].get(k))
print('calibrate trial',a['calibrate']['tail'][:150]); print('calibrate frozen',b['calibrate']['tail'][:150])
"
