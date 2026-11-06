source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
# the UNMODIFIED run_p1v2_chain_v2_1.sh, stages ruled + verifier.  It writes to $S/runs and $S/logs, so private copies are bound over them (nested bwrap); the restored tree is unchanged.
OV=$T/overlay/chain; rm -rf $OV; mkdir -p $OV; cp -a $S/runs $OV/runs; cp -a $S/logs $OV/logs
rm -f $OV/runs/rule_d_flags_v2_1.jsonl; rm -rf $OV/runs/verifier_v2_1_purity30
NB="bwrap --bind / / --dev-bind /dev /dev --proc /proc --bind $OV/runs $S/runs --bind $OV/logs $S/logs --chdir $S --setenv PYTHONDONTWRITEBYTECODE 1 --setenv HEAD $HEAD --setenv THETA_D_SRC $THETA_D_SRC --setenv OUTCOMES $OUTCOMES --setenv CONFIRM_RULE C0"
run chain_verbatim_ruled $NB --setenv STAGE ruled bash $S/run_p1v2_chain_v2_1.sh
run chain_verbatim_verifier $NB --setenv STAGE verifier bash $S/run_p1v2_chain_v2_1.sh
$PY $T/drivers/cmp_ruled.py $OV/runs/rule_d_flags_v2_1.jsonl $S/runs/rule_d_flags_v2_1.jsonl
for f in verifier_mlp_hand_ptv3.pt calibration.json theta_q.json theta_q_sensitivity_rule_d_off.json verifier_results.json; do
  a=$(sha256sum $OV/runs/verifier_v2_1_purity30/$f | cut -c1-16); b=$(sha256sum $FV/$f | cut -c1-16); echo "$f chain_rerun=$a frozen=$b $([ "$a" == "$b" ] && echo SAME || echo differs)"
done
$PY -c "
import json
V='$OV/runs/verifier_v2_1_purity30/'; F='$FV/'
for n in ('theta_q.json','theta_q_sensitivity_rule_d_off.json','calibration.json','verifier_results.json'):
    a=json.load(open(V+n)); b=json.load(open(F+n)); print(n,'top-level keys differing',[k for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k)])
c=json.load(open(V+'calibration.json'))['mtu3d_platt']; d=json.load(open(F+'calibration.json'))['mtu3d_platt']; print('platt keys differing',[k for k in sorted(set(c)|set(d)) if c.get(k)!=d.get(k)])
"
