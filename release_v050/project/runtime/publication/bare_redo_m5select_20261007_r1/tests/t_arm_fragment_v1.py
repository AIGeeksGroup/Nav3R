"""build-m5 TEST (CPU): with the OLD placeholder components and adopted=M5t09, closed_loop_arm_fragment reproduces the
deployed arm bare_depthspin_rerun_20261006_r1 arms_depthspin.json p3mh_M5t09 field by field (memory_policy, head, theta_D,
p1) and the pinned mh_policy_patch sha equals the deployed package's.  Usage: t_arm_fragment_v1.py COMPONENTS OUT"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import m5_common_v2 as M  # noqa: E402
comp = M.load_components(sys.argv[1], allow_code_test=True); frag = M.closed_loop_arm_fragment(comp, 'M5t09')
arm = json.load(open(M.P / 'bare_depthspin_rerun_20261006_r1/arms_depthspin.json'))['p3mh_M5t09']; cfg = json.load(open(M.DEPLOYED_PACKAGE_CONFIG))
res = {k: frag[k] == arm[k] for k in ('memory_policy', 'head_checkpoint', 'head_inputs', 'head_hidden', 'decision_override_theta', 'p1')}
res['memory_policy_key_order'] = list(frag['memory_policy']) == list(arm['memory_policy'])
res['p1_key_order'] = list(frag['p1']) == list(arm['p1'])
res['mh_policy_patch_sha256'] = frag['mh_policy_patch_sha256'] == cfg['mh_policy_patch_sha256']
res['package_config_arm_equal'] = cfg['arms']['p3mh_M5t09']['memory_policy'] == frag['memory_policy']
json.dump(res, open(sys.argv[2], 'w'), indent=1); print(json.dumps(res))
