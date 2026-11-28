"""build-m5 TEST (CPU): the TA rows' fused logits / rule-D flags equal the DEPLOYED f3_head_infer.F3Head.apply (closed-loop
code path) fed with the cached head inputs of the same decisions.  Usage: t_head_apply_v1.py COMPONENTS TA_ROWS OUT"""
import json, sys
from pathlib import Path
import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import m5_common_v2 as M  # noqa: E402

comp = M.load_components(sys.argv[1], allow_code_test=True); tr = json.load(open(sys.argv[2])); F3 = M.load_pinned('f3_head_infer')
head = F3.F3Head(comp['head']['checkpoint'], comp['head']['inputs'], comp['head']['hidden'], torch.device('cpu'),
                 decision_override_theta=None if comp['theta_D'].get('rule_d_disabled') else comp['theta_D']['value'])
n = dict(rows=0, fused_exact=0, rule_d_equal=0, max_abs_diff=0.0)
for k, r in tr['rows'].items():
    ident, dec = k.rsplit(':', 1); e = tr['episodes'][ident]
    z = np.load(Path(e['run_dir']) / f'clouds/head_{ident}_{int(dec):04d}.npz')
    base = dict(mtu3d_query_features=torch.from_numpy(z['qfeat'].astype(np.float32))[None], ground_logits=torch.from_numpy(z['baseline_ground_logits'])[None],
                decision_logits=torch.from_numpy(z['baseline_decision_logits'])[None])
    _, aud = head.apply(dict(ground_logits=base['ground_logits']), base, dict(real_obj_pad_masks=torch.from_numpy(z['real_obj_mask'])[None]), None, str(z['goal_category']))
    f = np.asarray(aud['fused_ground_logits'], np.float32)[np.asarray(r['real_idx'], int)]
    d = float(np.abs(f - np.asarray(r['fused'], np.float32)).max()) if len(f) else 0.0
    n['rows'] += 1; n['fused_exact'] += int(d == 0.0); n['rule_d_equal'] += int(bool(aud['decision_overridden']) == bool(r['rule_d'])); n['max_abs_diff'] = max(n['max_abs_diff'], d)
n['rule_d_fired'] = sum(1 for r in tr['rows'].values() if r['rule_d'])
json.dump(n, open(sys.argv[3], 'w'), indent=1); print(json.dumps(n))
