"""full-size reproductions on the frozen rows vs the frozen outputs."""
import json, hashlib
from pathlib import Path
T = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/trial/train/runs')
S = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_p1_20261007_r1')
FV = S / 'runs/verifier_v2_1_purity30'; res = {}
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
a = json.load(open(T / 'full_verifier/verifier_results.json')); b = json.load(open(FV / 'verifier_results.json'))
res['verifier'] = dict(per_seed_equal=a['per_seed'] == b['per_seed'], chosen_equal=a['chosen'] == b['chosen'], readouts_equal=a['readouts'] == b['readouts'], mine=a['chosen'], frozen=b['chosen'], mine_per_seed=a['per_seed'], frozen_per_seed=b['per_seed'],
                       mine_readouts={k: round(v['auroc'], 6) for k, v in a['readouts'].items()}, frozen_readouts={k: round(v['auroc'], 6) for k, v in b['readouts'].items()},
                       pt_sha_equal=sha(T / 'full_verifier/verifier_mlp_hand_ptv3.pt') == sha(FV / 'verifier_mlp_hand_ptv3.pt'))
a = json.load(open(T / 'full_verifier/calibration.json'))['mtu3d_platt']; b = json.load(open(FV / 'calibration.json'))['mtu3d_platt']
keys = ('a', 'b', 'n_candidates', 'n_positive', 'n_decisions', 'auroc', 'reliability', 'logit_quantiles')
res['calibration'] = dict(equal={k: a[k] == b[k] for k in keys}, a=(a['a'], b['a']), b=(a['b'], b['b']))
for tag in ('frozenV', 'retrainV'):
    a = json.load(open(T / f'full_theta_e1p1_{tag}.json')); b = json.load(open(FV / 'theta_q_e1p1.json'))
    res[f'theta_e1p1_{tag}'] = dict(theta=(a['theta_q'], b['theta_q']), persist=(a['persist'], b['persist']), grid_equal=a['grid'] == b['grid'], diag_equal=a['diagnostic_first_trigger_precision'] == b['diagnostic_first_trigger_precision'], sens_check=(a.get('sens_check_vs_v2_1_rule_d_off') or {}).get('all_equal'),
                                    source_equal=a['theta_q_source']['selection'] == b['theta_q_source']['selection'], ncell_diff=sum(a['grid'][k] != b['grid'][k] for k in a['grid']))
a = json.load(open(T / 'full_theta_v2_1_frozenV.json')); b = json.load(open(FV / 'theta_q.json'))
res['theta_v2_1'] = dict(theta=(a.get('theta_q'), b.get('theta_q')), grids_equal=a.get('grids') == b.get('grids'), keys_differ=[k for k in b if a.get(k) != b.get(k)])
print(json.dumps(res, indent=1, default=str))
json.dump(res, open(T / 'cmp_full.json', 'w'), indent=1, default=str)
