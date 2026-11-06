import json, sys
from pathlib import Path
import numpy as np, torch
P = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
L = P / 'bare_train_semantic_labels_20260920_r1/out/shard_00/labels_00.jsonl'
x = json.loads(open(L).readline())
print('LABEL keys', {k: (type(v).__name__, (v if not isinstance(v, (list, dict)) else (v[:5] if isinstance(v, list) else list(v)[:8]))) for k, v in x.items()})
sp = json.load(open(P / 'bare_f3_input_fusion_20260919_r1/strict_labels/strict_positives.json'))
print('STRICT type', type(sp).__name__, len(sp), list(sp.items())[:3] if isinstance(sp, dict) else sp[:2])
AN = P / 'bare_abl_noptv3_20260929_r1/runs/r1_ptv3_memfix_heldout'
r1 = json.load(open(AN / 'r1_proposals.json'))
print('R1 keys', list(r1))
for k, v in r1.items():
    if isinstance(v, list) and v:
        print('  list', k, len(v), {kk: (vv if not isinstance(vv, (list, dict)) else type(vv).__name__) for kk, vv in v[0].items()} if isinstance(v[0], dict) else v[0])
    elif isinstance(v, dict):
        print('  dict', k, list(v)[:10])
    else:
        print('  ', k, v)
pr = json.loads(open(AN / 'proposal_rows.jsonl').readline())
print('PROPROW', {k: (vv if not isinstance(vv, (list, dict)) else (type(vv).__name__, len(vv))) for k, vv in pr.items()})
z = np.load(AN / 'cluster_feats.npz'); print('NPZ', {k: z[k].shape for k in z.files})
S = P / 'bare_s1_pointsem_finetune_20260921_r1/runs/verifier_ft_e2_purity30'
print('CAL', json.load(open(S / 'calibration.json')))
v = torch.load(S / 'verifier_mlp_hand_ptv3.pt', map_location='cpu', weights_only=False)
print('VER keys', {k: (vv if not hasattr(vv, '__len__') or isinstance(vv, str) else (type(vv).__name__, len(vv))) for k, vv in v.items()})
vr = json.load(open(S / 'verifier_results.json'))
print('VR keys', list(vr))
pol = vr.get('policy', {})
print('POLICY keys', list(pol))
for m, d in pol.items():
    print(' ', m, list(d)[:10])
    for kk, vv in d.items():
        print('   ', kk, json.dumps(vv)[:600])
    break
