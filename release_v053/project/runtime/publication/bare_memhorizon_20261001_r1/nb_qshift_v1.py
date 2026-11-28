"""Premise check for the B2 lever (diagnosis only, train held-out): does the deployed verifier score CORRECT proposals
lower on the deployed preprocessing (percentile 5, M0 replay) than on the offline preprocessing it was trained under
(percentile 25, memfix held-out analysis)?  Same decisions (keys present in both); per decision the best-q correct
(purity >= 0.5) proposal and the best-q incorrect one."""
import json, math, sys, collections
from pathlib import Path
import numpy as np, torch
P = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
sys.path.insert(0, str(P / 'bare_r2_pointwise_semantics_20260920_r1'))
from r1_train_verifier_v1 import hand_features, MLP
AN = P / 'bare_abl_noptv3_20260929_r1/runs/r1_ptv3_memfix_heldout'; S = P / 'bare_s1_pointsem_finetune_20260921_r1'
v = torch.load(S / 'runs/verifier_ft_e2_purity30/verifier_mlp_hand_ptv3.pt', map_location='cpu', weights_only=False)
m = MLP(len(v['hand']), True); m.load_state_dict(v['state']); m.eval()
rows = [json.loads(l) for l in open(AN / 'proposal_rows.jsonl')]; feats = np.load(AN / 'cluster_feats.npz')['feat']
dec = {d['key']: d for d in json.load(open(AN / 'r1_proposals.json'))['decision_rows']}
sel = [i for i, r in enumerate(rows) if abs(r['tau'] - 0.5) < 1e-9 and r['key'] in dec]
Xh = (np.array([hand_features(rows[i], dec[rows[i]['key']]['goal']) for i in sel], np.float32) - v['mu']) / v['sd']
with torch.no_grad():
    q = torch.sigmoid(m(torch.tensor(Xh, dtype=torch.float32), torch.tensor(feats[sel].astype(np.float32)))).numpy()
old = collections.defaultdict(lambda: [None, None])
for j, i in enumerate(sel):
    k = rows[i]['key']; c = (rows[i]['purity_target'] or 0) >= 0.5; slot = 0 if c else 1
    if old[k][slot] is None or q[j] > old[k][slot]: old[k][slot] = float(q[j])
new = collections.defaultdict(lambda: [None, None])
for f in (P / 'bare_memhorizon_20261001_r1/runs/replay_v1').glob('shard_*.jsonl'):
    for l in open(f):
        if l.endswith('\n'):
            x = json.loads(l)
            if x.get('policy') != 'M0': continue
            k = '%s:%d' % (x['identity'], x['decision'])
            for p in x.get('props') or []:
                slot = 0 if (p['purity'] or 0) >= 0.5 else 1
                if new[k][slot] is None or p['q'] > new[k][slot]: new[k][slot] = p['q']
for slot, name in ((0, 'correct'), (1, 'incorrect')):
    ks = [k for k in old if k in new and old[k][slot] is not None and new[k][slot] is not None]
    a = np.array([old[k][slot] for k in ks]); b = np.array([new[k][slot] for k in ks])
    print('%-9s matched decisions %4d | q old-prep median %.3f  deployed-prep median %.3f | share >= 0.8: old %.3f deployed %.3f | paired median diff %+.3f' % (
        name, len(ks), np.median(a), np.median(b), (a >= 0.8).mean(), (b >= 0.8).mean(), np.median(b - a)))
