"""Read-only: verifier trigger precision by goal category (decision-level top proposal with q >= theta) per partition."""
import sys, json, collections
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
from r1_train_verifier_v1 import hand_features, MLP
an = Path(sys.argv[2]); ver = sys.argv[3]; theta = float(sys.argv[4]); parts = sys.argv[5].split(',')
rows_all = [json.loads(l) for l in open(an / 'proposal_rows.jsonl')]; feats_all = np.load(an / 'cluster_feats.npz')['feat']
dec = {r['key']: r for r in json.load(open(an / 'r1_proposals.json'))['decision_rows']}
sel = [i for i, r in enumerate(rows_all) if abs(r['tau'] - 0.5) < 1e-9 and r['partition'] in parts]; rows = [rows_all[i] for i in sel]; feats = feats_all[sel].astype(np.float32)
v = torch.load(ver, map_location='cpu', weights_only=False); m = MLP(len(v['hand']), bool(v['use_pt'])).cuda(); m.load_state_dict(v['state']); m.eval()
Xh = (np.array([hand_features(r, dec[r['key']]['goal']) for r in rows], np.float32) - np.asarray(v['mu'], np.float32)) / np.asarray(v['sd'], np.float32)
with torch.no_grad(): q = torch.sigmoid(m(torch.tensor(Xh).cuda(), torch.tensor(feats).cuda() if v['use_pt'] else None)).cpu().numpy()
by = collections.defaultdict(list)
for i, r in enumerate(rows): by[r['key']].append((q[i], r['correct'], r['semantic_ok'], r['purity_target'] >= 0.5))
stat = collections.defaultdict(lambda: [0, 0, 0, 0])
for k, lst in by.items():
    qq, ok, sem, pur = max(lst, key=lambda t: t[0])
    if qq < theta: continue
    c = dec[k]['goal']; s = stat[c]; s[0] += 1; s[1] += int(ok); s[2] += int(sem); s[3] += int(pur)
for c in sorted(stat): n, ok, sem, pur = stat[c]; print(f"{c:11s} fired {n:4d}  correct {ok/n:.2f}  semantic_ok {sem/n:.2f}  purity>=0.5 {pur/n:.2f}")
