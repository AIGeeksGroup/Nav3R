"""POST-HOC SENSITIVITY (not part of the PREREG_DIRECTIONS_ZH.md gate; written after TA_SELECTION_RECORD_ZH.md and the
single val read-out).  The preregistered navigation proxy (r1 first-order episode policy) triggers on the top proposal
whenever q >= theta, ignoring the deployed acceptance chain.  In P3 a proposal is inserted only if q >= theta AND
q > Platt(best raw logit) AND rule D (s_q_mlp_s42 best fused >= -54.21) did not fire.  This script recomputes the proxy
with that chain ("gated") next to the ungated one, on the episodes whose every decision has identity-head outputs
(ta_heads_v1.pt; 130 large-candidate decisions were never packed -> their episodes are dropped from BOTH proxies so the
two are on the same episodes).  Outcome label purity >= 0.3 (deployed definition) and >= 0.5.  Configs: deployed, D1 p50,
D2 all-tau p30, D2 all-tau p50, deployed verifier on the all-tau pool; theta grid.  Writes runs/ta_navproxy_gated_v1.json.
"""
import collections, json, math, sys
from pathlib import Path
import numpy as np
import torch

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'
U = P / 'bare_und_improve_20261001_r1'
S = P / 'bare_s1_pointsem_finetune_20260921_r1'
D = P / 'bare_r2_pointwise_semantics_20260920_r1'
AN = P / 'bare_abl_noptv3_20260929_r1/runs/r1_ptv3_memfix_heldout'
sys.path.insert(0, str(D))
from r1_train_verifier_v1 import hand_features, MLP  # noqa: E402

VERIFIERS = {'deployed_p30': S / 'runs/verifier_ft_e2_purity30', 'p50': U / 'runs/verifier_p50',
             'alltau_p30': U / 'runs/verifier_alltau_p30', 'alltau_p50': U / 'runs/verifier_alltau_p50'}
CONFIGS = [('deployed_p30', 'tau05'), ('p50', 'tau05'), ('alltau_p30', 'alltau'), ('alltau_p50', 'alltau'), ('deployed_p30', 'alltau')]
THETAS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def main():
    ta = torch.load(U / 'runs/ta_heads_v1.pt', weights_only=False)['rows']
    cal = json.load(open(S / 'runs/verifier_ft_e2_purity30/calibration.json'))['mtu3d_platt']
    platt = lambda lg: 1.0 / (1.0 + math.exp(-(float(cal['a']) * lg + float(cal['b']))))
    gate = {k: (float(r['fused']['s_q_mlp_s42'].max()) >= -54.21, platt(float(r['raw'].max()))) for k, r in ta.items()}
    rows_all = [json.loads(l) for l in open(AN / 'proposal_rows.jsonl')]; feats_all = np.load(AN / 'cluster_feats.npz')['feat']
    dec = {d['key']: d for d in json.load(open(AN / 'r1_proposals.json'))['decision_rows']}
    qs = {}
    for vn, vd in VERIFIERS.items():
        v = torch.load(vd / 'verifier_mlp_hand_ptv3.pt', map_location='cpu', weights_only=False)
        m = MLP(len(v['hand']), bool(v['use_pt'])); m.load_state_dict(v['state']); m.eval()
        Xh = (np.array([hand_features(r, dec[r['key']]['goal']) for r in rows_all], np.float32) - np.asarray(v['mu'], np.float32)) / np.asarray(v['sd'], np.float32)
        with torch.no_grad():
            qs[vn] = torch.sigmoid(m(torch.tensor(Xh), torch.tensor(feats_all.astype(np.float32)))).numpy()
    best = {}
    for vn, pool in CONFIGS:
        bb = {}
        for i, r in enumerate(rows_all):
            if pool == 'tau05' and abs(r['tau'] - 0.5) > 1e-9:
                continue
            q = float(qs[vn][i])
            if r['key'] not in bb or q > bb[r['key']][0]:
                bb[r['key']] = (q, float(r['purity_target'] or 0.0))
        best[(vn, pool)] = bb
    eps = {}
    for part in ('selection', 'confirmation'):
        by_ep = collections.defaultdict(dict)
        for k, d in dec.items():
            if d['partition'] == part:
                by_ep[d['identity']][d['decision']] = d
        keep = []
        for ident, dd in by_ep.items():
            n = next(iter(dd.values()))['bare_n_decisions']; succ = next(iter(dd.values()))['bare_success']
            if n is None or succ is None or not all(i in dd for i in range(n)) or not all(dd[i]['key'] in gate for i in range(n)):
                continue
            keep.append(([dd[i]['key'] for i in range(n)], succ))
        eps[part] = keep

    def proxy(cfg, theta, part, thr, gated):
        o = dict(covered=0, triggered=0, rescued=0, broken=0)
        for keys, succ in eps[part]:
            o['covered'] += 1; first = None
            for i, k in enumerate(keys):
                b = best[cfg].get(k)
                if b is None or b[0] < theta:
                    continue
                if gated and (gate[k][0] or b[0] <= gate[k][1]):
                    continue
                first = (i, b[1] >= thr); break
            if first is None:
                continue
            o['triggered'] += 1; o['rescued'] += int(succ < 0.5 and first[1]); o['broken'] += int(succ >= 0.5 and not first[1] and first[0] < len(keys) - 1)
        o['net'] = o['rescued'] - o['broken']; return o

    out = {}
    print('episodes with full gating info: selection %d, confirmation %d' % (len(eps['selection']), len(eps['confirmation'])))
    for cfg in CONFIGS:
        name = '%s|%s' % cfg
        out[name] = {('%.2f' % th): {p: {('%s_p%d' % ('gated' if g else 'ungated', int(100 * thr))): proxy(cfg, th, p, thr, g) for g in (False, True) for thr in (0.3, 0.5)}
                                    for p in ('selection', 'confirmation')} for th in THETAS}
        print('\n== %s   net (rescued/broken)   ungated p30 | gated p30 | gated p50' % name)
        for th in THETAS:
            x = out[name]['%.2f' % th]
            print('  theta %.2f  ' % th + '   '.join('%s: %3d (%d/%d) | %3d (%d/%d) | %3d' % (
                p[:4], x[p]['ungated_p30']['net'], x[p]['ungated_p30']['rescued'], x[p]['ungated_p30']['broken'],
                x[p]['gated_p30']['net'], x[p]['gated_p30']['rescued'], x[p]['gated_p30']['broken'], x[p]['gated_p50']['net']) for p in ('selection', 'confirmation')))
    json.dump(out, open(U / 'runs/ta_navproxy_gated_v1.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
