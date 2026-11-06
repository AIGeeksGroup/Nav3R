"""PREREG_DIRECTIONS_ZH.md: the single val read-out of the variants pre-selected on TA selection (ta_eval_v2.json).
  deployed  purity30 verifier, tau-0.5 pool, theta 0.8          (sanity: must reproduce e7_aligned_v1 idhead_P1 per state)
  D1        purity50 verifier (verifier_p50), tau-0.5 pool, theta 0.6
  D2        all-tau purity30 verifier (verifier_alltau_p30), tau {0.5,0.7,0.9} pool, theta 0.6
  (D3 selected the deployed identity head itself -> its val read-out is e7_aligned_v1 unchanged.)
Identity side (deployed head choice + rule D) per state from e7_aligned_v1.json; P_raw from e7x_diag_v1.json; proposal
side re-scored from the val r1 analyses (val-36 memfix capture, E7X LRU capture), all taus available there.  Aligned
read-out exactly as e7_aligned_v1 (accepted iff q >= theta AND q > P_raw AND NOT rule D; accepted proposal judged by
purity >= 0.5, otherwise the identity choice by the E7 positive set), observed states.  Paired scene-clustered bootstrap
for increment (idhead+P1 - idhead) and for variant - deployed; sets val36, e7x and pooled.  Writes
runs/e7_aligned_variants_v1.json.  Read-only elsewhere.  mtu3d env, CPU.
"""
import collections, json, sys
from pathlib import Path
import numpy as np
import torch

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'
U = P / 'bare_und_improve_20261001_r1'
D = P / 'bare_r2_pointwise_semantics_20260920_r1'
S = P / 'bare_s1_pointsem_finetune_20260921_r1'
T = P / 'bare_paper_metrics_20260929_r1'
sys.path.insert(0, str(D))
from r1_train_verifier_v1 import hand_features, MLP  # noqa: E402

ANALYSIS = {'val36': P / 'bare_memfix_capture_val36_20260921_r1/runs_r1', 'e7x': T / 'e7x_readout/r1_lru_e7x'}
VARIANTS = {'deployed': (S / 'runs/verifier_ft_e2_purity30', 'tau05', 0.8), 'D1_p50': (U / 'runs/verifier_p50', 'tau05', 0.6),
            'D2_alltau_p30': (U / 'runs/verifier_alltau_p30', 'alltau', 0.6)}


def boot(pairs, n=10000, seed=20261001):
    by = collections.defaultdict(list)
    for s, v in pairs:
        by[s].append(v)
    keys = sorted(by); arrs = [np.asarray(by[k], float) for k in keys]
    est = float(np.concatenate(arrs).mean()); rng = np.random.default_rng(seed); out = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(keys), len(keys)); out[i] = np.concatenate([arrs[j] for j in pick]).mean()
    return [round(100 * est, 2), round(100 * float(np.percentile(out, 2.5)), 2), round(100 * float(np.percentile(out, 97.5)), 2)]


def main():
    al = json.load(open(T / 'e7x_readout/e7_aligned_v1.json'))['rows']; dg = json.load(open(T / 'e7x_readout/e7x_diag_v1.json'))['rows']
    models = {}
    for vn, (vd, pool, th) in VARIANTS.items():
        v = torch.load(vd / 'verifier_mlp_hand_ptv3.pt', map_location='cpu', weights_only=False)
        m = MLP(len(v['hand']), bool(v['use_pt'])); m.load_state_dict(v['state']); m.eval(); models[vn] = (m, v)
    recs = {}; out = dict(sets={})
    for name, an in ANALYSIS.items():
        rows_all = [json.loads(l) for l in open(an / 'proposal_rows.jsonl')]; feats_all = np.load(an / 'cluster_feats.npz')['feat']
        assert len(rows_all) == len(feats_all)
        dec = {d['key']: d for d in json.load(open(an / 'r1_proposals.json'))['decision_rows']}
        keep = [i for i, r in enumerate(rows_all) if r['key'] in dec]
        pr = {r['key']: r for r in dg[name]}
        best = {}
        for vn, (vd, pool, th) in VARIANTS.items():
            m, v = models[vn]
            sel = [i for i in keep if pool == 'alltau' or abs(rows_all[i]['tau'] - 0.5) < 1e-9]
            Xh = (np.array([hand_features(rows_all[i], dec[rows_all[i]['key']]['goal']) for i in sel], np.float32) - np.asarray(v['mu'], np.float32)) / np.asarray(v['sd'], np.float32)
            with torch.no_grad():
                q = torch.sigmoid(m(torch.tensor(Xh), torch.tensor(feats_all[sel].astype(np.float32)))).numpy()
            bb = {}
            for j, i in enumerate(sel):
                k = rows_all[i]['key']
                if k not in bb or q[j] > bb[k][0]:
                    bb[k] = (float(q[j]), float(rows_all[i]['purity_target'] or 0.0) >= 0.5)
            best[vn] = bb
        rr = []; mism = 0
        for r in al[name]:
            if not r['observed']:
                continue
            p_raw = float(pr[r['key']]['p_raw']); x = dict(key=r['key'], scene=r['scene'], category=r['category'], id_ok=bool(r['idhead']))
            for vn, (vd, pool, th) in VARIANTS.items():
                b = best[vn].get(r['key']); took = b is not None and b[0] >= th and b[0] > p_raw and not r['rule_d']
                x[vn] = dict(took=took, ok=(b[1] if took else x['id_ok']))
            mism += int(x['deployed']['ok'] != bool(r['idhead_P1']))
            rr.append(x)
        recs[name] = rr
        out['sets'][name] = dict(n_obs=len(rr), deployed_mismatch_vs_e7_aligned_v1=mism)
        print('== %s: %d observed states; deployed reproduction mismatches vs e7_aligned_v1: %d' % (name, len(rr), mism), flush=True)
    recs['pooled'] = recs['val36'] + recs['e7x']
    for name, rr in recs.items():
        s = out['sets'].setdefault(name, dict(n_obs=len(rr)))
        s['idhead'] = float(np.mean([x['id_ok'] for x in rr]))
        for vn in VARIANTS:
            s[vn] = dict(aligned=float(np.mean([x[vn]['ok'] for x in rr])), took=sum(x[vn]['took'] for x in rr),
                         rescue=sum(x[vn]['took'] and x[vn]['ok'] and not x['id_ok'] for x in rr), brk=sum(x[vn]['took'] and x['id_ok'] and not x[vn]['ok'] for x in rr),
                         increment=boot([(x['scene'], float(x[vn]['ok']) - float(x['id_ok'])) for x in rr]))
            if vn != 'deployed':
                s[vn]['vs_deployed'] = boot([(x['scene'], float(x[vn]['ok']) - float(x['deployed']['ok'])) for x in rr])
        print('\n== %s (n %d observed): idhead %.4f' % (name, len(rr), s['idhead']))
        for vn in VARIANTS:
            z = s[vn]
            print('  %-14s aligned %.4f increment %s took %d rescue %d break %d %s' % (vn, z['aligned'], z['increment'], z['took'], z['rescue'], z['brk'],
                                                                                   ('| vs deployed %s' % z['vs_deployed']) if 'vs_deployed' in z else ''))
    json.dump(out, open(U / 'runs/e7_aligned_variants_v1.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
