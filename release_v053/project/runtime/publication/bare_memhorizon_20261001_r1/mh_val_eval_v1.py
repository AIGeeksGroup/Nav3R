"""PREREG_MEMHORIZON_ZH.md: the SINGLE val read-out (val-36 + E7X) of the policy selected on TA, against M0, both replayed
from the val inflow capture with the deployed downstream (percentile-5 preprocessing, S1 ft_e2 PTv3, in-loop P1).
Identity side per E7 state (deployed identity-head choice in the E7 positive set, rule D) from e7_aligned_v1.json; P_raw
from the decision's own frozen raw logits (Platt, as online); proposal side = best-q in-loop P1 proposal of the replayed
memory, judged by GT goal-instance purity >= 0.5.  Observed states only.  Also reports target-in-cloud and correct-proposal
rates, and the old-preprocessing aligned read-out (e7_aligned_v1) for reference.  Paired scene-clustered bootstrap.
Usage: mh_val_eval_v1.py <policy>   (replay rows in runs/replay_val_e7x and runs/replay_val_v36).  Writes runs/mh_val_eval_v1.json.
"""
import collections, glob, json, math, os, sys
from pathlib import Path
import numpy as np

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'
A = P / 'bare_memhorizon_20261001_r1'
V = P / 'bare_memhorizon_inflow_val_20261001_r1'
S = P / 'bare_s1_pointsem_finetune_20260921_r1'
T = P / 'bare_paper_metrics_20260929_r1'
THETA = 0.8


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
    pol = sys.argv[1]
    cal = json.load(open(S / 'runs/verifier_ft_e2_purity30/calibration.json'))['mtu3d_platt']
    platt = lambda lg: 1.0 / (1.0 + math.exp(-(float(cal['a']) * lg + float(cal['b']))))
    al = json.load(open(T / 'e7x_readout/e7_aligned_v1.json'))['rows']
    inflow = {}
    for d in glob.glob(str(V / 'runs/inflow_val_chunk*/clouds')):
        for f in glob.glob(d + '/inflow_*.npz'):
            ident, dec = os.path.basename(f)[len('inflow_'):-4].rsplit('_', 1); inflow['%s:%d' % (ident, int(dec))] = f
    out = dict(policy=pol, sets={}); allrecs = {}
    for name, rdir in (('val36', 'replay_val_v36'), ('e7x', 'replay_val_e7x')):
        rows = collections.defaultdict(dict); bad = set()
        for f in (A / 'runs' / rdir).glob('shard_*.jsonl'):
            for l in open(f):
                if l.endswith('\n'):
                    x = json.loads(l)
                    if 'policy' in x:
                        rows[x['policy']]['%s:%d' % (x['identity'], x['decision'])] = x
                        if x['policy'] == 'M0' and not (x.get('m0_sha_match') and x.get('m0_step_match')):
                            bad.add(x['identity'])
        recs = []; miss = collections.Counter()
        for r in al[name]:
            if not r['observed']:
                continue
            k = r['key']
            if k not in rows['M0'] or k not in rows[pol] or k not in inflow or k.rsplit(':', 1)[0] in bad:
                miss['no_replay_or_bad'] += 1; continue
            z = np.load(inflow[k]); real = z['real_obj_mask'].astype(bool); p_raw = platt(float(z['baseline_ground_logits'][real].max())) if real.any() else 0.0
            x = dict(key=k, scene=r['scene'], category=r['category'], id_ok=bool(r['idhead']), old_idhead_P1=bool(r['idhead_P1']))
            for p in ('M0', pol):
                y = rows[p][k]; props = y.get('props') or []; b = max(props, key=lambda t: t['q']) if props else None
                took = b is not None and b['q'] >= THETA and b['q'] > p_raw and not r['rule_d']
                x[p] = dict(took=took, ok=(b['purity'] >= 0.5) if took else x['id_ok'], tgt_in=(y.get('n_tgt') or 0) >= 50, corr=any((t['purity'] or 0) >= 0.5 for t in props))
            recs.append(x)
        allrecs[name] = recs
        out['sets'][name] = dict(n_obs=len(recs), missing=dict(miss), bad_sha_episodes=len(bad))
    allrecs['pooled'] = allrecs['val36'] + allrecs['e7x']
    for name, recs in allrecs.items():
        s = out['sets'].setdefault(name, dict(n_obs=len(recs)))
        s['idhead'] = float(np.mean([x['id_ok'] for x in recs])); s['old_aligned'] = float(np.mean([x['old_idhead_P1'] for x in recs]))
        for p in ('M0', pol):
            s[p] = dict(osg=float(np.mean([x[p]['ok'] for x in recs])), increment=boot([(x['scene'], float(x[p]['ok']) - float(x['id_ok'])) for x in recs]),
                        took=sum(x[p]['took'] for x in recs), rescue=sum(x[p]['took'] and x[p]['ok'] and not x['id_ok'] for x in recs), brk=sum(x[p]['took'] and x['id_ok'] and not x[p]['ok'] for x in recs),
                        tgt_in=float(np.mean([x[p]['tgt_in'] for x in recs])), corr=float(np.mean([x[p]['corr'] for x in recs])))
        s['vs_M0'] = boot([(x['scene'], float(x[pol]['ok']) - float(x['M0']['ok'])) for x in recs])
        print('== %s (n %d observed; %s): idhead %.4f | old-prep aligned %.4f' % (name, len(recs), {k: v for k, v in s.items() if k in ('missing', 'bad_sha_episodes')}, s['idhead'], s['old_aligned']))
        for p in ('M0', pol):
            z = s[p]
            print('  %-6s OSG %.4f increment %s took %d r%d b%d | target-in %.3f correct-exists %.3f' % (p, z['osg'], z['increment'], z['took'], z['rescue'], z['brk'], z['tgt_in'], z['corr']))
        print('  %s vs M0: %s' % (pol, s['vs_M0']))
    json.dump(out, open(A / 'runs/mh_val_eval_v1.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
