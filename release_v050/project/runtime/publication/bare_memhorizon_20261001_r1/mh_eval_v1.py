"""PREREG_MEMHORIZON_ZH.md: TA evaluation of the replayed memory policies (train S2 held-out; selection = choice,
confirmation = report).  Per policy and decision (replay rows of mh_replay_v2):
  aligned read-out  deployed identity head s_q_mlp_s42 choice; rule D (best fused >= -54.21); best-q proposal among the
                    in-loop P1 proposals (top-16 by mean p); accepted iff q >= 0.8 and q > Platt(best raw logit) and not
                    rule D; correct = accepted ? GT goal-instance purity >= 0.5 : identity choice in the positive set.
  recall            target in the PTv3 input (>= 50 GT goal-instance points); a correct proposal (purity >= 0.5) exists.
  navigation proxy  first-order episode policy on the bare trajectory, gated (deployed acceptance chain) and ungated,
                    outcome purity >= 0.3, episodes whose every decision has a replay row + identity-head outputs.
  cost              mean PTv3 input points, prepare / encode seconds, merge seconds per update.
Only decisions whose inflow record matches the TA row (same real-candidate count, raw logits within 1e-3) are used; the
M0 replay must have matched the recorded deployed-map sha256 at every decision of an episode (else the episode is dropped
and counted).  Selection rule, gates and reporting exactly as preregistered.  Writes runs/mh_eval_v1.json.  CPU.
"""
import collections, glob, json, math, os, sys
from pathlib import Path
import numpy as np
import torch

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'
A = P / 'bare_memhorizon_20261001_r1'
K = P / 'bare_memhorizon_inflow_20261001_r1'
U = P / 'bare_und_improve_20261001_r1'
S = P / 'bare_s1_pointsem_finetune_20260921_r1'
L = P / 'bare_train_semantic_labels_20260920_r1'
AN = P / 'bare_abl_noptv3_20260929_r1/runs/r1_ptv3_memfix_heldout'
THETA = 0.8; THETA_D = -54.21
SIMPLICITY = ['M0', 'M6', 'M1a', 'M2a', 'M1b', 'M2b', 'M3k2', 'M3k5', 'M3k10', 'M4', 'M5t07', 'M5t09']
CAP_PTV3 = 262144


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
    replay_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else A / 'runs/replay_v1'
    rows = collections.defaultdict(dict); ep_done = {}
    for f in sorted(replay_dir.glob('shard_*.jsonl')):
        for l in open(f):
            if not l.endswith('\n'):
                continue
            x = json.loads(l)
            if x.get('episode_done'):
                ep_done[x['identity']] = x; continue
            rows[x['policy']]['%s:%d' % (x['identity'], x['decision'])] = x
    pols = [p for p in SIMPLICITY if p in rows]
    # control validation: every M0 row of an episode must match the recorded deployed-map sha
    bad_eps = {k.rsplit(':', 1)[0] for k, x in rows['M0'].items() if not (x.get('m0_sha_match') and x.get('m0_step_match'))}
    ta = torch.load(U / 'runs/ta_heads_v1.pt', weights_only=False)['rows']
    labels = {}
    for f in (L / 'out').glob('*/labels_*.jsonl'):
        for l in open(f):
            x = json.loads(l); labels['%s:%d' % (x['identity'], int(x['decision_index']))] = x
    cal = json.load(open(S / 'runs/verifier_ft_e2_purity30/calibration.json'))['mtu3d_platt']
    platt = lambda lg: 1.0 / (1.0 + math.exp(-(float(cal['a']) * lg + float(cal['b']))))
    inflow = {}
    for d in glob.glob(str(K / 'runs/inflow_train_chunk*/clouds')):
        for f in glob.glob(d + '/inflow_*.npz'):
            ident, dec = os.path.basename(f)[len('inflow_'):-4].rsplit('_', 1); inflow['%s:%d' % (ident, int(dec))] = f
    aligned = {}
    for k in rows['M0']:
        if k not in ta or k not in inflow or k.rsplit(':', 1)[0] in bad_eps:
            continue
        z = np.load(inflow[k]); raw = z['baseline_ground_logits'][z['real_obj_mask'].astype(bool)]
        aligned[k] = bool(len(raw) == len(ta[k]['raw']) and np.abs(raw - ta[k]['raw']).max() <= 1e-3)
    keys = [k for k, ok in aligned.items() if ok]
    gate = {k: (float(ta[k]['fused']['s_q_mlp_s42'].max()) >= THETA_D, platt(float(ta[k]['raw'].max()))) for k in keys}
    print('replayed decisions (M0) %d; episodes failing the deployed-map sha check %d; TA-aligned decisions %d of %d' % (len(rows['M0']), len(bad_eps), len(keys), len(aligned)), flush=True)

    def best(x):
        props = x.get('props') or []
        if not props:
            return None
        b = max(props, key=lambda t: t['q']); return b

    recs = {p: {} for p in pols}
    for p in pols:
        for k in keys:
            x = rows[p].get(k)
            if x is None or 'error' in x:
                continue
            r = ta[k]; lab = labels[k]; pos = set(int(i) for i in lab['positives']); f = r['fused']['s_q_mlp_s42']
            id_ok = int(r['real_idx'][int(np.argmax(f))]) in pos; b = best(x); rule_d, p_raw = gate[k]
            took = b is not None and b['q'] >= THETA and b['q'] > p_raw and not rule_d
            recs[p][k] = dict(scene=r['scene'], part=r['partition'], observed=bool(lab.get('observed_so_far')), id_ok=id_ok, took=took,
                              ok=(b['purity'] >= 0.5) if took else id_ok, tgt_in=(x.get('n_tgt') or 0) >= 50, corr=any((t['purity'] or 0) >= 0.5 for t in (x.get('props') or [])),
                              b=(b['q'], b['purity']) if b else None, n_ptv3=x.get('n_ptv3'), t_prep=x.get('t_prepare'), t_enc=x.get('t_encode'), merge_s=x.get('merge_s'))
    # episodes for the navigation proxy: every decision of the episode replayed (all policies) and TA-aligned
    dec = {d['key']: d for d in json.load(open(AN / 'r1_proposals.json'))['decision_rows']}
    be = collections.defaultdict(dict)
    for k, d in dec.items():
        be[d['identity']][d['decision']] = d
    eps = {'selection': [], 'confirmation': []}
    for ident, dd in be.items():
        n = next(iter(dd.values()))['bare_n_decisions']; succ = next(iter(dd.values()))['bare_success']; part = next(iter(dd.values()))['partition']
        if part not in eps or n is None or succ is None or not all(i in dd for i in range(n)):
            continue
        ks = ['%s:%d' % (ident, i) for i in range(n)]
        if all(all(k in recs[p] for p in pols) for k in ks):
            eps[part].append((ks, succ))

    def proxy(p, part, gated, thr=0.3):
        o = dict(covered=0, rescued=0, broken=0)
        for ks, succ in eps[part]:
            o['covered'] += 1; first = None
            for i, k in enumerate(ks):
                b = recs[p][k]['b']
                if b is None or b[0] < THETA or (gated and (gate[k][0] or b[0] <= gate[k][1])):
                    continue
                first = (i, (b[1] or 0) >= thr); break
            if first is None:
                continue
            o['rescued'] += int(succ < 0.5 and first[1]); o['broken'] += int(succ >= 0.5 and not first[1] and first[0] < len(ks) - 1)
        o['net'] = o['rescued'] - o['broken']; return o

    common = set.intersection(*[set(recs[p]) for p in pols])
    out = dict(n_bad_sha_episodes=len(bad_eps), n_aligned=len(keys), n_common=len(common), episodes={k: len(v) for k, v in eps.items()}, policies={})
    for p in pols:
        res = {}
        for part in ('selection', 'confirmation'):
            ob = [(k, recs[p][k]) for k in sorted(common) if recs[p][k]['part'] == part and recs[p][k]['observed']]
            al = [(k, recs[p][k]) for k in sorted(common) if recs[p][k]['part'] == part]
            wr = [(k, x) for k, x in ob if not x['id_ok']]
            s = dict(n_obs=len(ob), osg=float(np.mean([x['ok'] for _, x in ob])), idhead=float(np.mean([x['id_ok'] for _, x in ob])), took=sum(x['took'] for _, x in ob),
                     rescue=sum(x['took'] and x['ok'] and not x['id_ok'] for _, x in ob), brk=sum(x['took'] and x['id_ok'] and not x['ok'] for _, x in ob),
                     tgt_in_obs=float(np.mean([x['tgt_in'] for _, x in ob])), corr_obs=float(np.mean([x['corr'] for _, x in ob])),
                     tgt_in_wrong=float(np.mean([x['tgt_in'] for _, x in wr])) if wr else None, corr_wrong=float(np.mean([x['corr'] for _, x in wr])) if wr else None,
                     nav_gated=proxy(p, part, True), nav_ungated=proxy(p, part, False), nav_gated_p50=proxy(p, part, True, 0.5),
                     n_ptv3=float(np.mean([x['n_ptv3'] for _, x in al if x['n_ptv3']])), t_prep=float(np.mean([x['t_prep'] for _, x in al if x['t_prep'] is not None])),
                     t_enc=float(np.mean([x['t_enc'] for _, x in al if x['t_enc'] is not None])), merge_s=float(np.mean([x['merge_s'] for _, x in al if x['merge_s'] is not None])))
            if p != 'M0':
                base = {k: recs['M0'][k] for k, _ in ob}
                s['vs_M0'] = boot([(x['scene'], float(x['ok']) - float(base[k]['ok'])) for k, x in ob])
                s['tgt_in_vs_M0'] = boot([(x['scene'], float(x['tgt_in']) - float(base[k]['tgt_in'])) for k, x in ob])
            res[part] = s
        out['policies'][p] = res
    m0 = out['policies']['M0']
    feas = {p: (out['policies'][p]['selection']['n_ptv3'] <= CAP_PTV3 and out['policies'][p]['selection']['merge_s'] <= 3 * m0['selection']['merge_s']) for p in pols}
    elig = [p for p in pols if p != 'M0' and feas[p] and out['policies'][p]['selection']['nav_gated']['net'] >= m0['selection']['nav_gated']['net']]
    ranked = sorted(elig, key=lambda p: (-out['policies'][p]['selection']['osg'], SIMPLICITY.index(p)))
    out['feasible'] = feas; out['eligible'] = elig; out['ranking'] = ranked
    out['gate'] = []
    for p in ranked[:3]:
        c = out['policies'][p]['confirmation']
        g = dict(policy=p, conf_vs_M0=c['vs_M0'], nav_gated_conf=c['nav_gated']['net'], nav_gated_conf_M0=m0['confirmation']['nav_gated']['net'],
                 passes=bool(c['vs_M0'][0] >= 1.0 and c['nav_gated']['net'] >= m0['confirmation']['nav_gated']['net'] - 3))
        out['gate'].append(g)
        if g['passes']:
            break
    json.dump(out, open(A / 'runs/mh_eval_v1.json', 'w'), indent=1)
    print('common decisions %d; nav episodes %s' % (len(common), out['episodes']))
    for part in ('selection', 'confirmation'):
        print('\n== TA %s' % part)
        for p in pols:
            s = out['policies'][p][part]
            print('  %-6s n %4d OSG %.4f %s | took %3d r%3d b%2d | tgt-in %.3f corr %.3f | wrong: tgt-in %s corr %s | nav gated %3d (%d/%d) ungated %3d | ptv3 %6.0f prep %.2f enc %.2f merge %.3f %s' % (
                p, s['n_obs'], s['osg'], s.get('vs_M0', ''), s['took'], s['rescue'], s['brk'], s['tgt_in_obs'], s['corr_obs'],
                None if s['tgt_in_wrong'] is None else round(s['tgt_in_wrong'], 3), None if s['corr_wrong'] is None else round(s['corr_wrong'], 3),
                s['nav_gated']['net'], s['nav_gated']['rescued'], s['nav_gated']['broken'], s['nav_ungated']['net'], s['n_ptv3'], s['t_prep'], s['t_enc'], s['merge_s'], '' if feas[p] else 'INFEASIBLE'))
    print('\neligible', elig, '\nranking (selection OSG)', ranked, '\ngate', out['gate'])


if __name__ == '__main__':
    main()
