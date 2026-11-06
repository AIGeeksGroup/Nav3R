"""TA step 2 (PREREG_DIRECTIONS_ZH.md): train-side navigation-aligned understanding read-out for the three directions.
Decisions: S2 selection + confirmation decisions of the packed bare train600 caches (ta_heads_v1.pt, 2059), each joined
with its bare_train_semantic_labels row (support-point positives, observed_so_far; candidate counts verified equal).
Per decision and configuration (exactly the deployed P3 stack):
  identity choice  argmax of the head's fused logits over real candidates; rule D fires iff max fused >= theta_D(head)
  proposal side    best-q proposal of the memfix held-out r1 analysis (deployed geometry, ft_e2 point head), pool tau 0.5
                   or tau {0.5,0.7,0.9}, scored by a verifier variant; accepted iff q >= theta_q AND q > Platt(best raw
                   logit) AND NOT rule D
  correct          accepted ? GT goal-instance purity >= 0.5 : identity choice in the positive set   (E7 criterion)
OSG over observed decisions; increment = (idhead + P1) - idhead.
theta_D for non-deployed heads: original dec_override_calibration_v1 procedure on selection (grid = percentiles
{50,60,70,75,80,85,90,95} of the head's max fused logit; pick the max-coverage grid point with strict-positive precision
>= 90.0 % and no-goal false-object rate <= 3.0 %, compared at the 0.1 % display precision as the original choice was:
-54.21 has precision 0.8997 = '90.0 %').  The deployed head must reproduce -54.21 (sanity).  v2 of ta_eval_v1.py (v1 used
the unrounded comparison, failed its own sanity assertion and wrote nothing).
Navigation proxy: r1_train_verifier_v1 first-order episode policy (first decision whose top proposal >= theta; rescued -
broken), recomputed here for EVERY configuration on the same memfix held-out analysis with ONE fixed outcome label
(purity >= 0.3, the deployed verifier's definition; purity >= 0.5 reported as sensitivity), because the verifiers' own
verifier_results.json score outcomes with their own training labels and are not comparable across variants.
Selection (prereg): D1/D2 -> theta_q maximising the selection increment s.t. selection proxy >= deployed proxy (purity30
verifier, tau 0.5, theta 0.8); ties -> larger theta.  D3 -> head with the best selection idhead OSG.
Writes runs/ta_eval_v2.json.  mtu3d env, CPU.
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
L = P / 'bare_train_semantic_labels_20260920_r1'
F3 = P / 'bare_f3_input_fusion_20260919_r1'
AN = P / 'bare_abl_noptv3_20260929_r1/runs/r1_ptv3_memfix_heldout'
sys.path.insert(0, str(D))
from r1_train_verifier_v1 import hand_features, MLP  # noqa: E402

VERIFIERS = {'deployed_p30': S / 'runs/verifier_ft_e2_purity30', 'p50': U / 'runs/verifier_p50',
             'alltau_p30': U / 'runs/verifier_alltau_p30', 'alltau_p50': U / 'runs/verifier_alltau_p50'}
CONFIGS = [('deployed_p30', 'tau05'), ('p50', 'tau05'), ('alltau_p30', 'alltau'), ('alltau_p50', 'alltau'), ('deployed_p30', 'alltau')]
THETAS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
DEPLOYED = ('s_q_mlp_s42', -54.21, 'deployed_p30', 'tau05', 0.8)
PCTS = (50, 60, 70, 75, 80, 85, 90, 95)


def boot(pairs, n=10000, seed=20261001):
    by = collections.defaultdict(list)
    for s, v in pairs:
        by[s].append(v)
    keys = sorted(by); arrs = [np.asarray(by[k], float) for k in keys]
    est = float(np.concatenate(arrs).mean()); rng = np.random.default_rng(seed); out = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(keys), len(keys)); out[i] = np.concatenate([arrs[j] for j in pick]).mean()
    return [round(100 * est, 2), round(100 * float(np.percentile(out, 2.5)), 2), round(100 * float(np.percentile(out, 97.5)), 2)]


def calibrate_theta_d(rows, head, strict):
    """dec_override_calibration_v1 table on selection + the original choice rule."""
    recs = []
    for k, r in rows.items():
        if r['partition'] != 'selection':
            continue
        f = r['fused'][head]; a = int(np.argmax(f)); pos = set(int(i) for i in strict.get(k, []))
        recs.append((float(f.max()), int(r['real_idx'][a]) in pos, bool(pos)))
    vals = np.array([x[0] for x in recs]); table = []
    for q in PCTS:
        th = float(np.percentile(vals, q)); ov = [x for x in recs if x[0] >= th]
        table.append(dict(pct=q, theta=th, override_rate=len(ov) / len(recs), precision=float(np.mean([x[1] for x in ov])) if ov else None,
                          coverage=float(np.mean([x[0] >= th for x in recs if x[2]])), false_no_goal=float(np.mean([x[0] >= th for x in recs if not x[2]]))))
    # applied at the 0.1 % display precision exactly as in PREREG_DEC_OVERRIDE_ZH.md (the deployed -54.21 has precision 0.8997 -> '90.0%')
    ok = [t for t in table if t['precision'] is not None and round(100 * t['precision'], 1) >= 90.0 and round(100 * t['false_no_goal'], 1) <= 3.0]
    choice = max(ok, key=lambda t: t['coverage']) if ok else None
    return choice, table


def main():
    torch.set_num_threads(8)
    rows = torch.load(U / 'runs/ta_heads_v1.pt', weights_only=False)['rows']
    for r in rows.values():
        f = r['fused']
        f['ens_mlp'] = np.mean([f['s_q_mlp_s42'], f['s_q_mlp_s123'], f['s_q_mlp_s777']], axis=0)
        f['ens_lin'] = np.mean([f['s_q_lin_s42'], f['s_q_lin_s123'], f['s_q_lin_s777']], axis=0)
        f['raw'] = r['raw']
    strict = json.load(open(F3 / 'strict_labels/strict_positives.json'))
    labels = {}
    for f in (L / 'out').glob('*/labels_*.jsonl'):
        for l in open(f):
            x = json.loads(l); labels['%s:%d' % (x['identity'], int(x['decision_index']))] = x
    keys = [k for k, r in rows.items() if k in labels and len(labels[k]['candidates']) == len(r['real_idx'])]
    print('TA decisions with an aligned label row: %d of %d' % (len(keys), len(rows)), flush=True)
    heads = ['s_q_mlp_s42', 's_q_mlp_s123', 's_q_mlp_s777', 'ens_mlp', 's_q_lin_s42', 's_q_lin_s123', 's_q_lin_s777', 'ens_lin']
    theta_d = {'raw': float('inf')}; calib = {}
    for h in heads:
        c, table = calibrate_theta_d(rows, h, strict); calib[h] = dict(choice=c, table=table); theta_d[h] = c['theta'] if c else float('inf')
        print('theta_D %-13s %s' % (h, ('%.2f (pct %d, prec %.3f, cov %.3f, false %.3f)' % (c['theta'], c['pct'], c['precision'], c['coverage'], c['false_no_goal'])) if c else 'NONE satisfies -> rule D off'), flush=True)
    print('  s_q_mlp_s42 table:', [(t['pct'], round(t['theta'], 2), round(t['precision'], 4), round(t['false_no_goal'], 3)) for t in calib['s_q_mlp_s42']['table']], flush=True)
    assert abs(theta_d['s_q_mlp_s42'] - DEPLOYED[1]) < 0.01, ('deployed theta_D not reproduced', theta_d['s_q_mlp_s42'])
    # proposals of the memfix held-out analysis, scored by every verifier
    rows_all = [json.loads(l) for l in open(AN / 'proposal_rows.jsonl')]; feats_all = np.load(AN / 'cluster_feats.npz')['feat']
    assert len(rows_all) == len(feats_all)
    dec = {d['key']: d for d in json.load(open(AN / 'r1_proposals.json'))['decision_rows']}
    cal = json.load(open(S / 'runs/verifier_ft_e2_purity30/calibration.json'))['mtu3d_platt']
    platt = lambda lg: 1.0 / (1.0 + math.exp(-(float(cal['a']) * lg + float(cal['b']))))
    pur = lambda r: float(r['purity_target']) if r.get('purity_target') is not None else 0.0
    qs = {}
    for vname, vdir in VERIFIERS.items():
        v = torch.load(vdir / 'verifier_mlp_hand_ptv3.pt', map_location='cpu', weights_only=False)
        m = MLP(len(v['hand']), bool(v['use_pt'])); m.load_state_dict(v['state']); m.eval()
        Xh = (np.array([hand_features(r, dec[r['key']]['goal']) for r in rows_all], np.float32) - np.asarray(v['mu'], np.float32)) / np.asarray(v['sd'], np.float32)
        with torch.no_grad():
            qs[vname] = torch.sigmoid(m(torch.tensor(Xh), torch.tensor(feats_all.astype(np.float32)) if v['use_pt'] else None)).numpy()
    best = {}
    for vname, pool in set(CONFIGS):
        bb = {}
        for i, r in enumerate(rows_all):
            if pool == 'tau05' and abs(r['tau'] - 0.5) > 1e-9:
                continue
            q = float(qs[vname][i])
            if r['key'] not in bb or q > bb[r['key']][0]:
                bb[r['key']] = (q, pur(r))
        best[(vname, pool)] = bb

    def nav_proxy(vname, pool, theta, part, thr):
        by_ep = collections.defaultdict(dict)
        for k, d in dec.items():
            if d['partition'] == part:
                by_ep[d['identity']][d['decision']] = d
        o = dict(covered=0, rescued=0, broken=0, triggered=0)
        for ident, dd in by_ep.items():
            n = next(iter(dd.values()))['bare_n_decisions']; succ = next(iter(dd.values()))['bare_success']
            if n is None or succ is None or not all(i in dd for i in range(n)):
                continue
            o['covered'] += 1; first = None
            for i in range(n):
                b = best[(vname, pool)].get(dd[i]['key'])
                if b is not None and b[0] >= theta:
                    first = (i, b[1] >= thr); break
            if first is None:
                continue
            o['triggered'] += 1; o['rescued'] += int(succ < 0.5 and first[1]); o['broken'] += int(succ >= 0.5 and not first[1] and first[0] < n - 1)
        o['net'] = o['rescued'] - o['broken']; return o

    def evaluate(head, th_d, vname, pool, th_q, part):
        recs = []
        for k in keys:
            r = rows[k]
            if r['partition'] != part or not labels[k].get('observed_so_far'):
                continue
            pos = set(int(i) for i in labels[k]['positives']); f = r['fused'][head]; a = int(np.argmax(f))
            id_ok = int(r['real_idx'][a]) in pos; rule_d = float(f.max()) >= th_d
            b = best[(vname, pool)].get(k); took = b is not None and b[0] >= th_q and b[0] > platt(float(r['raw'].max())) and not rule_d
            recs.append(dict(key=k, scene=r['scene'], cat=r['category'], id_ok=id_ok, ok=(b[1] >= 0.5) if took else id_ok, took=took))
        return recs

    def summ(recs, ref=None):
        s = dict(n=len(recs), idhead=float(np.mean([x['id_ok'] for x in recs])), aligned=float(np.mean([x['ok'] for x in recs])), took=sum(x['took'] for x in recs),
                 rescue=sum(x['took'] and x['ok'] and not x['id_ok'] for x in recs), brk=sum(x['took'] and x['id_ok'] and not x['ok'] for x in recs))
        s['increment_pp'] = round(100 * (s['aligned'] - s['idhead']), 2)
        s['increment_ci'] = boot([(x['scene'], float(x['ok']) - float(x['id_ok'])) for x in recs])
        if ref is not None:
            rk = {x['key']: x for x in ref}; assert set(rk) == {x['key'] for x in recs}
            s['vs_deployed_increment'] = boot([(x['scene'], (float(x['ok']) - float(x['id_ok'])) - (float(rk[x['key']]['ok']) - float(rk[x['key']]['id_ok']))) for x in recs])
            s['vs_deployed_idhead'] = boot([(x['scene'], float(x['id_ok']) - float(rk[x['key']]['id_ok'])) for x in recs])
            s['vs_deployed_aligned'] = boot([(x['scene'], float(x['ok']) - float(rk[x['key']]['ok'])) for x in recs])
        return s

    out = dict(theta_d={h: (t if math.isfinite(t) else None) for h, t in theta_d.items()}, calib=calib, grid={}, choices={}, heads={})
    ref_recs = {p: evaluate(*DEPLOYED, p) for p in ('selection', 'confirmation')}
    out['deployed'] = {p: summ(ref_recs[p]) for p in ref_recs}
    nav_ref = {p: nav_proxy('deployed_p30', 'tau05', 0.8, p, 0.3) for p in ('selection', 'confirmation')}
    out['deployed']['nav_proxy_p30'] = nav_ref; out['deployed']['nav_proxy_p50'] = {p: nav_proxy('deployed_p30', 'tau05', 0.8, p, 0.5) for p in ('selection', 'confirmation')}
    # D1 / D2
    for vname, pool in CONFIGS:
        cfg = '%s|%s' % (vname, pool)
        for th in THETAS:
            out['grid']['%s|%.2f' % (cfg, th)] = dict(
                selection=summ(evaluate('s_q_mlp_s42', DEPLOYED[1], vname, pool, th, 'selection')),
                nav_sel_p30=nav_proxy(vname, pool, th, 'selection', 0.3)['net'], nav_sel_p50=nav_proxy(vname, pool, th, 'selection', 0.5)['net'])
        ok = [th for th in THETAS if out['grid']['%s|%.2f' % (cfg, th)]['nav_sel_p30'] >= nav_ref['selection']['net']]
        if not ok:
            out['choices'][cfg] = dict(theta_q=None, note='no theta keeps the selection navigation proxy >= deployed'); continue
        th_star = max(ok, key=lambda t: (out['grid']['%s|%.2f' % (cfg, t)]['selection']['increment_pp'], t))
        cr = evaluate('s_q_mlp_s42', DEPLOYED[1], vname, pool, th_star, 'confirmation')
        out['choices'][cfg] = dict(theta_q=th_star, selection=out['grid']['%s|%.2f' % (cfg, th_star)]['selection'], confirmation=summ(cr, ref_recs['confirmation']),
                                   nav_p30={p: nav_proxy(vname, pool, th_star, p, 0.3) for p in ('selection', 'confirmation')},
                                   nav_p50={p: nav_proxy(vname, pool, th_star, p, 0.5) for p in ('selection', 'confirmation')})
    # D3: identity heads inside the deployed proposal stack (purity30 verifier, tau 0.5, theta 0.8)
    for h in heads + ['raw']:
        thd = DEPLOYED[1] if h == 's_q_mlp_s42' else theta_d[h]
        out['heads'][h] = dict(theta_d=thd if math.isfinite(thd) else None, selection=summ(evaluate(h, thd, 'deployed_p30', 'tau05', 0.8, 'selection'), ref_recs['selection']),
                               confirmation=summ(evaluate(h, thd, 'deployed_p30', 'tau05', 0.8, 'confirmation'), ref_recs['confirmation']))
        cr = evaluate(h, thd, 'deployed_p30', 'tau05', 0.8, 'confirmation'); by = collections.defaultdict(list)
        for x in cr:
            by[x['cat']].append(x)
        out['heads'][h]['confirmation_by_cat'] = {c: dict(n=len(v), idhead=round(float(np.mean([x['id_ok'] for x in v])), 3), aligned=round(float(np.mean([x['ok'] for x in v])), 3)) for c, v in sorted(by.items())}
    best_head = max(heads, key=lambda h: (out['heads'][h]['selection']['idhead'], h == 's_q_mlp_s42'))
    out['choices']['D3_head'] = dict(head=best_head, **out['heads'][best_head])
    json.dump(out, open(U / 'runs/ta_eval_v2.json', 'w'), indent=1, default=float)

    print('\n== deployed: s_q_mlp_s42, theta_D -54.21, verifier purity30, tau 0.5, theta 0.8')
    for p in ('selection', 'confirmation'):
        x = out['deployed'][p]
        print('  %-12s n %4d idhead %.4f aligned %.4f increment %+.2f %s took %d rescue %d break %d | nav proxy p30 %s p50 %s' % (
            p, x['n'], x['idhead'], x['aligned'], x['increment_pp'], x['increment_ci'][1:], x['took'], x['rescue'], x['brk'], nav_ref[p]['net'], out['deployed']['nav_proxy_p50'][p]['net']))
    print('\n== D1/D2 grid (selection): increment pp / took / nav proxy p30 (p50)')
    for vname, pool in CONFIGS:
        cfg = '%s|%s' % (vname, pool)
        print('  %-24s' % cfg, ' '.join('%.2f:%+.2f/%d/%d(%d)' % (th, g['selection']['increment_pp'], g['selection']['took'], g['nav_sel_p30'], g['nav_sel_p50'])
                                       for th in THETAS for g in [out['grid']['%s|%.2f' % (cfg, th)]]))
    print('\n== D1/D2 choices -> confirmation (deployed nav proxy sel %d / conf %d)' % (nav_ref['selection']['net'], nav_ref['confirmation']['net']))
    for cfg, c in out['choices'].items():
        if cfg == 'D3_head':
            continue
        if c.get('theta_q') is None:
            print('  %-24s %s' % (cfg, c['note'])); continue
        cf = c['confirmation']
        print('  %-24s theta %.2f | sel inc %+.2f | conf inc %+.2f %s took %d r%d b%d | vs deployed inc %s | nav p30 sel %d conf %d (p50 %d / %d)' % (
            cfg, c['theta_q'], c['selection']['increment_pp'], cf['increment_pp'], cf['increment_ci'][1:], cf['took'], cf['rescue'], cf['brk'], cf['vs_deployed_increment'],
            c['nav_p30']['selection']['net'], c['nav_p30']['confirmation']['net'], c['nav_p50']['selection']['net'], c['nav_p50']['confirmation']['net']))
    print('\n== D3 heads (deployed proposal stack): theta_D | selection idhead | confirmation idhead, aligned, increment | conf vs deployed: idhead, aligned')
    for h, x in out['heads'].items():
        print('  %-13s %8s | sel %.4f | conf %.4f %.4f %+.2f | %s %s' % (h, ('%.2f' % x['theta_d']) if x['theta_d'] is not None else 'off', x['selection']['idhead'],
                                                                      x['confirmation']['idhead'], x['confirmation']['aligned'], x['confirmation']['increment_pp'],
                                                                      x['confirmation']['vs_deployed_idhead'], x['confirmation']['vs_deployed_aligned']))
    print('  D3 choice (best selection idhead):', best_head)
    print('  by category (confirmation):')
    for h in ('raw', 's_q_mlp_s42', best_head):
        print('   ', h, json.dumps(out['heads'][h]['confirmation_by_cat']))


if __name__ == '__main__':
    main()
