"""R-sim (PREREG_RETENTION_SIM_ZH.md): offline simulation of goal-aware memory retention on the existing captures.
Per episode, decisions in order.  Current cloud = the encoded PTv3 input of the decision (deployed LRU memory).  Retained
pool (variant k<tau_keep>): points of EARLIER decisions' PTv3 inputs with p_goal > tau_keep (0.03 m voxel de-dup, newest
wins), with their own p_goal / PTv3 feature / GT target flag.  Union at t = current + retained points within 12 m of the
camera whose voxel is not occupied by a current point.  Then exactly the deployed P1: tau-0.5 voxel components (>= 30
points, r1_proposal_analysis_v1.proposals), r1 hand features, cluster feature = mean PTv3 feature, deployed purity30
verifier q; the aligned read-out / navigation proxies use the deployed theta 0.8, Platt(best raw logit) and rule D.
Variant 'none' (no retention) must reproduce the r1 analysis best-q per decision (sanity).  Note: a variant 'all'
(retain every earlier point) is identical to k0.5 here, because only points with p_goal > 0.5 can join a tau-0.5
cluster and retained points keep their original p_goal -> it is not run separately.
Phases: --phase train  -> TA read-out + navigation proxies for none/k0.5/k0.7/k0.9, selection rule, writes the choice;
        --phase val    -> val-36 / E7X / pooled aligned read-out of 'none' (sanity vs e7_aligned_v1) and the CHOSEN
                          variant only (single val look).
Writes runs/r_sim_train_v1.json / runs/r_sim_val_v1.json.  mtu3d env, one GPU (point head).
"""
import argparse, collections, json, math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'
U = P / 'bare_und_improve_20261001_r1'
D = P / 'bare_r2_pointwise_semantics_20260920_r1'
S = P / 'bare_s1_pointsem_finetune_20260921_r1'
T = P / 'bare_paper_metrics_20260929_r1'
L = P / 'bare_train_semantic_labels_20260920_r1'
sys.path.insert(0, str(D))
from r2_train_pointsem_v2 import Head, load_cloud  # noqa: E402
from r1_train_verifier_v1 import hand_features, MLP  # noqa: E402
from r1_proposal_analysis_v1 import proposals  # noqa: E402

GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']
TAU = 0.5; MINPTS = 30; VOX = 0.03; RANGE = 12.0; THETA = 0.8; THETA_D = -54.21
KEEPS = {'k0.5': 0.5, 'k0.7': 0.7, 'k0.9': 0.9}
SETS = {'train': dict(encoded=P / 'bare_memfix_capture_train600_20260921_r1/encoded_ft_e2', analysis=P / 'bare_abl_noptv3_20260929_r1/runs/r1_ptv3_memfix_heldout'),
        'val36': dict(encoded=P / 'bare_memfix_capture_val36_20260921_r1/encoded_ft_e2', analysis=P / 'bare_memfix_capture_val36_20260921_r1/runs_r1'),
        'e7x': dict(encoded=T / 'e7x_readout/encoded_lru_e7x', analysis=T / 'e7x_readout/r1_lru_e7x')}
OFF = 1 << 19


def vkey(xyz):
    v = np.floor(xyz / VOX).astype(np.int64) + OFF
    return (v[:, 0] << 40) | (v[:, 1] << 20) | v[:, 2]


def boot(pairs, n=10000, seed=20261001):
    by = collections.defaultdict(list)
    for s, v in pairs:
        by[s].append(v)
    keys = sorted(by); arrs = [np.asarray(by[k], float) for k in keys]
    est = float(np.concatenate(arrs).mean()); rng = np.random.default_rng(seed); out = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(keys), len(keys)); out[i] = np.concatenate([arrs[j] for j in pick]).mean()
    return [round(100 * est, 2), round(100 * float(np.percentile(out, 2.5)), 2), round(100 * float(np.percentile(out, 97.5)), 2)]


class Sim:
    def __init__(self, device):
        self.device = device
        self.head = Head().to(device); self.head.load_state_dict(torch.load(S / 'runs/s1_ft_e2/best_pointsem.pt', map_location='cpu', weights_only=False)['state']); self.head.eval()
        v = torch.load(S / 'runs/verifier_ft_e2_purity30/verifier_mlp_hand_ptv3.pt', map_location='cpu', weights_only=False)
        self.vm = MLP(len(v['hand']), bool(v['use_pt'])); self.vm.load_state_dict(v['state']); self.vm.eval(); self.mu = np.asarray(v['mu'], np.float32); self.sd = np.asarray(v['sd'], np.float32)

    def score(self, rows, feats, goal):
        if not rows:
            return np.zeros(0, np.float32)
        Xh = (np.array([hand_features(r, goal) for r in rows], np.float32) - self.mu) / self.sd
        with torch.no_grad():
            return torch.sigmoid(self.vm(torch.tensor(Xh), torch.tensor(np.stack(feats).astype(np.float32)))).numpy()

    def episode(self, cfg, ident, decs, variants):
        """returns {decision: {variant: (best_q, best_purity, n_props, n_retained_used)}}"""
        pools = {v: None for v in variants if v != 'none'}; out = {}
        for d in decs:
            f = cfg['encoded'] / ('encoded_%s_%04d.npz' % (ident, d))
            if not f.exists():
                continue
            z = load_cloud(str(f))
            if z is None:
                continue
            goal = str(z['goal_category']); gi = GOAL_CATS.index(goal)
            with torch.no_grad():
                feat_t = torch.from_numpy(z['feat'])
                prob = torch.cat([F.softmax(self.head(feat_t[i:i + 131072].to(self.device).float()), -1)[:, gi].cpu() for i in range(0, len(feat_t), 131072)]).numpy()
            xyz = z['world_xyz'].astype(np.float32); tgt = z['is_target_instance'].astype(bool); feat = z['feat']
            cam = z['reference_pose_c2w_opengl'][:3, 3].astype(np.float32); floor_y = float(cam[1]) - 1.31
            ql = z['query_locs_mtu3d']; real = z['real_obj_mask'].astype(bool)
            cand_c = np.stack([ql[real][:, 0], ql[real][:, 2], ql[real][:, 1]], 1) if real.any() else np.zeros((0, 3), np.float32)
            cand_h = (np.stack([ql[real][:, 3], ql[real][:, 5], ql[real][:, 4]], 1) * 0.5 + 0.15) if real.any() else np.zeros((0, 3), np.float32)
            cur_keys = vkey(xyz); res = {}
            for v in variants:
                if v == 'none' or pools[v] is None:
                    U_xyz, U_p, U_t, U_f, n_ret = xyz, prob, tgt, feat, 0
                else:
                    pl = pools[v]; m = (np.linalg.norm(pl['xyz'] - cam, axis=1) <= RANGE) & ~np.isin(pl['key'], cur_keys)
                    n_ret = int(m.sum())
                    U_xyz = np.concatenate([xyz, pl['xyz'][m]]); U_p = np.concatenate([prob, pl['p'][m]]); U_t = np.concatenate([tgt, pl['t'][m]]); U_f = np.concatenate([feat, pl['f'][m]])
                ps = proposals(U_xyz, U_p, TAU, MINPTS); rows = []; feats = []; purs = []
                for idx in ps:
                    ctr = U_xyz[idx].mean(0); ext = U_xyz[idx].max(0) - U_xyz[idx].min(0)
                    inside = np.all(np.abs(cand_c - ctr) <= cand_h, axis=1) if len(cand_c) else np.zeros(0, bool)
                    q = np.quantile(U_p[idx], [0.1, 0.5, 0.9])
                    rows.append(dict(n=int(len(idx)), mean_p=float(U_p[idx].mean()), max_p=float(U_p[idx].max()), p_q10=float(q[0]), p_q50=float(q[1]), p_q90=float(q[2]),
                                     n_hi=int((U_p[idx] > 0.9).sum()), extent=ext.tolist(), height_bottom=float(U_xyz[idx][:, 1].min() - floor_y), height_top=float(U_xyz[idx][:, 1].max() - floor_y),
                                     height_center=float(ctr[1] - floor_y), dist_cam_xz=float(np.hypot(ctr[0] - cam[0], ctr[2] - cam[2])), overlaps_candidate=bool(inside.any()),
                                     dist_nearest_candidate=(float(np.linalg.norm(cand_c - ctr, axis=1).min()) if len(cand_c) else None)))
                    feats.append(U_f[idx].astype(np.float32).mean(0).astype(np.float16)); purs.append(float(U_t[idx].mean()))
                qv = self.score(rows, feats, goal)
                if len(qv):
                    j = int(np.argmax(qv)); res[v] = (float(qv[j]), purs[j], len(rows), n_ret)
                else:
                    res[v] = (None, None, 0, n_ret)
            out[d] = res
            for v in pools:   # update the retained pools with this decision's goal-like points (newest wins)
                m = prob > KEEPS[v]
                new = dict(xyz=xyz[m], p=prob[m], t=tgt[m], f=feat[m], key=cur_keys[m])
                if pools[v] is None:
                    pl = new
                else:
                    pl = {k: np.concatenate([pools[v][k], new[k]]) for k in new}
                rev = pl['key'][::-1]; _, first = np.unique(rev, return_index=True); keep = np.sort(len(rev) - 1 - first)
                pools[v] = {k: a[keep] for k, a in pl.items()}
        return out


def run_set(sim, name, variants):
    cfg = SETS[name]
    dec = {d['key']: d for d in json.load(open(cfg['analysis'] / 'r1_proposals.json'))['decision_rows']}
    by_ep = collections.defaultdict(list)
    for d in dec.values():
        by_ep[d['identity']].append(int(d['decision']))
    best = {}
    for i, (ident, ds) in enumerate(sorted(by_ep.items())):
        for d, res in sim.episode(cfg, ident, sorted(ds), variants).items():
            best['%s:%d' % (ident, d)] = res
        if (i + 1) % 50 == 0:
            print('  %s: %d / %d episodes' % (name, i + 1, len(by_ep)), flush=True)
    # sanity: 'none' must reproduce the analysis best-q (deployed verifier, tau 0.5 rows)
    rows_all = [json.loads(l) for l in open(cfg['analysis'] / 'proposal_rows.jsonl')]; feats_all = np.load(cfg['analysis'] / 'cluster_feats.npz')['feat']
    sel = [i for i, r in enumerate(rows_all) if abs(r['tau'] - TAU) < 1e-9 and r['key'] in dec]
    Xh =(np.array([hand_features(rows_all[i], dec[rows_all[i]['key']]['goal']) for i in sel], np.float32) - sim.mu) / sim.sd
    with torch.no_grad():
        qa = torch.sigmoid(sim.vm(torch.tensor(Xh), torch.tensor(feats_all[sel].astype(np.float32)))).numpy()
    ab = {}
    for j, i in enumerate(sel):
        k = rows_all[i]['key']
        if k not in ab or qa[j] > ab[k]:
            ab[k] = float(qa[j])
    mism = sum(1 for k, r in best.items() if (r['none'][0] is None) != (k not in ab) or (r['none'][0] is not None and abs(r['none'][0] - ab[k]) > 1e-3))
    print('  %s: decisions simulated %d; none-vs-analysis best-q mismatches %d' % (name, len(best), mism), flush=True)
    return best, dec, mism


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--phase', required=True, choices=['train', 'val']); a = ap.parse_args()
    sim = Sim(torch.device('cuda'))
    cal = json.load(open(S / 'runs/verifier_ft_e2_purity30/calibration.json'))['mtu3d_platt']
    platt = lambda lg: 1.0 / (1.0 + math.exp(-(float(cal['a']) * lg + float(cal['b']))))
    if a.phase == 'train':
        variants = ['none'] + list(KEEPS)
        best, dec, mism = run_set(sim, 'train', variants)
        ta = torch.load(U / 'runs/ta_heads_v1.pt', weights_only=False)['rows']
        labels = {}
        for f in (L / 'out').glob('*/labels_*.jsonl'):
            for l in open(f):
                x = json.loads(l); labels['%s:%d' % (x['identity'], int(x['decision_index']))] = x
        gate = {k: (float(r['fused']['s_q_mlp_s42'].max()) >= THETA_D, platt(float(r['raw'].max()))) for k, r in ta.items()}
        recs = {p: [] for p in ('selection', 'confirmation')}
        for k, r in ta.items():
            lab = labels[k]
            if not lab.get('observed_so_far') or k not in best:
                continue
            pos = set(int(i) for i in lab['positives']); f = r['fused']['s_q_mlp_s42']; id_ok = int(r['real_idx'][int(np.argmax(f))]) in pos
            x = dict(key=k, scene=r['scene'], id_ok=id_ok)
            for v in variants:
                q, pur, npr, nret = best[k][v]; took = q is not None and q >= THETA and q > gate[k][1] and not gate[k][0]
                x[v] = dict(took=took, ok=(pur >= 0.5) if took else id_ok, nret=nret, nprops=npr)
            recs[r['partition']].append(x)
        # navigation proxies on the episodes with full gating info (as ta_navproxy_gated_v1)
        eps = {}
        for part in ('selection', 'confirmation'):
            be = collections.defaultdict(dict)
            for k, d in dec.items():
                if d['partition'] == part:
                    be[d['identity']][d['decision']] = d
            eps[part] = []
            for ident, dd in be.items():
                n = next(iter(dd.values()))['bare_n_decisions']; succ = next(iter(dd.values()))['bare_success']
                if n is None or succ is None or not all(i in dd for i in range(n)) or not all(dd[i]['key'] in gate and dd[i]['key'] in best for i in range(n)):
                    continue
                eps[part].append(([dd[i]['key'] for i in range(n)], succ))

        def proxy(v, part, gated, thr=0.3):
            o = dict(covered=0, rescued=0, broken=0)
            for keys, succ in eps[part]:
                o['covered'] += 1; first = None
                for i, k in enumerate(keys):
                    q, pur = best[k][v][0], best[k][v][1]
                    if q is None or q < THETA or (gated and (gate[k][0] or q <= gate[k][1])):
                        continue
                    first = (i, pur >= thr); break
                if first is None:
                    continue
                o['rescued'] += int(succ < 0.5 and first[1]); o['broken'] += int(succ >= 0.5 and not first[1] and first[0] < len(keys) - 1)
            o['net'] = o['rescued'] - o['broken']; return o
        out = dict(sanity_mismatch=mism, parts={})
        for part, rr in recs.items():
            s = dict(n=len(rr), idhead=float(np.mean([x['id_ok'] for x in rr])))
            for v in variants:
                s[v] = dict(aligned=float(np.mean([x[v]['ok'] for x in rr])), took=sum(x[v]['took'] for x in rr), rescue=sum(x[v]['took'] and x[v]['ok'] and not x['id_ok'] for x in rr),
                            brk=sum(x[v]['took'] and x['id_ok'] and not x[v]['ok'] for x in rr), increment=boot([(x['scene'], float(x[v]['ok']) - float(x['id_ok'])) for x in rr]),
                            median_retained=float(np.median([x[v]['nret'] for x in rr])), mean_props=float(np.mean([x[v]['nprops'] for x in rr])),
                            nav_gated=proxy(v, part, True), nav_ungated=proxy(v, part, False), nav_gated_p50=proxy(v, part, True, 0.5))
                if v != 'none':
                    s[v]['vs_none'] = boot([(x['scene'], float(x[v]['ok']) - float(x['none']['ok'])) for x in rr])
            out['parts'][part] = s
        sel = out['parts']['selection']; ok = [v for v in KEEPS if sel[v]['nav_gated']['net'] >= sel['none']['nav_gated']['net']]
        choice = max(ok, key=lambda v: (sel[v]['aligned'], KEEPS[v])) if ok else None
        out['choice'] = choice
        json.dump(out, open(U / 'runs/r_sim_train_v1.json', 'w'), indent=1)
        for part, s in out['parts'].items():
            print('\n== TA %s (n %d observed): idhead %.4f' % (part, s['n'], s['idhead']))
            for v in variants:
                z = s[v]
                print('  %-5s aligned %.4f inc %s took %d r%d b%d | retained median %.0f, props/decision %.2f | nav gated %d (%d/%d) ungated %d gated-p50 %d %s' % (
                    v, z['aligned'], z['increment'], z['took'], z['rescue'], z['brk'], z['median_retained'], z['mean_props'], z['nav_gated']['net'], z['nav_gated']['rescued'], z['nav_gated']['broken'],
                    z['nav_ungated']['net'], z['nav_gated_p50']['net'], ('| vs none %s' % z['vs_none']) if 'vs_none' in z else ''))
        print('\nCHOICE (selection rule):', choice)
    else:
        tr = json.load(open(U / 'runs/r_sim_train_v1.json')); choice = tr['choice']; assert choice, 'no variant chosen on train'
        variants = ['none', choice]
        al = json.load(open(T / 'e7x_readout/e7_aligned_v1.json'))['rows']; dg = json.load(open(T / 'e7x_readout/e7x_diag_v1.json'))['rows']
        recs = {}; out = dict(choice=choice, sets={})
        for name in ('val36', 'e7x'):
            best, dec, mism = run_set(sim, name, variants); pr = {r['key']: r for r in dg[name]}; rr = []; rep = 0
            for r in al[name]:
                if not r['observed'] or r['key'] not in best:
                    continue
                x = dict(key=r['key'], scene=r['scene'], id_ok=bool(r['idhead']))
                for v in variants:
                    q, pur, npr, nret = best[r['key']][v]; took = q is not None and q >= THETA and q > float(pr[r['key']]['p_raw']) and not r['rule_d']
                    x[v] = dict(took=took, ok=(pur >= 0.5) if took else x['id_ok'], nret=nret)
                rep += int(x['none']['ok'] != bool(r['idhead_P1'])); rr.append(x)
            recs[name] = rr; out['sets'][name] = dict(sanity_mismatch_vs_analysis=mism, none_vs_e7_aligned_v1=rep, n_obs=len(rr), n_aligned_rows=sum(1 for r in al[name] if r['observed']))
        recs['pooled'] = recs['val36'] + recs['e7x']
        for name, rr in recs.items():
            s = out['sets'].setdefault(name, dict(n_obs=len(rr))); s['idhead'] = float(np.mean([x['id_ok'] for x in rr]))
            for v in variants:
                s[v] = dict(aligned=float(np.mean([x[v]['ok'] for x in rr])), took=sum(x[v]['took'] for x in rr), rescue=sum(x[v]['took'] and x[v]['ok'] and not x['id_ok'] for x in rr),
                            brk=sum(x[v]['took'] and x['id_ok'] and not x[v]['ok'] for x in rr), increment=boot([(x['scene'], float(x[v]['ok']) - float(x['id_ok'])) for x in rr]))
            s['vs_none'] = boot([(x['scene'], float(x[choice]['ok']) - float(x['none']['ok'])) for x in rr])
            print('\n== %s (n %d observed): idhead %.4f %s' % (name, len(rr), s['idhead'], {k: v for k, v in s.items() if k in ('sanity_mismatch_vs_analysis', 'none_vs_e7_aligned_v1', 'n_aligned_rows')}))
            for v in variants:
                z = s[v]; print('  %-5s aligned %.4f inc %s took %d r%d b%d' % (v, z['aligned'], z['increment'], z['took'], z['rescue'], z['brk']))
            print('  %s vs none: %s' % (choice, s['vs_none']))
        json.dump(out, open(U / 'runs/r_sim_val_v1.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
