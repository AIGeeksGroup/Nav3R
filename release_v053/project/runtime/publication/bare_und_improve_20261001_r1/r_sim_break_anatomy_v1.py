"""R-sim diagnosis (train only, design evidence; no val): why does goal-aware retention (k0.9) lower the gated
navigation proxy on TA confirmation (breaks 2 -> 5)?  Re-simulates the gating-covered selection + confirmation episodes
with r_sim_retention_v1.Sim logic for 'none' and 'k0.9', recording for the best-q proposal of every decision: q, purity,
share of RETAINED points in the cluster, whether the target was observed at that decision (labels observed_so_far),
and the gate state (rule D / P_raw).  Then lists every episode whose gated first trigger differs between the variants
and classifies the k0.9 first triggers that break a bare success (retained-dominated vs current; target observed or not).
Writes runs/r_sim_break_anatomy_v1.json.  mtu3d env, one GPU.
"""
import collections, json, math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

U = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_und_improve_20261001_r1')
sys.path.insert(0, str(U))
import r_sim_retention_v1 as rs  # noqa: E402


def episode(sim, cfg, ident, decs, keep):
    pool = None; out = {}
    for d in decs:
        f = cfg['encoded'] / ('encoded_%s_%04d.npz' % (ident, d))
        if not f.exists():
            continue
        z = rs.load_cloud(str(f))
        if z is None:
            continue
        goal = str(z['goal_category']); gi = rs.GOAL_CATS.index(goal)
        with torch.no_grad():
            ft = torch.from_numpy(z['feat'])
            prob = torch.cat([F.softmax(sim.head(ft[i:i + 131072].to(sim.device).float()), -1)[:, gi].cpu() for i in range(0, len(ft), 131072)]).numpy()
        xyz = z['world_xyz'].astype(np.float32); tgt = z['is_target_instance'].astype(bool); feat = z['feat']
        cam = z['reference_pose_c2w_opengl'][:3, 3].astype(np.float32); floor_y = float(cam[1]) - 1.31
        ql = z['query_locs_mtu3d']; real = z['real_obj_mask'].astype(bool)
        cand_c = np.stack([ql[real][:, 0], ql[real][:, 2], ql[real][:, 1]], 1) if real.any() else np.zeros((0, 3), np.float32)
        cand_h = (np.stack([ql[real][:, 3], ql[real][:, 5], ql[real][:, 4]], 1) * 0.5 + 0.15) if real.any() else np.zeros((0, 3), np.float32)
        ck = rs.vkey(xyz); res = {}
        for v in ('none', 'k0.9'):
            if v == 'none' or pool is None:
                Ux, Up, Ut, Uf, Ur = xyz, prob, tgt, feat, np.zeros(len(xyz), bool)
            else:
                m = (np.linalg.norm(pool['xyz'] - cam, axis=1) <= rs.RANGE) & ~np.isin(pool['key'], ck)
                Ux = np.concatenate([xyz, pool['xyz'][m]]); Up = np.concatenate([prob, pool['p'][m]]); Ut = np.concatenate([tgt, pool['t'][m]]); Uf = np.concatenate([feat, pool['f'][m]])
                Ur = np.concatenate([np.zeros(len(xyz), bool), np.ones(int(m.sum()), bool)])
            ps = rs.proposals(Ux, Up, rs.TAU, rs.MINPTS); rows = []; feats = []; info = []
            for idx in ps:
                ctr = Ux[idx].mean(0); ext = Ux[idx].max(0) - Ux[idx].min(0)
                inside = np.all(np.abs(cand_c - ctr) <= cand_h, axis=1) if len(cand_c) else np.zeros(0, bool)
                q = np.quantile(Up[idx], [0.1, 0.5, 0.9])
                rows.append(dict(n=int(len(idx)), mean_p=float(Up[idx].mean()), max_p=float(Up[idx].max()), p_q10=float(q[0]), p_q50=float(q[1]), p_q90=float(q[2]),
                                 n_hi=int((Up[idx] > 0.9).sum()), extent=ext.tolist(), height_bottom=float(Ux[idx][:, 1].min() - floor_y), height_top=float(Ux[idx][:, 1].max() - floor_y),
                                 height_center=float(ctr[1] - floor_y), dist_cam_xz=float(np.hypot(ctr[0] - cam[0], ctr[2] - cam[2])), overlaps_candidate=bool(inside.any()),
                                 dist_nearest_candidate=(float(np.linalg.norm(cand_c - ctr, axis=1).min()) if len(cand_c) else None)))
                feats.append(Uf[idx].astype(np.float32).mean(0).astype(np.float16)); info.append((float(Ut[idx].mean()), float(Ur[idx].mean()), int(len(idx)), float(np.hypot(ctr[0] - cam[0], ctr[2] - cam[2]))))
            qv = sim.score(rows, feats, goal)
            if len(qv):
                j = int(np.argmax(qv)); res[v] = dict(q=float(qv[j]), purity=info[j][0], retained_share=info[j][1], n=info[j][2], dist=info[j][3])
            else:
                res[v] = None
        out[d] = res
        m = prob > keep
        new = dict(xyz=xyz[m], p=prob[m], t=tgt[m], f=feat[m], key=ck[m])
        pl = new if pool is None else {k: np.concatenate([pool[k], new[k]]) for k in new}
        rev = pl['key'][::-1]; _, first = np.unique(rev, return_index=True); kk = np.sort(len(rev) - 1 - first)
        pool = {k: a[kk] for k, a in pl.items()}
    return out


def main():
    sim = rs.Sim(torch.device('cuda')); cfg = rs.SETS['train']
    cal = json.load(open(rs.S / 'runs/verifier_ft_e2_purity30/calibration.json'))['mtu3d_platt']
    platt = lambda lg: 1.0 / (1.0 + math.exp(-(float(cal['a']) * lg + float(cal['b']))))
    ta = torch.load(U / 'runs/ta_heads_v1.pt', weights_only=False)['rows']
    gate = {k: (float(r['fused']['s_q_mlp_s42'].max()) >= rs.THETA_D, platt(float(r['raw'].max()))) for k, r in ta.items()}
    labels = {}
    for f in (rs.L / 'out').glob('*/labels_*.jsonl'):
        for l in open(f):
            x = json.loads(l); labels['%s:%d' % (x['identity'], int(x['decision_index']))] = x
    dec = {d['key']: d for d in json.load(open(cfg['analysis'] / 'r1_proposals.json'))['decision_rows']}
    eps = []
    be = collections.defaultdict(dict)
    for k, d in dec.items():
        be[d['identity']][d['decision']] = d
    for ident, dd in be.items():
        n = next(iter(dd.values()))['bare_n_decisions']; succ = next(iter(dd.values()))['bare_success']; part = next(iter(dd.values()))['partition']
        if n is None or succ is None or not all(i in dd for i in range(n)) or not all(dd[i]['key'] in gate for i in range(n)):
            continue
        eps.append((ident, n, succ, part))
    rows = []
    for ident, n, succ, part in eps:
        sim_out = episode(sim, cfg, ident, list(range(n)), 0.9)
        first = {}
        for v in ('none', 'k0.9'):
            for i in range(n):
                k = '%s:%d' % (ident, i); b = sim_out.get(i, {}).get(v)
                if b is None or b['q'] < rs.THETA or gate[k][0] or b['q'] <= gate[k][1]:
                    continue
                first[v] = dict(decision=i, observed=bool(labels.get(k, {}).get('observed_so_far')), **b); break
        rows.append(dict(identity=ident, partition=part, n=n, bare_success=succ, first=first))
    def outcome(r, v):
        f = r['first'].get(v)
        if f is None:
            return 'none'
        ok = f['purity'] >= 0.3
        if r['bare_success'] < 0.5:
            return 'rescued' if ok else 'fail_stays'
        return 'kept' if ok or f['decision'] >= r['n'] - 1 else 'broken'
    res = {}
    for part in ('selection', 'confirmation'):
        rr = [r for r in rows if r['partition'] == part]
        trans = collections.Counter((outcome(r, 'none'), outcome(r, 'k0.9')) for r in rr)
        brk = [r['first']['k0.9'] for r in rr if outcome(r, 'k0.9') == 'broken']
        res[part] = dict(n=len(rr), transitions={'%s->%s' % k: v for k, v in sorted(trans.items())},
                         k09_breaks=[dict(decision=b['decision'], observed=b['observed'], purity=round(b['purity'], 3), retained_share=round(b['retained_share'], 3), q=round(b['q'], 3), dist=round(b['dist'], 2)) for b in brk])
        print('== %s (%d episodes): none->k0.9 outcome transitions %s' % (part, len(rr), res[part]['transitions']))
        for b in res[part]['k09_breaks']:
            print('   k0.9 break: %s' % b)
    json.dump(dict(summary=res, rows=rows), open(U / 'runs/r_sim_break_anatomy_v1.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
