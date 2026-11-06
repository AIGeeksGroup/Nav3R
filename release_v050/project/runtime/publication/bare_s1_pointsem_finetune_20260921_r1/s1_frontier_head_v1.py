"""Offline test: does the reconstructed point cloud (fine-tuned Sonata features + point semantic head) carry information
about WHICH FRONTIER leads to the goal?  (analysis / feasibility only; no closed loop)

pool : for every frontier decision of the exploration anatomy, pool per-point features around each frontier candidate
       (agent frame; radius r1 / r2 in xz), global mean, point-head goal-class mass, MTU3D's own ground logit, geometry
       scalars; label = geodesic distance frontier -> nearest goal viewpoint (from s1_exploration_anatomy_v1).
train: MLP regression of log1p(distance) on training scenes, checkpoint on selection, report on confirmation:
       within-decision ranking (top-1 accuracy, regret of the head's choice vs MTU3D's choice vs random vs oracle),
       ablations (scalars+MTU3D logit only / + semantic mass / + pooled features).
mtu3d env.  Usage: pool --anatomy FILE --encoded DIR --records-glob G --pointsem PT --out DIR ;  train --pooled DIR --out DIR
"""
import argparse, glob, json, os, sys, time, collections
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
sys.path.insert(0, str(R / 'publication/bare_r2_pointwise_semantics_20260920_r1'))
GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']
D = 1088


def world_to_agent(world, pose):
    cam = (world - pose[:3, 3]) @ pose[:3, :3]
    return np.stack([cam[:, 0], -cam[:, 2], cam[:, 1]], axis=1).astype(np.float32)


_W = {}


def _init_worker(pointsem):
    from r2_train_pointsem_v2 import Head
    os.sched_setaffinity(0, set(range(os.cpu_count())))  # forked workers inherit a BLAS-pinned affinity (cpu 0) otherwise
    torch.set_num_threads(1); torch.set_flush_denormal(True)  # fp16-derived features contain subnormals; single thread keeps FTZ/DAZ effective
    head = Head(); head.load_state_dict(torch.load(pointsem, map_location='cpu', weights_only=False)['state']); head.eval(); _W['head'] = head


def _one(job):
    """one frontier decision -> per-frontier pooled features (CPU).  Pooling is a mask-matrix GEMM so no N x 1088 temporaries are allocated."""
    f, d, gi, lg, r1, r2 = job
    z = np.load(f); F = torch.from_numpy(z['feat']).float(); A = z['agent_coord'].astype(np.float32); pose = z['reference_pose_c2w_opengl'].astype(np.float32)
    with torch.no_grad():
        p = torch.softmax(_W['head'](F), -1); pg = p[:, gi] if gi is not None else torch.zeros(len(F)); gmean = F.mean(0).numpy()
    pg_sum = float(pg.sum()); pg_cnt = float((pg >= 0.5).sum())
    locs = world_to_agent(np.asarray(d['frontier_locs_world'], np.float32), pose)
    keep = [j for j, dist in enumerate(d['frontier_dists']) if dist is not None]
    if not keep: return []
    M = np.zeros((2 * len(keep), len(A)), np.float32)
    for r, j in enumerate(keep):
        q = locs[j]; dxz = np.hypot(A[:, 0] - q[0], A[:, 2] - q[2]); M[2 * r, dxz <= r1] = 1.0; M[2 * r + 1, dxz <= r2] = 1.0
    Mt = torch.from_numpy(M)
    with torch.no_grad():
        cnt = Mt.sum(1); means = (Mt @ F) / cnt.clamp(min=1.0).unsqueeze(1); pgs = Mt @ pg; c05 = Mt @ (pg >= 0.5).float()
    means = means.numpy(); cnt = cnt.numpy(); pgs = pgs.numpy(); c05 = c05.numpy(); out = []
    for r, j in enumerate(keep):
        gidx = d['frontier_global_idx'][j]; dist = d['frontier_dists'][j]; q = locs[j]
        sc = [float(np.hypot(q[0], q[2])), float(q[0]), float(q[2]), float(q[1]), np.log1p(float(cnt[2 * r])), np.log1p(float(cnt[2 * r + 1])), float(pgs[2 * r]), float(pgs[2 * r + 1]), float(c05[2 * r + 1]), pg_sum, pg_cnt,
              float(lg[gidx]) if (lg is not None and gidx < len(lg)) else 0.0, float(len(d['frontier_dists']))]
        out.append((j, gidx, float(dist), means[2 * r].astype(np.float16), means[2 * r + 1].astype(np.float16), gmean.astype(np.float16), np.asarray(sc, np.float32)))
    return out


def pool(a):
    from multiprocessing import Pool
    an = json.load(open(a.anatomy)); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logits = {}
    for f in sorted(glob.glob(a.records_glob)):
        for line in open(f):
            r = json.loads(line)
            for t in (r.get('decision_trace') or []):
                det = t.get('details') or {}; cp = det.get('global_cloud_capture_path')
                if cp: logits[os.path.basename(cp)[:-4]] = det.get('ground_logits')
    jobs = []; ctx = []
    for ep in an['episodes']:
        gi = GOAL_CATS.index(ep['goal']) if ep['goal'] in GOAL_CATS else None
        for d in ep['decisions']:
            if d['is_object'] or not d.get('frontier_dists') or not d.get('capture_path'): continue
            name = os.path.basename(d['capture_path'])[:-4]; f = Path(a.encoded) / f'encoded_{name}.npz'
            if not f.exists(): continue
            jobs.append((str(f), d, gi, logits.get(name), a.r1, a.r2)); ctx.append((ep, d, name))
    print('jobs', len(jobs), flush=True)
    feats1, feats2, featg, scal, meta = [], [], [], [], []; t0 = time.time()
    with Pool(a.procs, initializer=_init_worker, initargs=(a.pointsem,)) as P:
        for k, res in enumerate(P.imap(_one, jobs, chunksize=2)):
            ep, d, name = ctx[k]
            for j, gidx, dist, f1, f2, fg, sc in res:
                feats1.append(f1); feats2.append(f2); featg.append(fg); scal.append(sc)
                meta.append(dict(identity=ep['identity'], decision=name, partition=ep['partition'], goal=ep['goal'], cat=ep['cat'], bare_success=ep['bare_success'], frontier=j, global_idx=gidx, dist=dist, chosen=bool(d.get('chosen_global_idx') == gidx), d_best=d['d_best'], d_chosen=d.get('d_chosen'), d_agent=d.get('d_agent')))
            if (k + 1) % 250 == 0: print(json.dumps(dict(decisions=k + 1, frontiers=len(meta), t=round(time.time() - t0))), flush=True)
    np.savez(out / 'pooled.npz', f1=np.stack(feats1), f2=np.stack(feats2), fg=np.stack(featg), scal=np.stack(scal))
    json.dump(meta, open(out / 'meta.json', 'w')); print('pooled', len(meta), 'frontiers from', len(jobs), 'decisions', flush=True)


class Net(nn.Module):
    def __init__(self, n_scal, use_pt, use_sem, h=256):
        super().__init__(); self.use_pt = use_pt; self.use_sem = use_sem
        self.pt = nn.Sequential(nn.LayerNorm(3 * D), nn.Linear(3 * D, 128), nn.GELU()) if use_pt else None
        d = (n_scal if use_sem else n_scal - 5) + 6 + (128 if use_pt else 0)  # scalars: 0-5 geometry/counts, 6-10 semantic mass, 11 MTU3D logit, 12 n_frontiers
        self.net = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(0.2), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.2), nn.Linear(h, 1))

    def forward(self, xs, xg, xp):
        parts = [xs if self.use_sem else torch.cat([xs[:, :6], xs[:, 11:]], -1), xg]
        if self.use_pt: parts.append(self.pt(xp))
        return self.net(torch.cat(parts, -1)).squeeze(-1)


def rank_eval(pred, meta, idx):
    """within-decision ranking on the frontiers listed in idx: top-1 accuracy, regret of argmin(pred) vs MTU3D vs random vs oracle (0)."""
    by = collections.defaultdict(list)
    for i in idx: by[meta[i]['decision']].append(i)
    top1 = []; reg_head = []; reg_mtu = []; reg_rand = []; reg_head_cat = collections.defaultdict(list); reg_mtu_cat = collections.defaultdict(list); n_multi = 0
    rng = np.random.default_rng(0)
    for k, ii in by.items():
        if len(ii) < 2: continue
        n_multi += 1; dists = np.array([meta[i]['dist'] for i in ii]); best = dists.min(); hi = ii[int(np.argmin([pred[i] for i in ii]))]
        top1.append(float(meta[hi]['dist'] <= best + 1e-6)); reg_head.append(meta[hi]['dist'] - best)
        ch = [i for i in ii if meta[i]['chosen']]
        if ch: reg_mtu.append(meta[ch[0]]['dist'] - best); reg_mtu_cat[meta[ch[0]]['cat']].append(meta[ch[0]]['dist'] - best)
        reg_rand.append(float(dists[rng.integers(len(ii))] - best)); reg_head_cat[meta[hi]['cat']].append(meta[hi]['dist'] - best)
    return dict(n_decisions=n_multi, top1=float(np.mean(top1)) if top1 else None, regret_head=float(np.mean(reg_head)) if reg_head else None, regret_mtu3d=float(np.mean(reg_mtu)) if reg_mtu else None, regret_random=float(np.mean(reg_rand)) if reg_rand else None,
                regret_head_median=float(np.median(reg_head)) if reg_head else None, regret_mtu3d_median=float(np.median(reg_mtu)) if reg_mtu else None,
                by_cat={c: dict(n=len(v), regret_head=float(np.mean(v)), regret_mtu3d=float(np.mean(reg_mtu_cat[c])) if reg_mtu_cat[c] else None) for c, v in reg_head_cat.items()})


def train(a):
    z = np.load(Path(a.pooled) / 'pooled.npz'); meta = json.load(open(Path(a.pooled) / 'meta.json'))
    f1, f2, fg = z['f1'].astype(np.float32), z['f2'].astype(np.float32), z['fg'].astype(np.float32)
    Xp = np.concatenate([f1 - fg, f2 - fg, fg], 1) if a.relative else np.concatenate([f1, f2, fg], 1); Xs = z['scal'].astype(np.float32); y = np.log1p(np.array([m['dist'] for m in meta], np.float32))
    Xg = np.array([[1.0 if m['goal'] == c else 0.0 for c in GOAL_CATS] for m in meta], np.float32)
    part = np.array([m['partition'] for m in meta]); tr = np.where(part == 'training')[0]; se = np.where(part == 'selection')[0]; co = np.where(part == 'confirmation')[0]
    mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-6; Xs = (Xs - mu) / sd
    # decision groups (for the listwise objective and the ranking read-out)
    groups = collections.defaultdict(list)
    for i, m in enumerate(meta): groups[m['decision']].append(i)
    def group_list(idx):
        s_ = set(idx.tolist()); return [g for g in groups.values() if len(g) >= 2 and g[0] in s_]
    tr_groups = group_list(tr)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); res = dict(args=vars(a), n=dict(training=len(tr), selection=len(se), confirmation=len(co)), models={})
    T = lambda x: torch.tensor(x, device=device)
    Xs_t, Xg_t, Xp_t, y_t = T(Xs), T(Xg), T(Xp), T(y)

    def listwise_loss(m, gs):
        """cross-entropy of the true-best frontier under softmax(-pred) within each decision (padded batch)."""
        L = max(len(g) for g in gs); idx = torch.full((len(gs), L), -1, dtype=torch.long)
        for r, g in enumerate(gs): idx[r, :len(g)] = torch.tensor(g)
        idx = idx.to(device); mask = idx >= 0; flat = idx.clamp(min=0).reshape(-1)
        pred = m(Xs_t[flat], Xg_t[flat], Xp_t[flat]).reshape(len(gs), L); logits = (-pred).masked_fill(~mask, -1e9)
        yy = y_t[flat].reshape(len(gs), L).masked_fill(~mask, 1e9); target = yy.argmin(1)
        return nn.functional.cross_entropy(logits, target)

    for name, use_pt, use_sem in (('scalars_mtu3d', False, False), ('scalars_sem', False, True), ('scalars_sem_pt', True, True)):
        best = (-1e9, None)
        for seed in (42, 123, 777):
            torch.manual_seed(seed); m = Net(Xs.shape[1], use_pt, use_sem).to(device); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
            for ep in range(a.epochs):
                m.train(); rng = np.random.default_rng(seed * 1000 + ep)
                if a.listwise:
                    order = rng.permutation(len(tr_groups))
                    for b in range(0, len(order), 64):
                        gs = [tr_groups[i] for i in order[b:b + 64]]; loss = listwise_loss(m, gs); opt.zero_grad(); loss.backward(); opt.step()
                else:
                    perm = rng.permutation(tr)
                    for b in range(0, len(perm), 512):
                        ii = perm[b:b + 512]; loss = nn.functional.huber_loss(m(Xs_t[ii], Xg_t[ii], Xp_t[ii]), y_t[ii]); opt.zero_grad(); loss.backward(); opt.step()
                m.eval()
                with torch.no_grad(): ps = m(Xs_t, Xg_t, Xp_t).cpu().numpy()
                score = -rank_eval(ps, meta, se)['regret_head']  # checkpoint on selection regret (the deployed quantity)
                if score > best[0]: best = (score, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, seed, ep)
        m = Net(Xs.shape[1], use_pt, use_sem).to(device); m.load_state_dict(best[1]); m.eval()
        with torch.no_grad(): pred = m(Xs_t, Xg_t, Xp_t).cpu().numpy()
        r = dict(sel_regret=-best[0], seed=best[2], epoch=best[3])
        for pname, idx in (('selection', se), ('confirmation', co), ('training', tr)):
            r[pname] = rank_eval(pred, meta, idx); r[pname]['mse'] = float(np.mean((pred[idx] - y[idx]) ** 2)); r[pname]['corr'] = float(np.corrcoef(pred[idx], y[idx])[0, 1])
        res['models'][name] = r; print(name, json.dumps({k: r[k] for k in ('selection', 'confirmation')}, default=float), flush=True)
        torch.save(dict(state=best[1], mu=mu, sd=sd, use_pt=use_pt, use_sem=use_sem, relative=a.relative), Path(a.out) / f'frontier_head_{name}.pt')
    res['mtu3d_logit_ranker'] = {p: rank_eval(-Xs[:, 11] * sd[11] - mu[11], meta, idx) for p, idx in (('selection', se), ('confirmation', co))}
    res['oracle_nearest_euclid_xz'] = {p: rank_eval(Xs[:, 0] * sd[0] + mu[0], meta, idx) for p, idx in (('selection', se), ('confirmation', co))}  # 'closest frontier to the agent' heuristic
    json.dump(res, open(Path(a.out) / 'frontier_head_results.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd')
    p = sub.add_parser('pool'); p.add_argument('--anatomy', required=True); p.add_argument('--encoded', required=True); p.add_argument('--records-glob', required=True); p.add_argument('--pointsem', required=True); p.add_argument('--out', required=True); p.add_argument('--r1', type=float, default=1.5); p.add_argument('--r2', type=float, default=3.0); p.add_argument('--procs', type=int, default=24)
    t = sub.add_parser('train'); t.add_argument('--pooled', required=True); t.add_argument('--out', required=True); t.add_argument('--epochs', type=int, default=30); t.add_argument('--listwise', action='store_true'); t.add_argument('--relative', action='store_true')
    a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True)
    pool(a) if a.cmd == 'pool' else train(a)
