"""R2 step 2 (v2b): point-wise semantic head on FROZEN Sonata/PTv3 per-point features, with the label-order repair.

Fixes vs v1: (1) labels are read in FEATURE order (aligned_<name>.npz side files from r2_realign_encoded_v1, or the
'aligned' flag written by r2_encode_clouds_v2); (2) the training pool is pre-loaded into RAM (all goal-category points +
a capped random subset of 'other' points per cloud) and trained with large random minibatches, so an epoch takes
seconds instead of 30 minutes; (3) an R1 feasibility read-out: voxel connected-component PROPOSALS from points whose
predicted goal-category probability exceeds tau, scored against the GT instance labels (target detected / semantic
precision / false proposals), split by whether MTU3D already had a true goal candidate at that decision.

Splits: S2 scene partition (training / selection / confirmation).  Head: LayerNorm-MLP 1088 -> 256 -> 256 -> 7.
Loss: class-weighted CE (inverse sqrt frequency of the POOL).  Selection split picks the epoch (goal mIoU) and the
proposal thresholds (tau, min points) by proposal F1; confirmation reports everything.
mtu3d env.  Usage: python r2_train_pointsem_v2.py --encoded DIR --labels DIR --gt-index DIR --out DIR [--epochs 12]
"""
import argparse, glob, json, os, random, time, collections
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from multiprocessing import Pool

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
SPLIT = R / 'ptv3/bare_v182b_scene_split_S2_20260919.json'
GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']; NC = 7
TAUS = [0.5, 0.7, 0.9]; MINPTS = [20, 50, 100]; VOX = 0.10


class Head(nn.Module):
    def __init__(self, d=1088, h=256):
        super().__init__(); self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, NC))

    def forward(self, x): return self.net(x)


def load_index(gt_root):
    m = {}
    for f in glob.glob(gt_root + '/index_*.jsonl'):
        for l in open(f):
            r = json.loads(l); m[r['identity']] = r['scene']
    return m


def load_cloud(f):
    """encoded arrays with labels in FEATURE order (repair applied when needed); None if no alignment is available."""
    z = np.load(f); out = {k: z[k] for k in z.files}
    if not bool(out.get('aligned', False)):
        side = os.path.join(os.path.dirname(f), 'aligned_' + os.path.basename(f)[len('encoded_'):])
        if not os.path.exists(side): return None
        s = np.load(side)
        for k in ('world_xyz', 'gt_instance', 'gt_category', 'is_target_instance', 'nn_dist'): out[k] = s[k]
    return out


def _subsample(job):
    """worker: load one cloud (labels in feature order) and return (feat fp16, label int8, full class counts).
    Training: keep up to goal_cap goal-category points and up to other_cap 'other' points (random).  Uniform mode
    (selection): a uniform random subset of <= cap labelled points, so per-class metrics stay unbiased."""
    f, other_cap, goal_cap, seed = job[:4]; uniform = len(job) > 4 and job[4]
    z = load_cloud(f)
    if z is None: return None
    rng = np.random.default_rng(seed); c = z['gt_category'].astype(np.int64); lab = c >= 0; counts = np.bincount(c[lab], minlength=NC)
    if uniform:
        idx = np.nonzero(lab)[0]
        if len(idx) > other_cap: idx = rng.choice(idx, other_cap, replace=False)
    else:
        goal = np.nonzero(lab & (c < 6))[0]; other = np.nonzero(c == 6)[0]
        if len(goal) > goal_cap: goal = rng.choice(goal, goal_cap, replace=False)
        if len(other) > other_cap: other = rng.choice(other, other_cap, replace=False)
        idx = np.concatenate([goal, other])
    idx.sort()
    return z['feat'][idx].astype(np.float16), c[idx].astype(np.int8), counts


def proposals(xyz, prob, tau, minpts):
    """voxel (VOX m) connected components (26-conn) of points with prob > tau; returns list of point-index arrays."""
    m = np.nonzero(prob > tau)[0]
    if len(m) < minpts: return []
    v = np.floor(xyz[m] / VOX).astype(np.int64); v -= v.min(0)
    shape = tuple(int(x) + 1 for x in v.max(0))
    if np.prod(shape) > 60_000_000: return []
    grid = np.zeros(shape, np.uint8); grid[v[:, 0], v[:, 1], v[:, 2]] = 1
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    pl = lab[v[:, 0], v[:, 1], v[:, 2]]
    out = []
    for c in range(1, n + 1):
        idx = m[pl == c]
        if len(idx) >= minpts: out.append(idx)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--encoded', required=True); ap.add_argument('--labels', required=True); ap.add_argument('--gt-index', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=12); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--seed', type=int, default=42); ap.add_argument('--batch', type=int, default=65536)
    ap.add_argument('--other-cap', type=int, default=2000); ap.add_argument('--goal-cap', type=int, default=2000); ap.add_argument('--sel-per-cloud', type=int, default=10000); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--procs', type=int, default=24)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); torch.manual_seed(a.seed); random.seed(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    split = json.load(open(SPLIT)); part = {s: k for k in ('training', 'selection', 'confirmation') for s in split[f'{k}_scenes']}
    ident_scene = load_index(a.gt_index)
    files = sorted(glob.glob(a.encoded + '/encoded_*.npz'))
    if a.limit: files = files[:a.limit]
    by = collections.defaultdict(list)
    for f in files:
        ident = os.path.basename(f)[len('encoded_'):].rsplit('_', 1)[0]; by[part.get(ident_scene.get(ident), 'none')].append(f)
    print('clouds by partition', {k: len(v) for k, v in by.items()}, flush=True)
    # ---- preload pools (parallel decode, per-cloud caps, single preallocated fp16 array)
    t0 = time.time()
    cap = int(a.other_cap + a.goal_cap); X = torch.empty((len(by['training']) * cap, 1088), dtype=torch.float16); Y = torch.empty((len(by['training']) * cap,), dtype=torch.int64)
    o = 0; n_unaligned = 0; full_counts = np.zeros(NC)
    with Pool(a.procs) as pool_:
        for p in pool_.imap(_subsample, [(f, a.other_cap, a.goal_cap, a.seed + k) for k, f in enumerate(by['training'])], chunksize=4):
            if p is None: n_unaligned += 1; continue
            xf, yf, cnt = p; X[o:o + len(yf)] = torch.from_numpy(xf); Y[o:o + len(yf)] = torch.from_numpy(yf.astype(np.int64)); o += len(yf); full_counts += cnt
    X = X[:o]; Y = Y[:o]
    pool_counts = np.bincount(Y.numpy(), minlength=NC)
    print(json.dumps(dict(pool_points=int(len(Y)), pool_gib=round(X.numel() * 2 / 2**30, 2), pool_counts=pool_counts.tolist(), full_counts=full_counts.astype(int).tolist(), unaligned_skipped=n_unaligned, preload_s=round(time.time() - t0))), flush=True)
    with Pool(a.procs) as pool_:
        parts = pool_.map(_subsample, [(f, a.sel_per_cloud, a.sel_per_cloud, a.seed + 10_000 + k, True) for k, f in enumerate(by['selection'])], chunksize=8)
    parts = [p for p in parts if p is not None]
    Xsel = torch.from_numpy(np.concatenate([p[0] for p in parts])); Ysel = torch.from_numpy(np.concatenate([p[1] for p in parts]).astype(np.int64)); del parts
    print(json.dumps(dict(selection_points=int(len(Ysel)), preload_s=round(time.time() - t0))), flush=True)
    w = 1.0 / np.sqrt(np.maximum(pool_counts, 1)); w = w / w.mean(); wt = torch.tensor(w, dtype=torch.float32, device=device)
    head = Head().to(device); opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-3)
    steps_per_epoch = max(1, len(Y) // a.batch); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps_per_epoch, pct_start=0.1)

    def predict(Xc, bs=131072):
        head.eval(); outs = []
        with torch.no_grad():
            for i in range(0, len(Xc), bs): outs.append(F.softmax(head(Xc[i:i + bs].to(device, non_blocking=True).float()), -1).cpu())
        return torch.cat(outs) if outs else torch.zeros(0, NC)

    def metrics(conf):
        o = {}
        for k in range(NC):
            tp = conf[k, k]; fp = conf[:, k].sum() - tp; fn = conf[k, :].sum() - tp
            o[(GOAL_CATS + ['other'])[k]] = dict(iou=float(tp / max(tp + fp + fn, 1)), precision=float(tp / max(tp + fp, 1)), recall=float(tp / max(tp + fn, 1)), support=int(conf[k, :].sum()))
        o['goal_mIoU'] = float(np.mean([o[c]['iou'] for c in GOAL_CATS])); return o

    def confusion(P, y):
        conf = np.zeros((NC, NC), np.int64); np.add.at(conf, (y.numpy(), P.argmax(-1).numpy()), 1); return conf

    best = None; hist = []
    for ep in range(a.epochs):
        head.train(); perm = torch.randperm(len(Y)); tot = 0.0
        for s in range(steps_per_epoch):
            idx = perm[s * a.batch:(s + 1) * a.batch]; x = X[idx].to(device, non_blocking=True).float(); y = Y[idx].to(device)
            loss = F.cross_entropy(head(x), y, weight=wt); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss)
        m = metrics(confusion(predict(Xsel), Ysel))
        hist.append(dict(epoch=ep, train_loss=tot / steps_per_epoch, sel_goal_mIoU=m['goal_mIoU'], sel_per_class_iou={c: round(m[c]['iou'], 3) for c in GOAL_CATS})); print(json.dumps(hist[-1]), flush=True)
        if best is None or m['goal_mIoU'] > best[0]: best = (m['goal_mIoU'], ep); torch.save(dict(state=head.state_dict(), epoch=ep, sel=m, args=vars(a)), out / 'best_pointsem.pt')
    head.load_state_dict(torch.load(out / 'best_pointsem.pt', weights_only=False)['state'])
    del X, Y, Xsel, Ysel
    # ---- labels (true-instance candidate positives) for the candidate-level read-out
    labels = {}
    for f in glob.glob(a.labels + '/*/labels_*.jsonl'):
        for l in open(f):
            r = json.loads(l); labels[f"{r['identity']}:{r['decision_index']}"] = r

    def evaluate(files, tag):
        conf = np.zeros((NC, NC), np.int64); cand_rows = []; dec_rows = []
        for f in files:
            z = load_cloud(f)
            if z is None: continue
            base = os.path.basename(f)[len('encoded_'):-4]; ident, dec = base.rsplit('_', 1); lab = labels.get(f'{ident}:{int(dec)}')
            c = z['gt_category'].astype(np.int64); P = predict(torch.from_numpy(z['feat'])); m = c >= 0
            np.add.at(conf, (c[m], P.argmax(-1).numpy()[m]), 1)
            goal = str(z['goal_category']); gi = GOAL_CATS.index(goal) if goal in GOAL_CATS else None
            if gi is None: continue
            prob = P[:, gi].numpy(); xyz = z['world_xyz']; inst = z['gt_instance']; tgt = z['is_target_instance'].astype(bool)
            pos = set(lab['positives']) if lab else set(); has_true = bool(pos)
            if lab is not None:
                ql = z['query_locs_mtu3d']; real = z['real_obj_mask']
                for i in np.nonzero(real)[0]:
                    cc = np.array([ql[i, 0], ql[i, 2], ql[i, 1]]); half = np.array([ql[i, 3], ql[i, 5], ql[i, 4]]) * 0.5 + 0.15
                    inside = np.all(np.abs(xyz - cc) <= half, axis=1)
                    cand_rows.append(dict(key=f'{ident}:{dec}', cand=int(i), positive=int(i) in pos, n_pts=int(inside.sum()), goal_prob_mean=float(prob[inside].mean()) if inside.any() else None))
            row = dict(key=f'{ident}:{dec}', goal=goal, target_pts=int(tgt.sum()), has_true_candidate=has_true, has_label_row=lab is not None, props={})
            tc = xyz[tgt].mean(0) if tgt.sum() >= 50 else None
            for tau in TAUS:
                for mp in MINPTS:
                    ps = proposals(xyz, prob, tau, mp); det = False; n_sem = 0; n_false = 0; best_d = None
                    for idx in ps:
                        purity_t = float(tgt[idx].mean()); purity_g = float((c[idx] == gi).mean()); unl = float((c[idx] < 0).mean())
                        if purity_g >= 0.5: n_sem += 1
                        elif unl < 0.5: n_false += 1
                        if tc is not None:
                            d = float(np.linalg.norm(xyz[idx].mean(0) - tc)); best_d = d if best_d is None else min(best_d, d)
                            if purity_t >= 0.5 or d <= 1.0: det = True
                    row['props'][f'{tau}_{mp}'] = dict(n=len(ps), det=det, n_sem=n_sem, n_false=n_false, best_d=best_d)
            dec_rows.append(row)
        pm = metrics(conf)
        pos_s = [r['goal_prob_mean'] for r in cand_rows if r['positive'] and r['goal_prob_mean'] is not None]; neg_s = [r['goal_prob_mean'] for r in cand_rows if not r['positive'] and r['goal_prob_mean'] is not None]
        au = None
        if pos_s and neg_s:
            p = np.asarray(pos_s); n = np.asarray(neg_s); au = float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())
        seen = [r for r in dec_rows if r['target_pts'] >= 50]; prop = {}
        for k in (seen[0]['props'] if seen else []):
            det_all = sum(r['props'][k]['det'] for r in seen); no_true = [r for r in seen if r['has_label_row'] and not r['has_true_candidate']]; with_true = [r for r in seen if r['has_true_candidate']]
            n_props = sum(r['props'][k]['n'] for r in dec_rows); n_sem = sum(r['props'][k]['n_sem'] for r in dec_rows); n_false = sum(r['props'][k]['n_false'] for r in dec_rows)
            rec = det_all / max(len(seen), 1); prec = n_sem / max(n_props, 1)
            prop[k] = dict(recall_seen=rec, n_seen=len(seen), recall_no_true_candidate=sum(r['props'][k]['det'] for r in no_true) / max(len(no_true), 1), n_no_true_candidate=len(no_true),
                           recall_with_true_candidate=sum(r['props'][k]['det'] for r in with_true) / max(len(with_true), 1), n_with_true_candidate=len(with_true),
                           proposals_per_decision=n_props / max(len(dec_rows), 1), semantic_precision=prec, false_per_decision=n_false / max(len(dec_rows), 1), f1=2 * prec * rec / max(prec + rec, 1e-9))
        return dict(pointwise=pm, candidate_level=dict(n_pos=len(pos_s), n_neg=len(neg_s), auroc=au, pos_median=float(np.median(pos_s)) if pos_s else None, neg_median=float(np.median(neg_s)) if neg_s else None), proposals=prop, n_decisions=len(dec_rows)), cand_rows, dec_rows

    sel, _, _ = evaluate(by['selection'], 'selection')
    choice = max(sel['proposals'], key=lambda k: sel['proposals'][k]['f1']) if sel['proposals'] else None
    conf_res, cand_rows, dec_rows = evaluate(by['confirmation'], 'confirmation')
    summary = dict(args=vars(a), clouds={k: len(v) for k, v in by.items()}, best_epoch=best[1], history=hist, selection=sel, proposal_choice_from_selection=choice, confirmation=conf_res)
    json.dump(dict(summary=summary, candidate_rows=cand_rows, decision_rows=dec_rows), open(out / 'result.json', 'w'), indent=1, default=float)
    print('=== confirmation point-wise'); print(json.dumps({c: {k: round(v, 3) for k, v in conf_res['pointwise'][c].items()} for c in GOAL_CATS + ['other']})); print('goal mIoU', round(conf_res['pointwise']['goal_mIoU'], 4))
    print('=== confirmation candidate-level', conf_res['candidate_level'])
    print('=== confirmation proposals (selection choice:', choice, ')')
    for k, v in conf_res['proposals'].items(): print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})


if __name__ == '__main__':
    main()
