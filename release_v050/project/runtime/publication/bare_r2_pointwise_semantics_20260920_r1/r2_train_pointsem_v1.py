"""R2 step 2: point-wise semantic head on FROZEN Sonata/PTv3 features (per-point, 7 classes = 6 goal categories + other).

Data: encoded_*.npz from r2_encode_clouds_v1 (feat 1088-d fp16, gt_category in {-1 ignore, 0..5 goal cats, 6 other},
agent_coord).  Splits by S2 scene partition (training 101 / selection 20 / confirmation 24 scenes) via the identity ->
scene map in the GT index.  Head: MLP 1088 -> 256 -> 7 (+ optional local context: mean of 16 nearest features is NOT
used to keep it point-wise and cheap).  Class-balanced CE (inverse sqrt frequency), AdamW, subsample <= 20k labelled
points per decision cloud per epoch.  Read-outs on confirmation clouds: per-class IoU / precision / recall, and the
CANDIDATE-LEVEL test that matters for R1: for every real MTU3D candidate, mean predicted goal-class probability of
points inside its box vs the true instance label (from bare_train_semantic_labels); plus 'goal-mass' recall = fraction
of decisions whose true goal instance (if any GT points inside the accumulated cloud) receives a predicted-goal cluster.
Usage: python r2_train_pointsem_v1.py --encoded DIR --labels DIR(train_semantic_labels out) --gt-index DIR --out DIR [--epochs 8]
"""
import argparse, glob, json, os, random, time, collections
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
SPLIT = R / 'ptv3/bare_v182b_scene_split_S2_20260919.json'
GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']; NC = 7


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


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--encoded', required=True); ap.add_argument('--labels', required=True); ap.add_argument('--gt-index', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=8); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--seed', type=int, default=42); ap.add_argument('--per-cloud', type=int, default=20000); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    split = json.load(open(SPLIT)); part = {s: k for k in ('training', 'selection', 'confirmation') for s in split[f'{k}_scenes']}
    ident_scene = load_index(a.gt_index)
    files = sorted(glob.glob(a.encoded + '/encoded_*.npz'))
    if a.limit: files = files[:a.limit]
    by = collections.defaultdict(list)
    for f in files:
        ident = os.path.basename(f)[len('encoded_'):].rsplit('_', 1)[0]; by[part.get(ident_scene.get(ident), 'none')].append(f)
    print('clouds by partition', {k: len(v) for k, v in by.items()}, flush=True)
    # class frequencies on training clouds (subsample)
    cnt = np.zeros(NC)
    for f in by['training'][::max(1, len(by['training']) // 200)]:
        c = np.load(f)['gt_category']; c = c[c >= 0]; cnt += np.bincount(c.astype(int), minlength=NC)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1)); w = w / w.mean(); print('class counts', cnt.astype(int).tolist(), 'weights', np.round(w, 3).tolist(), flush=True)
    head = Head().to(device); opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-3); wt = torch.tensor(w, dtype=torch.float32, device=device)

    def iterate(fs, train):
        head.train(train); tot = 0.0; n = 0; conf = np.zeros((NC, NC), np.int64)
        order = list(fs); random.shuffle(order) if train else None
        for f in order:
            z = np.load(f); c = z['gt_category'].astype(np.int64); m = c >= 0
            if m.sum() < 32: continue
            idx = np.nonzero(m)[0]
            if train and len(idx) > a.per_cloud: idx = np.random.choice(idx, a.per_cloud, replace=False)
            x = torch.from_numpy(z['feat'][idx].astype(np.float32)).to(device); y = torch.from_numpy(c[idx]).to(device)
            with torch.set_grad_enabled(train):
                logits = head(x); loss = F.cross_entropy(logits, y, weight=wt)
                if train: opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idx); n += len(idx)
            if not train:
                p = logits.argmax(-1).cpu().numpy(); yy = y.cpu().numpy(); np.add.at(conf, (yy, p), 1)
        return tot / max(n, 1), conf

    def metrics(conf):
        out = {}
        for k in range(NC):
            tp = conf[k, k]; fp = conf[:, k].sum() - tp; fn = conf[k, :].sum() - tp
            out[(GOAL_CATS + ['other'])[k]] = dict(iou=float(tp / max(tp + fp + fn, 1)), precision=float(tp / max(tp + fp, 1)), recall=float(tp / max(tp + fn, 1)), support=int(conf[k, :].sum()))
        out['goal_mIoU'] = float(np.mean([out[c]['iou'] for c in GOAL_CATS])); return out

    best = None; hist = []
    for ep in range(a.epochs):
        tr_loss, _ = iterate(by['training'], True); se_loss, se_conf = iterate(by['selection'], False); m = metrics(se_conf)
        hist.append(dict(epoch=ep, train_loss=tr_loss, sel_loss=se_loss, sel_goal_mIoU=m['goal_mIoU'])); print(json.dumps(hist[-1]), flush=True)
        if best is None or m['goal_mIoU'] > best[0]: best = (m['goal_mIoU'], ep); torch.save(dict(state=head.state_dict(), epoch=ep, sel=m), out / 'best_pointsem.pt')
    head.load_state_dict(torch.load(out / 'best_pointsem.pt', weights_only=False)['state']); _, cf_conf = iterate(by['confirmation'], False); cm = metrics(cf_conf)
    # candidate-level read-out on confirmation clouds
    labels = {}
    for f in glob.glob(a.labels + '/*/labels_*.jsonl'):
        for l in open(f):
            r = json.loads(l); labels[f"{r['identity']}:{r['decision_index']}"] = r
    cand_rows = []; recall_rows = []
    head.eval()
    with torch.no_grad():
        for f in by['confirmation']:
            base = os.path.basename(f)[len('encoded_'):-4]; ident, dec = base.rsplit('_', 1); lab = labels.get(f'{ident}:{int(dec)}')
            if lab is None: continue
            z = np.load(f); goal = str(z['goal_category']); gi = GOAL_CATS.index(goal) if goal in GOAL_CATS else None
            if gi is None: continue
            prob = F.softmax(head(torch.from_numpy(z['feat'].astype(np.float32)).to(device)), -1)[:, gi].cpu().numpy()
            xyz = z['world_xyz']; ql = z['query_locs_mtu3d']; real = z['real_obj_mask']; pos = set(lab['positives'])
            for i in np.nonzero(real)[0]:
                c = np.array([ql[i, 0], ql[i, 2], ql[i, 1]]); half = np.array([ql[i, 3], ql[i, 5], ql[i, 4]]) * 0.5 + 0.15
                inside = np.all(np.abs(xyz - c) <= half, axis=1)
                cand_rows.append(dict(key=f'{ident}:{dec}', cand=int(i), positive=int(i) in pos, n_pts=int(inside.sum()), goal_prob_mean=float(prob[inside].mean()) if inside.any() else None, goal_prob_max=float(prob[inside].max()) if inside.any() else None, goal_frac_gt05=float((prob[inside] > 0.5).mean()) if inside.any() else None))
            tgt = z['is_target_instance']
            recall_rows.append(dict(key=f'{ident}:{dec}', target_pts_in_cloud=int(tgt.sum()), target_pts_pred_goal=int((prob[tgt] > 0.5).sum()) if tgt.any() else 0, nontarget_pred_goal=int((prob[~tgt] > 0.5).sum()), n=int(len(prob)), has_true_candidate=bool(pos)))
    pos_s = [r['goal_prob_mean'] for r in cand_rows if r['positive'] and r['goal_prob_mean'] is not None]; neg_s = [r['goal_prob_mean'] for r in cand_rows if not r['positive'] and r['goal_prob_mean'] is not None]

    def auroc(p, n):
        p = np.asarray(p); n = np.asarray(n); return float(((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())) if len(p) and len(n) else None
    seen = [r for r in recall_rows if r['target_pts_in_cloud'] >= 50]
    summary = dict(args=vars(a), clouds={k: len(v) for k, v in by.items()}, best_epoch=best[1], history=hist, confirmation_pointwise=cm,
                   candidate_level=dict(n_pos=len(pos_s), n_neg=len(neg_s), auroc_goal_prob_mean=auroc(pos_s, neg_s), pos_median=float(np.median(pos_s)) if pos_s else None, neg_median=float(np.median(neg_s)) if neg_s else None,
                                        candidates_without_points=sum(1 for r in cand_rows if r['goal_prob_mean'] is None), candidates_total=len(cand_rows)),
                   target_recall=dict(decisions_with_target_pts=len(seen), decisions_target_detected=sum(1 for r in seen if r['target_pts_pred_goal'] >= 25),
                                      decisions_target_detected_but_no_true_candidate=sum(1 for r in seen if r['target_pts_pred_goal'] >= 25 and not r['has_true_candidate']),
                                      decisions_no_true_candidate=sum(1 for r in seen if not r['has_true_candidate']),
                                      median_false_goal_points_per_decision=float(np.median([r['nontarget_pred_goal'] for r in recall_rows])) if recall_rows else None))
    json.dump(dict(summary=summary, candidate_rows=cand_rows, recall_rows=recall_rows), open(out / 'result.json', 'w'), indent=1, default=float)
    print(json.dumps(summary['confirmation_pointwise'], indent=1)); print('candidate-level', summary['candidate_level']); print('target recall', summary['target_recall'])


if __name__ == '__main__':
    main()
