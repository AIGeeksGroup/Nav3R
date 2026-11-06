"""Read-only: point-wise IoU / recall of the R2 head on the val36 fixed clouds (official val scenes) + proposal counts at several taus."""
import sys, glob, numpy as np, torch, torch.nn.functional as F, collections
sys.path.insert(0, sys.argv[1])
from r2_train_pointsem_v2 import Head, load_cloud, proposals
GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']; NC = 7
head = Head().cuda(); head.load_state_dict(torch.load(sys.argv[2], map_location='cpu', weights_only=False)['state']); head.eval()
conf = np.zeros((NC, NC), np.int64); stats = collections.defaultdict(list)
for f in sorted(glob.glob(sys.argv[3] + '/encoded_*.npz')):
    z = load_cloud(f); g = str(z['goal_category'])
    if g not in GOAL_CATS: continue
    feat = torch.from_numpy(z['feat']); c = z['gt_category'].astype(np.int64); m = c >= 0
    with torch.no_grad(): P = torch.cat([F.softmax(head(feat[i:i + 131072].cuda().float()), -1).cpu() for i in range(0, len(feat), 131072)])
    np.add.at(conf, (c[m], P.argmax(-1).numpy()[m]), 1)
    gi = GOAL_CATS.index(g); p = P[:, gi].numpy(); tgt = z['is_target_instance'].astype(bool); xyz = z['world_xyz']
    seen = tgt.sum() >= 50
    for tau in (0.3, 0.5, 0.7):
        ps = proposals(xyz, p, tau, 30); det = any(tgt[idx].mean() >= 0.5 for idx in ps) if seen else None
        stats[(g, tau)].append((len(ps), det, sum(1 for idx in ps if (c[idx] == gi).mean() >= 0.5), sum(1 for idx in ps if (c[idx] == gi).mean() < 0.5 and (c[idx] < 0).mean() < 0.5)))
for k in range(NC):
    tp = conf[k, k]; fp = conf[:, k].sum() - tp; fn = conf[k, :].sum() - tp
    print((GOAL_CATS + ['other'])[k], 'iou', round(tp / max(tp + fp + fn, 1), 3), 'recall', round(tp / max(tp + fn, 1), 3), 'precision', round(tp / max(tp + fp, 1), 3), 'support', int(conf[k].sum()))
for (g, tau), rows in sorted(stats.items()):
    seen = [r for r in rows if r[1] is not None]
    print(g, 'tau', tau, 'clouds', len(rows), 'props/cloud', round(np.mean([r[0] for r in rows]), 2), 'recall_seen', (round(np.mean([r[1] for r in seen]), 2) if seen else None), 'n_seen', len(seen), 'sem_prec', round(sum(r[2] for r in rows) / max(sum(r[0] for r in rows), 1), 2), 'false/cloud', round(np.mean([r[3] for r in rows]), 2))
