"""Read-only reference: point-head probability statistics on offline-encoded val36 clouds (per goal category)."""
import sys, glob, numpy as np, torch, torch.nn.functional as F, collections
sys.path.insert(0, sys.argv[1])
from r2_train_pointsem_v2 import Head, load_cloud
GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']
head = Head().cuda(); head.load_state_dict(torch.load(sys.argv[2], map_location='cpu', weights_only=False)['state']); head.eval()
by = collections.defaultdict(list)
for f in sorted(glob.glob(sys.argv[3] + '/encoded_*.npz'))[::5][:40]:
    z = load_cloud(f); g = str(z['goal_category'])
    if g not in GOAL_CATS: continue
    feat = torch.from_numpy(z['feat'])
    with torch.no_grad(): P = torch.cat([F.softmax(head(feat[i:i + 131072].cuda().float()), -1).cpu() for i in range(0, len(feat), 131072)])
    p = P[:, GOAL_CATS.index(g)].numpy()
    by[g].append((len(p), float(p.max()), int((p > 0.1).sum()), int((p > 0.3).sum()), int((p > 0.5).sum()), float(feat[:4096].float().mean()), float(feat[:4096].float().std())))
for g, rows in by.items():
    print(g, 'n_clouds', len(rows), 'median npts', int(np.median([r[0] for r in rows])), 'p_max median', round(float(np.median([r[1] for r in rows])), 3), 'n>0.1 median', int(np.median([r[2] for r in rows])), 'n>0.5 median', int(np.median([r[4] for r in rows])), 'frac clouds with any p>0.5', round(float(np.mean([r[4] > 0 for r in rows])), 2), 'feat mean/std', round(float(np.mean([r[5] for r in rows])), 4), round(float(np.mean([r[6] for r in rows])), 4))
