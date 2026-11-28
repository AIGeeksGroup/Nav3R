"""Read-only check: are encoded_*.npz per-point features / agent_coord in the SAME point order as world_xyz / GT labels?
Rigid (Sim3) consistency of pairwise distances between world_xyz and agent_coord on random subsets; a permutation
mismatch breaks it (shuffled control shown).  mtu3d env.  Usage: python r2_check_alignment_v1.py <encoded_dir>
"""
import sys, glob
import numpy as np

fs = sorted(glob.glob(sys.argv[1] + '/encoded_*.npz'))
rng = np.random.default_rng(0)
for f in fs[:3] + fs[len(fs) // 2:len(fs) // 2 + 2]:
    z = np.load(f); w = z['world_xyz']; a = z['agent_coord']; n = len(w)
    idx = rng.choice(n, 400, replace=False)
    dw = np.linalg.norm(w[idx][:, None] - w[idx][None], axis=-1); da = np.linalg.norm(a[idx][:, None] - a[idx][None], axis=-1)
    s = np.median(da[dw > 0.5] / dw[dw > 0.5]); resid = np.abs(da - s * dw)
    perm = rng.permutation(400); dws = dw[perm][:, perm]; resid_ctrl = np.abs(da - s * dws)
    print(f.split('/')[-1][8:20], 'n', n, 'scale', round(float(s), 4), 'resid median/p95', round(float(np.median(resid)), 4), round(float(np.percentile(resid, 95)), 4), '| shuffled control median', round(float(np.median(resid_ctrl)), 3))
