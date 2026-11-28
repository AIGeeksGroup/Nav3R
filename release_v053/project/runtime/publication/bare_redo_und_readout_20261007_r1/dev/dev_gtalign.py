"""dev check: frame alignment of GT v2 clouds vs the M0 replay map and vs the MTU3D support cloud (smoke run)."""
import json, sys, glob
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import und_readout_common as U
SM = U.ROUTE / 'smoke_runs/smoke64_g6_lead1'
sel, _ = U.load_selection(); idx = U.route_index([SM], sel)
for ident, e in idx.items():
    st = {'M0': U.MapState(dict(name='M0', kind='lru', cap=131072))}
    for dec in range(e['n_decisions']):
        pair = e['pairs'][dec]['pair']
        z = dict(np.load(pair['inflow_path'])); t = dict(np.load(pair['inflow_tx_path']))
        U.commit_inflow(st, 'M0', z, t, {})
        g = np.load(Path(e['run_dir']) / 'gt_clouds_v2' / f'{ident}_{dec:04d}.npz')
        gx = g['xyz_rel_fp16'].astype(np.float32) + g['origin']; tree = cKDTree(gx); inst = g['instance']; tg = set(int(x) for x in g['targets'])
        m = st['M0'].points
        d, j = tree.query(m, k=1)
        sup = np.load(e['pairs'][dec]['support']['support_path']); sp = sup['points_mtu_xzy'][:, [0, 2, 1]]
        ds, js = tree.query(sp, k=1)
        lab = e['labels'][dec]
        shape = sup['mask_shape']; mask = np.unpackbits(sup['mask_packed'], axis=0)[:int(shape[0])].astype(bool)
        pos = lab['positive_candidates']
        print(json.dumps(dict(dec=dec, gt_pts=len(gx), gt_bbox=[gx.min(0).round(2).tolist(), gx.max(0).round(2).tolist()], map_pts=len(m), map_bbox=[m.min(0).round(2).tolist(), m.max(0).round(2).tolist()],
              map_frac_le_010=float((d <= 0.10).mean()), map_frac_le_005=float((d <= 0.05).mean()), map_d_med=float(np.median(d)),
              sup_pts=len(sp), sup_frac_le_010=float((ds <= 0.10).mean()), sup_d_med=float(np.median(ds)),
              gt_target_pts=int(np.isin(inst, list(tg)).sum()), map_target_pts=int(np.isin(inst[j[d <= 0.10]], list(tg)).sum()),
              positives=pos, pos_support_pts=[int(mask[:, p].sum()) for p in pos],
              pos_support_target_match=[float(np.isin(inst[js[mask[:, p]]], list(tg)).mean()) for p in pos])))
        # where are GT target points relative to map
        if np.isin(inst, list(tg)).any():
            tp = gx[np.isin(inst, list(tg))]; dm, _ = cKDTree(m).query(tp, k=1)
            print('   GT target pts', len(tp), 'centroid', tp.mean(0).round(2).tolist(), 'dist to map: med %.3f frac<=0.10 %.3f' % (np.median(dm), (dm <= 0.10).mean()))
