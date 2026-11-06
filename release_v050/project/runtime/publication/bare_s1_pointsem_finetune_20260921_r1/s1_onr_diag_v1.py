"""Diagnose 'observed but not reconstructed' (ONR) decisions: for decisions where the accumulated GT semantic cloud has >= gt_min
target points but the reconstructed decision cloud has < rec_min target points, measure where the reconstruction is relative
to the goal: distance from each GT target point to the nearest reconstructed point (any label), the fraction of GT target
points with a reconstructed point within 0.10 / 0.25 / 0.50 / 1.0 m, the number of reconstructed points within 0.5 m of the
goal, the agent-goal distance and the goal's observation age (first decision at which GT saw it).  Also the same statistics
for matched decisions (rec >= rec_min) as a reference.
CPU.  Usage: --ovr observed_vs_reconstructed.json --capture-root DIR --gt-root DIR --out FILE [--max-eps 60]
"""
import argparse, glob, json, os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ovr', required=True); ap.add_argument('--capture-root', required=True); ap.add_argument('--gt-root', required=True); ap.add_argument('--out', required=True); ap.add_argument('--max-eps', type=int, default=60); ap.add_argument('--gt-min', type=int, default=200)
    a = ap.parse_args(); ovr = json.load(open(a.ovr))
    cap = {}
    for f in glob.glob(a.capture_root + '/*/clouds/*.npz'): cap[os.path.basename(f)[:-4]] = f
    rows = []; n_eps = 0
    for e in ovr['episodes']:
        if e['cls'] not in ('observed_not_reconstructed', 'observed_and_reconstructed'): continue
        if e['cls'] == 'observed_and_reconstructed' and e['cat'] != 'success': continue
        picked = None
        for i, p in enumerate(e['per_decision']):
            if p is None: continue
            n_gt, n_rec = p
            if n_gt >= a.gt_min and ((e['cls'] == 'observed_not_reconstructed' and n_rec < 30) or (e['cls'] == 'observed_and_reconstructed' and n_rec >= 30)):
                picked = i; break
        if picked is None: continue
        name = f"{e['identity']}_{picked:04d}"
        if name not in cap: continue
        z = np.load(cap[name]); g = np.load(Path(a.gt_root) / f'{name}.npz')
        P = z['points_world'].astype(np.float32); conf = z['confidence'].astype(np.float32)
        gt_xyz = g['xyz_rel_fp16'].astype(np.float32) + g['origin']; tmask = np.isin(g['instance'], g['targets']); T = gt_xyz[tmask]
        if len(T) > 5000: T = T[np.random.default_rng(0).choice(len(T), 5000, replace=False)]
        tree = cKDTree(P); d, _ = tree.query(T, k=1)
        centre = T.mean(0); n_near = int((np.linalg.norm(P - centre, axis=1) < 0.5).sum())
        pose = z['reference_pose_c2w_opengl']; agent = pose[:3, 3]; d_agent = float(np.linalg.norm(agent - centre))
        rows.append(dict(identity=e['identity'], decision=picked, cls=e['cls'], cat=e['cat'], goal=e['goal'], n_gt=int(tmask.sum()), n_rec_total=len(P), gt_extent=[float(x) for x in (T.max(0) - T.min(0))],
                         frac_within=dict(m010=float((d <= 0.10).mean()), m025=float((d <= 0.25).mean()), m050=float((d <= 0.50).mean()), m100=float((d <= 1.0).mean())), median_nn=float(np.median(d)),
                         rec_pts_within_0p5m_of_goal_centre=n_near, agent_goal_dist=d_agent, conf_median_all=float(np.median(conf)), goal_height_centre=float(centre[1]), agent_height=float(agent[1])))
        n_eps += 1
        if n_eps >= a.max_eps: break
    def summ(rs):
        if not rs: return None
        return dict(n=len(rs), median_nn=float(np.median([r['median_nn'] for r in rs])), frac_within_010=float(np.mean([r['frac_within']['m010'] for r in rs])), frac_within_025=float(np.mean([r['frac_within']['m025'] for r in rs])), frac_within_050=float(np.mean([r['frac_within']['m050'] for r in rs])), frac_within_100=float(np.mean([r['frac_within']['m100'] for r in rs])),
                    rec_pts_near_goal_median=float(np.median([r['rec_pts_within_0p5m_of_goal_centre'] for r in rs])), agent_goal_dist_median=float(np.median([r['agent_goal_dist'] for r in rs])), n_rec_total_median=float(np.median([r['n_rec_total'] for r in rs])))
    res = dict(args=vars(a), onr=summ([r for r in rows if r['cls'] == 'observed_not_reconstructed']), matched=summ([r for r in rows if r['cls'] == 'observed_and_reconstructed']), onr_by_goal={g: summ([r for r in rows if r['cls'] == 'observed_not_reconstructed' and r['goal'] == g]) for g in sorted(set(r['goal'] for r in rows))}, rows=rows)
    json.dump(res, open(a.out, 'w'), indent=1, default=float); print(json.dumps({k: res[k] for k in ('onr', 'matched', 'onr_by_goal')}, indent=1, default=float))


if __name__ == '__main__':
    main()
