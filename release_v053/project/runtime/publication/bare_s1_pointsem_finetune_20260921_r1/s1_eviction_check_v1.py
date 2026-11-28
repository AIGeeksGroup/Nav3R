"""Is the missing goal evicted by the global confidence cap of CumulativeZPlusM (maximum_points=131072 at 3 cm voxels)?
For the ONR / matched decisions of onr_diag.json: the memory's confidence floor (= eviction threshold when at the cap), the
memory size, and — for matched decisions — the confidence of the points that lie on the goal (within 0.10 m of GT target
points).  If goal-point confidence typically falls below the floor of full memories, the cap evicts the goal.
Also: for every captured decision cloud of the 600 episodes, how often is the memory at the cap (n == 131072)?
CPU.  Usage: --onr onr_diag.json --capture-root DIR --gt-root DIR --out FILE
"""
import argparse, glob, json, os, collections
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--onr', required=True); ap.add_argument('--capture-root', required=True); ap.add_argument('--gt-root', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); onr = json.load(open(a.onr))
    cap = {os.path.basename(f)[:-4]: f for f in glob.glob(a.capture_root + '/*/clouds/*.npz')}
    rows = []
    for r in onr['rows']:
        name = f"{r['identity']}_{r['decision']:04d}"; z = np.load(cap[name]); g = np.load(Path(a.gt_root) / f'{name}.npz')
        conf = z['confidence'].astype(np.float32); P = z['points_world'].astype(np.float32)
        gt_xyz = g['xyz_rel_fp16'].astype(np.float32) + g['origin']; T = gt_xyz[np.isin(g['instance'], g['targets'])]
        row = dict(cls=r['cls'], goal=r['goal'], n=len(P), conf_min=float(conf.min()), conf_q05=float(np.quantile(conf, 0.05)), conf_q50=float(np.quantile(conf, 0.5)), at_cap=bool(len(P) >= 131072))
        if len(T):
            d, j = cKDTree(T).query(P, k=1, distance_upper_bound=0.10); on_goal = np.isfinite(d)
            row['n_on_goal'] = int(on_goal.sum()); row['goal_conf_q50'] = float(np.median(conf[on_goal])) if on_goal.any() else None; row['goal_conf_q10'] = float(np.quantile(conf[on_goal], 0.1)) if on_goal.any() else None
        rows.append(row)
    def summ(rs, k):
        v = [r[k] for r in rs if r.get(k) is not None]; return dict(n=len(v), median=float(np.median(v)), q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75))) if v else None
    onr_rows = [r for r in rows if r['cls'] == 'observed_not_reconstructed']; m_rows = [r for r in rows if r['cls'] == 'observed_and_reconstructed']
    res = dict(onr=dict(n=len(onr_rows), at_cap=float(np.mean([r['at_cap'] for r in onr_rows])), floor=summ(onr_rows, 'conf_min'), q05=summ(onr_rows, 'conf_q05'), q50=summ(onr_rows, 'conf_q50')),
               matched=dict(n=len(m_rows), at_cap=float(np.mean([r['at_cap'] for r in m_rows])), floor=summ(m_rows, 'conf_min'), q05=summ(m_rows, 'conf_q05'), q50=summ(m_rows, 'conf_q50'), goal_conf_q50=summ(m_rows, 'goal_conf_q50'), goal_conf_q10=summ(m_rows, 'goal_conf_q10'), n_on_goal=summ(m_rows, 'n_on_goal')),
               matched_by_goal={g: dict(goal_conf_q50=summ([r for r in m_rows if r['goal'] == g], 'goal_conf_q50'), floor=summ([r for r in m_rows if r['goal'] == g], 'conf_min')) for g in sorted(set(r['goal'] for r in m_rows))},
               onr_floor_by_goal={g: summ([r for r in onr_rows if r['goal'] == g], 'conf_min') for g in sorted(set(r['goal'] for r in onr_rows))})
    # cap prevalence over all captured decisions
    sizes = collections.Counter(); n_all = 0
    for name, f in list(cap.items()):
        n_all += 1
        try: n = len(np.load(f)['confidence'])
        except Exception: continue
        sizes['at_cap' if n >= 131072 else ('ge_100k' if n >= 100000 else 'lt_100k')] += 1
    res['cap_prevalence_all_decisions'] = dict(sizes); res['rows'] = rows
    json.dump(res, open(a.out, 'w'), indent=1, default=float); print(json.dumps({k: res[k] for k in res if k != 'rows'}, indent=1, default=float))


if __name__ == '__main__':
    main()
