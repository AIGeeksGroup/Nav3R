"""D2 follow-up 2 (root cause of 'target not in cloud' sub-classes A2 lost / A3 never kept): diagnosis only, read-only.
The deployed memory: cumulative ZPlusM map, 0.03 m voxels, cap 131,072 voxels, LRU eviction (memfix); PTv3 input = map
points within max_range_m = 12 m of the agent above the 5th confidence percentile (0.02 m grid, cap 131,072, uniform
over-cap).  For every class-A state of d2_absent_anatomy_v1 this script uses the GT replay cloud of that decision (GT
target instance points, world frame) and the RAW captured global map of that decision (before the PTv3 range/confidence
filter) to measure
  map_near     global-map points within 0.10 m of a GT target point (does the MAP still hold the target?)
  dist_tgt     distance from the camera (reference pose) to the nearest GT target point (12 m PTv3 range)
  map_full     global map at the 131,072 cap
  age_near     median 'age' (steps since last observed) of the map points near the target
and splits A2 / A3 into
  evicted_or_absent_in_map   map_near < 50                      (LRU eviction for A2 / never reconstructed for A3)
  out_of_range               map_near >= 50 and dist_tgt > 12 m (still in the map, cut by the PTv3 12 m range)
  filtered_in_range          map_near >= 50 and dist_tgt <= 12 m (in map and range -> confidence filter / labelling)
For A2 it also checks the EARLIER decision with the most target points: map size then and now.
Writes runs/d2_absent_anatomy_v2.json.  mtu3d env, CPU.
"""
import collections, glob, json, os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'
U = P / 'bare_und_improve_20261001_r1'
T = P / 'bare_paper_metrics_20260929_r1'
L = P / 'bare_train_semantic_labels_20260920_r1'
SETS = {'train': dict(clouds=P / 'bare_memfix_capture_train600_20260921_r1/runs', gt=L / 'gt_clouds/train'),
        'val36': dict(clouds=P / 'bare_memfix_capture_val36_20260921_r1/runs', gt=L / 'gt_clouds/val'),
        'e7x': dict(clouds=P / 'bare_e7x_capture_lru_20260929_r1/runs', gt=T / 'e7x_gt_clouds_val')}
CAP = 131072; RANGE = 12.0


def main():
    v1 = json.load(open(U / 'runs/d2_absent_anatomy_v1.json'))['rows']
    res = {}; allrows = {}
    for name, cfg in SETS.items():
        paths = {os.path.basename(f)[:-4]: f for f in glob.glob(str(cfg['clouds'] / '*/clouds/*.npz'))}
        rows = []; skipped = collections.Counter()
        for x in v1[name]:
            if x.get('a_cls') not in ('A2_lost', 'A3_never_kept', 'A1_weak_sighting'):
                continue
            ident, d = x['key'].rsplit(':', 1); base = '%s_%04d' % (ident, int(d))
            if base not in paths:
                skipped['no_capture'] += 1; continue
            g = np.load(cfg['gt'] / (base + '.npz')); gxyz = g['xyz_rel_fp16'].astype(np.float32) + g['origin']; gt = np.isin(g['instance'], g['targets'])
            c = np.load(paths[base]); mp = c['points_world'].astype(np.float32); cam = c['reference_pose_c2w_opengl'][:3, 3]
            y = dict(key=x['key'], category=x['category'], a_cls=x['a_cls'], idhead_wrong=x['idhead_wrong'], gt_tgt=x['gt_tgt'], map_size=int(len(mp)), map_full=bool(len(mp) >= CAP))
            if gt.sum() == 0:
                y.update(map_near=0, dist_tgt=None); rows.append(y); continue
            tg = gxyz[gt]; dd, _ = cKDTree(tg).query(mp, k=1, distance_upper_bound=0.10); near = np.isfinite(dd)
            y['map_near'] = int(near.sum()); y['dist_tgt'] = float(np.linalg.norm(tg - cam, axis=1).min())
            y['age_near'] = float(np.median(c['age'][near].astype(np.float32))) if near.any() else None
            y['age_map_median'] = float(np.median(c['age'].astype(np.float32)))
            if x['a_cls'] in ('A2_lost', 'A3_never_kept'):
                if y['map_near'] < 50:
                    y['why'] = 'evicted_or_absent_in_map'
                elif y['dist_tgt'] > RANGE:
                    y['why'] = 'out_of_range'
                else:
                    y['why'] = 'filtered_in_range'
            rows.append(y)
        def split(rs):
            cc = collections.Counter(r.get('why') for r in rs); n = len(rs)
            return dict(n=n, counts=dict(cc), frac={k: round(v / max(n, 1), 3) for k, v in cc.items()},
                        map_full=round(float(np.mean([r['map_full'] for r in rs])), 3) if rs else None,
                        median_dist=round(float(np.median([r['dist_tgt'] for r in rs if r['dist_tgt'] is not None])), 2) if rs else None)
        s = dict(skipped=dict(skipped))
        for k in ('A2_lost', 'A3_never_kept'):
            s[k] = dict(all=split([r for r in rows if r['a_cls'] == k]), idhead_wrong=split([r for r in rows if r['a_cls'] == k and r['idhead_wrong']]))
        a1 = [r for r in rows if r['a_cls'] == 'A1_weak_sighting' and r['dist_tgt'] is not None]
        s['A1_weak_sighting'] = dict(n=len([r for r in rows if r['a_cls'] == 'A1_weak_sighting']), with_gt_points=len(a1))
        res[name] = s; allrows[name] = rows
        print('\n== %s (skipped %s)' % (name, dict(skipped)), flush=True)
        for k in ('A2_lost', 'A3_never_kept'):
            print('  %-14s all %s' % (k, json.dumps(s[k]['all'])))
            print('  %-14s idhead-wrong %s' % ('', json.dumps(s[k]['idhead_wrong'])))
        ev = [r for r in rows if r.get('why') == 'evicted_or_absent_in_map' and r['a_cls'] == 'A2_lost']
        if ev:
            print('  A2 evicted: map full %.3f, median map-age %.0f steps, median dist to target %.1f m' % (np.mean([r['map_full'] for r in ev]), np.median([r['age_map_median'] for r in ev]), np.median([r['dist_tgt'] for r in ev])))
    json.dump(dict(summary=res, rows=allrows), open(U / 'runs/d2_absent_anatomy_v2.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
