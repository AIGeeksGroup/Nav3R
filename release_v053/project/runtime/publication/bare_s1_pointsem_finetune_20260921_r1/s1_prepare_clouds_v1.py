"""S1 step 0: precompute Sonata inputs + per-point semantic labels for fine-tuning the point encoder.

For every captured decision cloud (fixed geometry, F-B) the EXACT worker preprocessing is applied
(prepare_sonata_from_sim3_aligned_navr1_package with the worker's PTV3PreprocessConfig, normals with 16 neighbours,
reference-agent frame), and per-point labels are attached in INPUT order from the GT semantic replay clouds
(nearest neighbour <= 0.10 m; farther points -1 = ignore; 6 goal categories from the official goals_by_category table
of the scene, everything else 'other' = 6).  Output: one uncompressed npz per cloud with coord / grid_coord / feat /
batch / offset / confidence / confidence_feature / agent_coord / source_indices / label / is_target / goal_category.
CPU only (mtu3d env), multiprocessing.  Usage: --capture-root DIR --gt-root DIR --out DIR --split train|val [--procs 24]
"""
import argparse, glob, gzip, json, os, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
CODE = R / 'staging/recon_fix_20260920/code'
GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']
_G = {}


def _init(gt_root, split):
    sys.path[:0] = [str(R / 'ptv3/sonata'), str(CODE)]
    from nav3r.integration.sonata_bridge import prepare_sonata_from_sim3_aligned_navr1_package
    from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
    _G['prepare'] = prepare_sonata_from_sim3_aligned_navr1_package
    _G['cfg'] = PTV3PreprocessConfig(grid_size_m=0.02, max_points=131_072, min_points=128, min_confidence=1.0e-5, confidence_percentile=25.0, max_range_m=12.0)
    _G['gt_root'] = gt_root; _G['split'] = split; _G['tables'] = {}
    m = {}
    for f in glob.glob(gt_root + '/index_*.jsonl'):
        for l in open(f):
            r = json.loads(l); m[r['identity']] = r['scene']
    _G['ident_scene'] = m


def _table(scene):
    if scene not in _G['tables']:
        cf = R / f"objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2/{_G['split']}/content/{scene}.json.gz"
        content = json.loads(gzip.open(cf, 'rt').read()); table = {}
        for key, goals in content['goals_by_category'].items():
            cat = key.split('.basis.glb_', 1)[1]
            if cat in GOAL_CATS:
                for goal in goals: table[int(goal['object_id'])] = GOAL_CATS.index(cat)
        _G['tables'][scene] = table
    return _G['tables'][scene]


def one(job):
    f, out = job
    name = os.path.basename(f)[:-4]; dst = Path(out) / f'{name}.npz'
    if dst.exists(): return ('exists', name)
    ident, dec = name.rsplit('_', 1); gtp = Path(_G['gt_root']) / f'{ident}_{dec}.npz'
    if not gtp.exists(): return ('no_gt', name)
    scene = _G['ident_scene'].get(ident)
    if scene is None: return ('no_scene', name)
    try:
        from scipy.spatial import cKDTree
        z = np.load(f); g = np.load(gtp)
        package = {'point_cloud_world': z['points_world'], 'point_colors_uint8': z['colors_uint8'], 'point_confidence': z['confidence'].astype(np.float32), 'point_observation_count': z['observation_count'].astype(np.float32), 'point_age': z['age'].astype(np.float32)}
        prepared = _G['prepare'](package, sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32), reference_camera_c2w_opengl=z['reference_pose_c2w_opengl'], config=_G['cfg'], normal_neighbors=16)
        src = np.asarray(prepared['source_indices'], np.int64); world = z['points_world'][src].astype(np.float32)
        gt_xyz = g['xyz_rel_fp16'].astype(np.float32) + g['origin']; gt_inst = g['instance']
        d, j = cKDTree(gt_xyz).query(world, k=1, distance_upper_bound=0.10)
        inst = np.where(np.isfinite(d), gt_inst[np.minimum(j, len(gt_inst) - 1)], -1).astype(np.int32)
        table = _table(scene); label = np.array([table.get(int(i), 6) if i >= 0 else -1 for i in inst], np.int8)
        targets = set(int(t) for t in g['targets']); is_target = np.isin(inst, list(targets))
        np.savez(dst, coord=prepared['coord'].astype(np.float32), grid_coord=prepared['grid_coord'].astype(np.int32), feat=prepared['feat'].astype(np.float32), batch=prepared['batch'].astype(np.int64), offset=prepared['offset'].astype(np.int64),
                 confidence=prepared['confidence'].astype(np.float32), confidence_feature=prepared['confidence_feature'].astype(np.float32), agent_coord=prepared['agent_coord'].astype(np.float32), source_indices=src,
                 label=label, is_target=is_target, world_xyz=world, goal_category=z['goal_category'], scene=np.array(scene), identity=np.array(ident), decision=np.array(int(dec)),
                 reference_pose_c2w_opengl=z['reference_pose_c2w_opengl'].astype(np.float32), query_locs_mtu3d=z['query_locs_mtu3d'], real_obj_mask=z['real_obj_mask'], baseline_ground_logits=z['baseline_ground_logits'])
        return ('ok', name)
    except Exception as e:
        return ('error', f'{name}: {type(e).__name__}: {str(e)[:120]}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--capture-root', required=True); ap.add_argument('--gt-root', required=True); ap.add_argument('--out', required=True); ap.add_argument('--split', default='train'); ap.add_argument('--procs', type=int, default=24); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(a.capture_root + '/*/clouds/*.npz'))
    if a.limit: files = files[:a.limit]
    t0 = time.time(); stats = {}; errors = []
    with Pool(a.procs, initializer=_init, initargs=(a.gt_root, a.split)) as pool:
        for k, (st, msg) in enumerate(pool.imap_unordered(one, [(f, a.out) for f in files], chunksize=4)):
            stats[st] = stats.get(st, 0) + 1
            if st == 'error' and len(errors) < 10: errors.append(msg)
            if (k + 1) % 500 == 0: print(json.dumps(dict(done=k + 1, stats=stats, t=round(time.time() - t0))), flush=True)
    print(json.dumps(dict(files=len(files), stats=stats, seconds=round(time.time() - t0), errors=errors)))


if __name__ == '__main__':
    main()
