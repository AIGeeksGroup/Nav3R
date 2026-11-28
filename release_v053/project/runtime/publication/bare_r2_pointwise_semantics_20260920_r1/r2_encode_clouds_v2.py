"""R2 step 1 (v2 = v1 + label-order fix): encode captured global reconstruction clouds with the FROZEN Sonata/PTv3 backbone exactly as the worker
does (same preprocess config, reference-agent frame, encoder settings), and attach GT semantic labels from the GT
replay clouds by nearest neighbour (<= 0.10 m; farther points labelled -1 = ignore).

v2 FIX: the frozen-backbone cache returns high-res features in a Morton permutation of the prepared input (restored_order);
v1 saved world_xyz / labels in input order -> misaligned.  v2 recovers the permutation by exact matching of
highres_point_locs against prepared['agent_coord'] and stores every per-point array in FEATURE order (aligned=True).
Per decision file -> encoded_<identity>_<decision>.npz with: feat (N,1088 fp16), agent_coord (N,3 fp32, x-right /
y-forward / z-up, camera at origin), world_xyz (N,3), gt_instance (N,), gt_category_id (N, from the scene's
semantic.txt -> a fixed 6-goal-category + other mapping), nn_dist (N,), targets, goal category, candidate boxes.
mtu3d env (torch + sonata).  Usage: --capture-root DIR --gt-root DIR --out DIR --shard K --nshards N
"""
import argparse, glob, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
CODE = R / 'staging/bare_frame_20260918/code'
sys.path[:0] = [str(R / 'ptv3/sonata'), str(CODE)]
GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']
# HM3D semantic category names -> goal category (same mapping family as the official ObjectNav category sets)
NAME_MAP = {'bed': 'bed', 'chair': 'chair', 'armchair': 'chair', 'office chair': 'chair', 'dining chair': 'chair', 'stool': None, 'plant': 'plant', 'potted plant': 'plant', 'houseplant': 'plant',
            'sofa': 'sofa', 'couch': 'sofa', 'l-shaped sofa': 'sofa', 'sofa chair': 'sofa', 'toilet': 'toilet', 'tv': 'tv_monitor', 'television': 'tv_monitor', 'tv monitor': 'tv_monitor', 'monitor': 'tv_monitor', 'wall tv': 'tv_monitor', 'led tv': 'tv_monitor', 'tv stand': None}


def cat_id(name):
    n = name.lower().strip()
    if n in NAME_MAP: return GOAL_CATS.index(NAME_MAP[n]) if NAME_MAP[n] else len(GOAL_CATS)
    for k, v in NAME_MAP.items():
        if v and (n == k or n.endswith(' ' + k) or n.startswith(k + ' ')): return GOAL_CATS.index(v)
    return len(GOAL_CATS)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--capture-root', required=True); ap.add_argument('--gt-root', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--sonata', default=str(R / 'ptv3/checkpoints/sonata.pth')); ap.add_argument('--split', default='train')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder, numpy_ptv3_to_torch
    from nav3r.integration.sonata_bridge import prepare_sonata_from_sim3_aligned_navr1_package
    from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
    device = torch.device('cuda')
    enc = PTV3TokenEncoder.from_sonata_pretrained(checkpoint=a.sonata, download_root=str(Path(a.sonata).parent), hidden_size=768, num_tokens=64, freeze_backbone=True, enable_flash=False, patch_size=128, shuffle_orders=False,
                                                  deterministic_inference_seed=20260805, initial_fusion_scale=0.01, retain_high_resolution_cache=True).to(device).eval()
    preprocess = PTV3PreprocessConfig(grid_size_m=0.02, max_points=131_072, min_points=128, min_confidence=1.0e-5, confidence_percentile=25.0, max_range_m=12.0)
    files = sorted(glob.glob(a.capture_root + '/*/clouds/*.npz'))
    files = [f for k, f in enumerate(files) if k % a.nshards == a.shard]
    if a.limit: files = files[:a.limit]
    from scipy.spatial import cKDTree
    cat_tables = {}; t0 = time.time(); n_ok = 0; n_skip = 0
    ident_scene = {}
    for idx in glob.glob(a.gt_root + '/index_*.jsonl'):
        for l in open(idx):
            row = json.loads(l); ident_scene[row['identity']] = row['scene']
    for f in files:
        name = os.path.basename(f)[:-4]; dst = out / f'encoded_{name}.npz'
        if dst.exists(): n_ok += 1; continue
        ident, dec = name.rsplit('_', 1)
        gt_path = Path(a.gt_root) / f'{ident}_{dec}.npz'
        if not gt_path.exists(): n_skip += 1; continue
        z = np.load(f); g = np.load(gt_path)
        package = {'point_cloud_world': z['points_world'], 'point_colors_uint8': z['colors_uint8'], 'point_confidence': z['confidence'].astype(np.float32), 'point_observation_count': z['observation_count'].astype(np.float32), 'point_age': z['age'].astype(np.float32)}
        prepared = prepare_sonata_from_sim3_aligned_navr1_package(package, sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32), reference_camera_c2w_opengl=z['reference_pose_c2w_opengl'], config=preprocess, normal_neighbors=16)
        src = np.asarray(prepared['source_indices'], np.int64); world = z['points_world'][src]
        with torch.inference_mode():
            cache = enc.encode_frozen_backbone(numpy_ptv3_to_torch(prepared, device=device))
        feat = cache['highres_backbone_features'].float().cpu().numpy(); locs = cache['highres_point_locs'].float().cpu().numpy()
        if len(feat) != len(src):
            n_skip += 1; print('length mismatch', name, len(feat), len(src), flush=True); continue
        # v2: features are in Morton order (restored_order); recover feature-row -> input-row by exact coordinate match
        A = np.asarray(prepared['agent_coord'], np.float32); d_m, perm = cKDTree(A).query(locs, k=1)
        if not (float(d_m.max()) < 1e-3 and len(np.unique(perm)) == len(perm)):
            n_skip += 1; print('alignment failure', name, float(d_m.max()), flush=True); continue
        world = world[perm]
        gt_xyz = g['xyz_rel_fp16'].astype(np.float32) + g['origin']; gt_inst = g['instance']
        tree = cKDTree(gt_xyz); d, j = tree.query(world, k=1, distance_upper_bound=0.10)
        inst = np.where(np.isfinite(d), gt_inst[np.minimum(j, len(gt_inst) - 1)], -1).astype(np.int32)
        scene = ident_scene.get(ident)
        if scene is None: n_skip += 1; continue
        if scene not in cat_tables:
            # authoritative goal-category instances: the official ObjectNav goals_by_category of this scene (all 6 categories);
            # every other semantic id -> 'other'.  (Name matching is not used: 'toilet paper', 'bed table' etc. would leak.)
            import gzip as _gz
            cf = R / f'objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2/{a.split}/content/{scene}.json.gz'
            content = json.loads(_gz.open(cf, 'rt').read()); table = {}
            for key, goals in content['goals_by_category'].items():
                cat = key.split('.basis.glb_', 1)[1]
                if cat in GOAL_CATS:
                    for goal in goals: table[int(goal['object_id'])] = GOAL_CATS.index(cat)
            cat_tables[scene] = table
        table = cat_tables[scene]; cat = np.array([table.get(int(i), len(GOAL_CATS)) if i >= 0 else -1 for i in inst], np.int16)
        targets = set(int(t) for t in g['targets']); is_target = np.isin(inst, list(targets))
        np.savez_compressed(dst, feat=feat.astype(np.float16), agent_coord=locs.astype(np.float32), world_xyz=world.astype(np.float32), gt_instance=inst, gt_category=cat, is_target_instance=is_target,
                            nn_dist=np.where(np.isfinite(d), d, -1).astype(np.float16), targets=np.asarray(sorted(targets), np.int32), goal_category=z['goal_category'], scene=np.array(scene),
                            query_locs_mtu3d=z['query_locs_mtu3d'], real_obj_mask=z['real_obj_mask'], reference_pose_c2w_opengl=z['reference_pose_c2w_opengl'], baseline_ground_logits=z['baseline_ground_logits'],
                            aligned=np.array(True), feat_to_input=perm.astype(np.int32), match_dmax=np.float32(d_m.max()))
        n_ok += 1
        if n_ok % 50 == 0: print(json.dumps(dict(done=n_ok, skipped=n_skip, t=round(time.time() - t0))), flush=True)
    json.dump(dict(done=n_ok, skipped=n_skip, seconds=time.time() - t0), open(out / f'done_{a.shard:02d}.json', 'w')); print('done', n_ok, 'skipped', n_skip)


if __name__ == '__main__':
    main()
