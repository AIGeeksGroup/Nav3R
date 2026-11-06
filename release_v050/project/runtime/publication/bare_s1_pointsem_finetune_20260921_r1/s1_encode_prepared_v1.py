"""S1 step 2: encode prepared clouds with a (fine-tuned) point encoder into the encoded_*.npz format used by the R1
pipeline (r1_proposal_analysis_v1 / r1_train_verifier_v1 / r1_apply_verifier_v1 / r1_e7_union_v1), i.e. per-point
features in the worker's high-res cache order (Morton) with every label array permuted to FEATURE order (aligned=True).
Instance ids are re-attached from the GT replay clouds (nearest neighbour <= 0.10 m).
Usage: --prepared DIR --gt-root DIR --out DIR [--backbone-state PT] [--shard K --nshards N]
"""
import argparse, glob, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
CODE = R / 'staging/recon_fix_20260920/code'
sys.path[:0] = [str(R / 'ptv3/sonata'), str(CODE)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--prepared', required=True); ap.add_argument('--gt-root', required=True); ap.add_argument('--out', required=True); ap.add_argument('--backbone-state', default='')
    ap.add_argument('--sonata', default=str(R / 'ptv3/checkpoints/sonata.pth')); ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder, numpy_ptv3_to_torch
    device = torch.device('cuda')
    enc = PTV3TokenEncoder.from_sonata_pretrained(checkpoint=a.sonata, download_root=str(Path(a.sonata).parent), hidden_size=768, num_tokens=64, freeze_backbone=True, enable_flash=False, patch_size=128, shuffle_orders=False,
                                                  deterministic_inference_seed=20260805, initial_fusion_scale=0.01, retain_high_resolution_cache=True).to(device).eval()
    if a.backbone_state:
        enc.backbone.load_state_dict(torch.load(a.backbone_state, map_location='cpu', weights_only=False)['state']); print('loaded fine-tuned backbone', a.backbone_state, flush=True)
    files = sorted(glob.glob(a.prepared + '/*.npz')); files = [f for k, f in enumerate(files) if k % a.nshards == a.shard]
    if a.limit: files = files[:a.limit]
    t0 = time.time(); n_ok = 0; n_skip = 0
    for f in files:
        name = os.path.basename(f)[:-4]; dst = out / f'encoded_{name}.npz'
        if dst.exists(): n_ok += 1; continue
        z = np.load(f); ident, dec = name.rsplit('_', 1); gtp = Path(a.gt_root) / f'{ident}_{dec}.npz'
        if not gtp.exists(): n_skip += 1; continue
        point = {k: z[k] for k in ('coord', 'grid_coord', 'feat', 'batch', 'offset', 'confidence', 'confidence_feature', 'agent_coord')}
        with torch.inference_mode():
            cache = enc.encode_frozen_backbone(numpy_ptv3_to_torch(point, device=device))
        feat = cache['highres_backbone_features'].float().cpu().numpy(); locs = cache['highres_point_locs'].float().cpu().numpy()
        A = z['agent_coord'].astype(np.float32)
        if len(feat) != len(A): n_skip += 1; print('length mismatch', name, len(feat), len(A), flush=True); continue
        d_m, perm = cKDTree(A).query(locs, k=1)
        if not (float(d_m.max()) < 1e-3 and len(np.unique(perm)) == len(perm)): n_skip += 1; print('alignment failure', name, float(d_m.max()), flush=True); continue
        g = np.load(gtp); gt_xyz = g['xyz_rel_fp16'].astype(np.float32) + g['origin']; gt_inst = g['instance']
        world = z['world_xyz'].astype(np.float32)[perm]
        d, j = cKDTree(gt_xyz).query(world, k=1, distance_upper_bound=0.10)
        inst = np.where(np.isfinite(d), gt_inst[np.minimum(j, len(gt_inst) - 1)], -1).astype(np.int32)
        targets = set(int(t) for t in g['targets'])
        np.savez_compressed(dst, feat=feat.astype(np.float16), agent_coord=locs.astype(np.float32), world_xyz=world, gt_instance=inst, gt_category=z['label'][perm].astype(np.int16), is_target_instance=z['is_target'][perm],
                            nn_dist=np.where(np.isfinite(d), d, -1).astype(np.float16), targets=np.asarray(sorted(targets), np.int32), goal_category=z['goal_category'], scene=z['scene'],
                            query_locs_mtu3d=z['query_locs_mtu3d'], real_obj_mask=z['real_obj_mask'], reference_pose_c2w_opengl=z['reference_pose_c2w_opengl'], baseline_ground_logits=z['baseline_ground_logits'],
                            aligned=np.array(True), feat_to_input=perm.astype(np.int32), match_dmax=np.float32(d_m.max()), backbone_state=np.array(a.backbone_state))
        n_ok += 1
        if n_ok % 100 == 0: print(json.dumps(dict(done=n_ok, skipped=n_skip, t=round(time.time() - t0))), flush=True)
    json.dump(dict(done=n_ok, skipped=n_skip, seconds=time.time() - t0, backbone_state=a.backbone_state), open(out / f'done_{a.shard:02d}.json', 'w')); print('done', n_ok, 'skipped', n_skip)


if __name__ == '__main__':
    main()
