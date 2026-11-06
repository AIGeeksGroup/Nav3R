"""Repair for r2_encode_clouds_v1 outputs: the frozen-backbone cache returns high-res features in a Morton (Z-order)
permutation of the prepared input (PTV3TokenEncoder.encode_frozen_backbone, restored_order), while world_xyz / GT labels
were saved in the prepared INPUT order.  agent_coord (= highres_point_locs) IS in feature order, and the world -> agent
map is the exact rigid transform of sonata_bridge._prepare_sim3_aligned_ptv3_base:
    camera_gl = (p_world - t) @ R ;  agent = (x_gl, -z_gl, y_gl)
so the permutation is recovered by exact nearest-neighbour matching of T(world_xyz) against agent_coord.
Writes aligned_<name>.npz next to each encoded file with the label arrays in FEATURE order plus feat_to_input.
Read-only w.r.t. the encoded files.  mtu3d env.  Usage: python r2_realign_encoded_v1.py <encoded_dir> [--procs 16]
"""
import argparse, glob, os, json, time
import numpy as np
from multiprocessing import Pool
from scipy.spatial import cKDTree


def world_to_agent(world, pose):
    cam = (world - pose[:3, 3]) @ pose[:3, :3]
    return np.stack([cam[:, 0], -cam[:, 2], cam[:, 1]], axis=1).astype(np.float32)


def one(f):
    dst = os.path.join(os.path.dirname(f), 'aligned_' + os.path.basename(f)[len('encoded_'):])
    if os.path.exists(dst): return dict(file=f, status='exists')
    z = np.load(f)
    world = z['world_xyz'].astype(np.float32); B = z['agent_coord'].astype(np.float32); pose = z['reference_pose_c2w_opengl'].astype(np.float32)
    A = world_to_agent(world, pose)
    d, i = cKDTree(A).query(B, k=1)
    if not (len(np.unique(i)) == len(i) and float(d.max()) < 1e-3):
        return dict(file=f, status='FAIL', dmax=float(d.max()), unique=int(len(np.unique(i))), n=int(len(i)))
    np.savez_compressed(dst, feat_to_input=i.astype(np.int32), world_xyz=world[i], gt_instance=z['gt_instance'][i], gt_category=z['gt_category'][i],
                        is_target_instance=z['is_target_instance'][i], nn_dist=z['nn_dist'][i], match_dmax=np.float32(d.max()))
    return dict(file=f, status='ok', dmax=float(d.max()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('encoded'); ap.add_argument('--procs', type=int, default=16)
    a = ap.parse_args(); fs = sorted(glob.glob(a.encoded + '/encoded_*.npz')); t0 = time.time()
    with Pool(a.procs) as p: rows = p.map(one, fs, chunksize=4)
    st = {}
    for r in rows: st[r['status']] = st.get(r['status'], 0) + 1
    fails = [r for r in rows if r['status'] == 'FAIL']
    print(json.dumps(dict(files=len(fs), status=st, seconds=round(time.time() - t0), max_dmax=max([r.get('dmax', 0) for r in rows] or [0]), fails=fails[:5])))


if __name__ == '__main__':
    main()
