"""Check that inflow-capture decisions reproduce the original memfix train600 capture (same trajectory): per decision,
MTU3D baseline logits / candidate boxes / reference pose / map size equal the original cloud file."""
import glob, json, os, sys
from pathlib import Path
import numpy as np
P = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
K = P / 'bare_memhorizon_inflow_20261001_r1'; M = P / 'bare_memfix_capture_train600_20260921_r1'
orig = {os.path.basename(f)[:-4]: f for f in glob.glob(str(M / 'runs/*/clouds/*.npz'))}
rows = []
for f in sorted(glob.glob(str(K / sys.argv[1] / 'clouds/inflow_*.npz'))):
    base = os.path.basename(f)[len('inflow_'):-4]; z = np.load(f)
    if base not in orig: rows.append((base, 'no_original')); continue
    o = np.load(orig[base])
    ok = dict(logits=bool(np.array_equal(z['baseline_ground_logits'], o['baseline_ground_logits'])), pose=bool(np.allclose(z['reference_pose_c2w_opengl'], o['reference_pose_c2w_opengl'], atol=1e-5)),
              ql=bool(np.allclose(z['query_locs_mtu3d'], o['query_locs_mtu3d'], atol=1e-5)), map_count=(int(z['map_count']), int(len(o['points_world']))))
    rows.append((base[-8:], ok, int(z['update_counts'].sum()), len(z['update_steps'])))
for r in rows: print(r)
