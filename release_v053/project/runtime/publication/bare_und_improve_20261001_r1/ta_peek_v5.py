import glob, json
from pathlib import Path
import numpy as np
P = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
G = P / 'bare_train_semantic_labels_20260920_r1/gt_clouds/train'
f = sorted(G.glob('*.npz'))[5]
z = np.load(f); print(f.name, {k: (z[k].shape, str(z[k].dtype)) for k in z.files})
for k in z.files:
    if z[k].ndim == 0 or z[k].size < 8: print(' ', k, z[k])
e = P / 'bare_memfix_capture_train600_20260921_r1/encoded_ft_e2' / ('encoded_' + f.name)
if e.exists():
    y = np.load(e); print('enc match_dmax', y['match_dmax'], 'n', len(y['world_xyz']), 'tgt', int(y['is_target_instance'].sum()), 'nn_dist q', np.quantile(y['nn_dist'].astype(np.float32), [0.5, 0.9, 0.99]))
print([l for l in open(P / 'bare_train_semantic_labels_20260920_r1' / 'README.md')][:30] if (P / 'bare_train_semantic_labels_20260920_r1' / 'README.md').exists() else sorted(p.name for p in (P / 'bare_train_semantic_labels_20260920_r1').iterdir()))
