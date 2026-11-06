import glob, json
from pathlib import Path
import numpy as np
P = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
f = sorted(glob.glob(str(P / 'bare_memfix_capture_train600_20260921_r1/encoded_ft_e2/encoded_*.npz')))[100]
z = np.load(f)
print('ENC', {k: (z[k].shape, str(z[k].dtype)) for k in z.files})
G = P / 'bare_train_semantic_labels_20260920_r1/gt_clouds/train'
print('GT dir', sorted(p.name for p in G.iterdir())[:8], len(list(G.iterdir())))
idx = sorted(G.glob('index_*.jsonl'))[0]
print('INDEX line', open(idx).readline()[:600])
