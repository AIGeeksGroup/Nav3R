import glob, json, re
from pathlib import Path
import numpy as np
P = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
M = P / 'bare_memfix_capture_train600_20260921_r1'
fs = sorted(glob.glob(str(M / 'runs/*/clouds/*.npz')))
print('n capture clouds', len(fs))
z = np.load(fs[0]); print('CAPTURE keys', {k: (z[k].shape, str(z[k].dtype)) for k in z.files})
for k in z.files:
    if z[k].ndim == 0: print('  ', k, z[k])
sizes = []
for f in fs[::40][:200]:
    z = np.load(f)
    k = [k for k in z.files if z[k].ndim == 2 and z[k].shape[1] == 3][0]
    sizes.append(len(z[k]))
sizes = np.array(sizes); print('global map sizes (sample of %d): min %d median %d max %d; frac >= 131000: %.3f' % (len(sizes), sizes.min(), np.median(sizes), sizes.max(), (sizes >= 131000).mean()))
q = sorted(glob.glob(str(M / 'prepared/*.npz')))[:1]
if q:
    y = np.load(q[0]); print('PREPARED keys', {k: (y[k].shape, str(y[k].dtype)) for k in y.files})
