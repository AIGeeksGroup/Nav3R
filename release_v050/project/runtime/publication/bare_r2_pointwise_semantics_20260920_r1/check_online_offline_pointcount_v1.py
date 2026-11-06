"""Read-only: does the offline encoder's point set equal the worker's online point_cache (highres_point_count saved in the
capture npz)?  Prints per-file counts for a sample and the match rate."""
import glob, os, sys, numpy as np
cap = sys.argv[1]; enc = sys.argv[2]
fs = sorted(glob.glob(enc + '/encoded_*.npz'))[::200][:15]
ok = 0; n = 0
for f in fs:
    name = os.path.basename(f)[len('encoded_'):]
    c = glob.glob(f'{cap}/*/clouds/{name}')
    if not c: continue
    z = np.load(c[0]); e = np.load(f); hp = int(z['highres_point_count']); ne = int(e['feat'].shape[0]); n += 1; ok += int(hp == ne)
    print(name[:16], 'online highres', hp, 'offline encoded', ne, 'points_world', len(z['points_world']))
print('match', ok, '/', n)
