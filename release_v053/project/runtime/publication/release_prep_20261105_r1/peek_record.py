"""Read-only: field names of one Nav3R closed-loop record, focusing on point-update and depth-error fields."""
import glob, json
PUB = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication'
f = sorted(glob.glob(PUB + '/bare_redo_closedloop_e1p1_20261008_r1/runs/e1p1_chunk*/rollout/records_*.jsonl'))[0]
r = json.loads(open(f).readline())
print('top keys', sorted(r.keys())[:90])
tr = r['action_trace']
print('trace len', len(tr), 'keys', sorted(tr[0].keys())[:40])
seen = set()
for a in tr:
    for key in ('navigation_point_update', 'initial_scan_point_update', 'point_update'):
        u = a.get(key)
        if isinstance(u, dict):
            z = u.get('zplusm_runtime') or {}
            sig = tuple(sorted(z.keys()))
            if sig not in seen:
                seen.add(sig)
                print(key, 'update keys', sorted(u.keys())[:24])
                print('  z keys', list(sig)[:60])
                print('  sample', {k: z[k] for k in list(sig) if any(s in k for s in ('error', 'median', 'p90', 'accepted', 'gate'))})
    if len(seen) >= 3:
        break
ks = [k for k in r if 'update' in k or 'scan' in k]
print({k: (r[k] if not isinstance(r[k], (list, dict)) else type(r[k]).__name__) for k in ks})
