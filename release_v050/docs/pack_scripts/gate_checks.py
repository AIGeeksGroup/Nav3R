"""Compare the restored run with the original traced run step by step, and check the whole static closure against the restored tree."""
import csv, glob, json, os, sys
W, R = sys.argv[1:3]
REST = R + '/restore_test/root'
g = REST + '/runtime/publication/release_gate_r1'; t = R + '/wipe_audit/trace_nav_r1'
def rec(d):
    return [json.loads(l) for l in open(glob.glob(d + '/rollout/records_*.jsonl')[0])]
a, b = rec(g), rec(t)
print('records', len(a), len(b))
x, y = a[0], b[0]
skip = ('record', 'path', 'time', 'duration', 'elapsed', 'seconds', 'pid', 'host', 'wall', 'dir', 'file', 'sha', 'started', 'finished', 'log')
diff = [k for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k)]
print('top-level keys', len(x), 'differing', len(diff))
print('differing keys', diff[:30])
for k in ('success', 'spl', 'steps', 'num_steps', 'decisions', 'collisions', 'final_dtg_m', 'stop_called'):
    if k in x: print(' ', k, x[k], y.get(k))
acts = [k for k in x if 'action' in k.lower() and isinstance(x[k], list)]
for k in acts[:6]:
    print('  list', k, len(x[k]), 'identical', x[k] == y.get(k))
for name in ('actual_execution_audit.jsonl', 'navfix_navmesh_audit.jsonl', 'depthspin_depth_audit.jsonl'):
    p, q = open(g + '/' + name).read().splitlines(), open(t + '/' + name).read().splitlines()
    same = sum(1 for u, v in zip(p, q) if u == v)
    print(' ', name, 'lines', len(p), len(q), 'identical lines', same)
miss = []; links = 0; n = 0; byg = {}
for r in csv.DictReader(open(sys.argv[3], encoding='utf-8'), delimiter='\t'):
    p = r['path']
    if '__pycache__' in p or p.endswith('.pyc'):
        continue
    n += 1
    d = os.path.join(REST, p)
    if os.path.islink(d) and os.readlink(d).startswith('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/_orig/'):
        links += 1
    elif not os.path.lexists(d):
        miss.append((p, r['groups'][:40], r['bytes']))
print('closure files', n, 'external links', links, 'missing', len(miss))
for m in miss[:25]:
    print('   ', m)
