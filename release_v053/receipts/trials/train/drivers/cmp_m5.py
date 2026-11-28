"""compare a sample m5 replay (jsonl shards) with the frozen shards: same row keys, map-policy shas, and numeric fields."""
import collections, glob, json, sys


def load(d):
    rows = {}
    for f in sorted(glob.glob(d + '/shard_*.jsonl')):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                rows[(r.get('identity'), r.get('decision'), r.get('policy'))] = r
    return rows


a = load(sys.argv[1]); b = load(sys.argv[2])
print('trial rows', len(a), 'frozen rows', len(b), 'trial keys found in frozen', sum(k in b for k in a))
if a:
    k0 = next(iter(a)); print('row fields', sorted(a[k0].keys())[:40])
same = collections.Counter(); diff = collections.Counter(); worst = {}
for k, x in a.items():
    y = b.get(k)
    if y is None: continue
    for f in x:
        if f in ('run_id', 'seconds', 't_encode', 't_prepare', 't_p1', 't_protect', 'wall'): continue
        if x[f] == y.get(f): same[f] += 1
        else:
            diff[f] += 1
            if isinstance(x[f], (int, float)) and isinstance(y.get(f), (int, float)): worst[f] = max(worst.get(f, 0.0), abs(x[f] - y[f]))
print('fields fully equal', sorted(f for f in same if f not in diff)[:40])
print('fields with diffs', diff.most_common(20))
print('worst abs', sorted(worst.items(), key=lambda t: -t[1])[:12])
