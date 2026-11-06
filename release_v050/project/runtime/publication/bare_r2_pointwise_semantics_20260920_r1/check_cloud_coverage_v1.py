"""Read-only: per episode, number of decisions in the record vs cloud files captured / encoded (successes vs failures)."""
import glob, json, os, sys, collections
cap, enc = sys.argv[1], sys.argv[2]
clouds = collections.defaultdict(set)
for f in glob.glob(cap + '/*/clouds/*.npz'):
    b = os.path.basename(f)[:-4]; i, d = b.rsplit('_', 1); clouds[i].add(int(d))
encd = collections.defaultdict(set)
for f in glob.glob(enc + '/encoded_*.npz'):
    b = os.path.basename(f)[len('encoded_'):-4]; i, d = b.rsplit('_', 1); encd[i].add(int(d))
stats = collections.Counter(); ex = []
for f in glob.glob(cap + '/*/rollout/records_*.jsonl'):
    for l in open(f):
        if not l.strip() or not l.endswith('\n'): continue
        r = json.loads(l)
        if r.get('status') != 'complete': continue
        i = r['identity_sha256']; n = len(r['decision_trace']); c = clouds.get(i, set()); e = encd.get(i, set())
        full = all(k in c for k in range(n)); allbutlast = all(k in c for k in range(n - 1)); efull = all(k in e for k in range(n)); eabl = all(k in e for k in range(n - 1))
        key = 'success' if r['success'] >= 0.5 else 'failure'
        stats[(key, 'n')] += 1; stats[(key, 'clouds_full')] += full; stats[(key, 'clouds_all_but_last')] += allbutlast; stats[(key, 'encoded_full')] += efull; stats[(key, 'encoded_all_but_last')] += eabl
        if key == 'success' and not full and len(ex) < 5: ex.append((i[:10], n, sorted(c)[:3], sorted(c)[-3:], len(c)))
for k in sorted(stats): print(k, stats[k])
print('examples success not full:', ex)
