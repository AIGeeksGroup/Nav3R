"""Compare every finished shard against its list: member count, tar and zstd exit codes, size. Read-only."""
import json, os, re, sys, collections
R = sys.argv[1]
s = json.load(open(R + '/lists/shards.json'))
bad = []; ok = collections.Counter(); raw = collections.Counter(); packed = collections.Counter(); wait = collections.Counter()
for x in s:
    d = f"{R}/log/t{x['tier']}.{x['shard']}.done"
    if not os.path.exists(d):
        d = f"{R}/log/{x['shard']}.done"
    if not os.path.exists(d):
        wait[x['tier']] += 1; continue
    t = open(d).read()
    m = dict(re.findall(r'(\w+)=(\d+)', t))
    if m.get('tar') != '0' or m.get('zstd') != '0' or int(m.get('got', -1)) != x['files']:
        bad.append((x['shard'], x['files'], t.strip()))
    ok[x['tier']] += 1; raw[x['tier']] += x['raw_bytes']; packed[x['tier']] += int(m.get('bytes', 0))
for t in sorted(ok):
    print(f'tier{t}: verified {ok[t]} shards raw {raw[t]/2**30:.2f} GiB packed {packed[t]/2**30:.2f} GiB ({packed[t]/1e9:.2f} GB)')
print('pending', dict(wait)); print('bad', len(bad)); print(*bad[:8], sep='\n')
for f in sorted(os.listdir(R + '/log')):
    if f.endswith('.done') and (f.startswith('physbench_envs') or f.startswith('home_') or f.startswith('symlinks')):
        print(f, open(R + '/log/' + f).read().strip())
e = [f for f in os.listdir(R + '/log') if f.endswith('.err') and os.path.getsize(R + '/log/' + f)]
print('non-empty err logs', len(e), e[:6])
