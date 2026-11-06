"""compare per-episode ok / n_points / label_hist / rollbacks of a trial prepare summary with the frozen one."""
import json, sys
mine = json.load(open(sys.argv[1])); frozen = {e['identity']: e for e in json.load(open(sys.argv[2]))['episodes']}
bad = 0; tot = dict(ok=0, n_points=0)
for e in sorted(mine['episodes'], key=lambda e: e['identity']):
    f = frozen[e['identity']]; same = {k: e[k] == f[k] for k in ('ok', 'n_points', 'label_hist', 'rollbacks', 'scene')}
    tot['ok'] += e['ok']; tot['n_points'] += e['n_points']
    if len(mine['episodes']) <= 30 or not all(same.values()):
        print(e['identity'][:12], e['scene'], 'clouds', e['ok'], 'points', e['n_points'], 'rollbacks', e['rollbacks'], 'ALL_EQUAL' if all(same.values()) else ('DIFF', same, e, f))
    bad += not all(same.values())
print(json.dumps(dict(episodes=len(mine['episodes']), mismatching_episodes=bad, totals=tot, summary_totals=mine['summary']['totals'], seconds=mine['summary']['seconds'], gb=round(mine['summary']['bytes_out'] / 2**30, 2))))
sys.exit(1 if bad else 0)
