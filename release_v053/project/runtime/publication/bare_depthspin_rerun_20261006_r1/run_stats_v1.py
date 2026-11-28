import json, glob
s = json.load(open('scheduler_status.json')); j = s['jobs']
print('v2 jobs', len(j), 'nonzero_exit', sum(1 for x in j if x.get('exit_code')), 'oom_requeued', s.get('oom_requeued'), 'fatal', sum(1 for x in j if x.get('fatal')))
v1 = json.load(open('scheduler_status_v1_final.json')); print('v1 jobs', len(v1['jobs']))
fails = []
for f in glob.glob('runs/*_chunk*/completion.json'):
    c = json.load(open(f))
    if c.get('exit_code') or c.get('missing_indices'): fails.append((f.split('/')[1], c.get('exit_code'), len(c.get('missing_indices') or [])))
print('failed shards (all time)', len(fails), fails)
c = json.load(open('package_config.json')); print('config history:'); [print(' ', h['t'], h['note'][:110]) for h in c.get('config_history', [])]
