"""Operational change (not protocol): raise per-GPU job caps of bare_navfix_rerun_20261005_r1 from 5/0/5/5 to 6/0/8/8
(GPUs 6/7 ran at ~28 GB / 10-20 % util with 5 mostly-bare jobs).  Appends a config_history entry.  Usage: <package_config.json>"""
import json, os, sys, time
p = sys.argv[1]; c = json.load(open(p))
assert c['max_point_jobs_per_gpu'] == {'4': 5, '5': 0, '6': 5, '7': 5}, c['max_point_jobs_per_gpu']
old = dict(c['max_point_jobs_per_gpu']); c['max_point_jobs_per_gpu'] = {'4': 6, '5': 0, '6': 8, '7': 8}
c.setdefault('config_history', []).append(dict(t=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), old_caps=old, new_caps=c['max_point_jobs_per_gpu'],
                                               reason='GPUs 6/7 underutilised (~28 GB, 10-20% util) with 5 mostly-bare jobs; GPU-utilisation policy; scheduler restarted, in-flight shards kept'))
t = p + '.tmp'; json.dump(c, open(t, 'w'), indent=2); os.replace(t, p); print('caps', old, '->', c['max_point_jobs_per_gpu'])
