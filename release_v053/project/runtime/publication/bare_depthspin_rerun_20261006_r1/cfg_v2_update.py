import json, os, time, hashlib, calendar
p = 'package_config.json'; c = json.load(open(p))
c['job_mib'] = {'E1': 6000, 'head_q_dec': 6000, 'p3mh_M5t09': 13000}
c['margin_mib'] = 3072; c['other_window_s'] = 7200; c['max_retries'] = 3
c['other_floor_mib'] = {'4': 0, '5': 0, '6': 0, '7': 0}
c['max_point_jobs_per_gpu'] = {'4': 10, '5': 0, '6': 10, '7': 10}
c['code_sha256']['run_depthspin_v2.py'] = hashlib.sha256(open('run_depthspin_v2.py', 'rb').read()).hexdigest()
c.setdefault('config_history', []).append(dict(t=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), note='scheduler v2 (operational): 6 shards OOM-died under v1 (other user swings 0.5-62 GB/card); budget = total - 3 GB - other user peak over 2 h - accounted job_mib (E1 6000 / hqd 6000 / p3mh 13000, measured peaks 5.3 / 4.3 / 11.6 GB); OOM failures re-queued for missing indices only (max 3 retries); seeded other-user history with the 62 GB/card peak observed ~16:25 UTC'))
t = p + '.tmp'; json.dump(c, open(t, 'w'), indent=2); os.replace(t, p)
s = json.load(open('scheduler_status.json'))
seed_t = calendar.timegm(time.strptime('2026-10-06T16:25:00', '%Y-%m-%dT%H:%M:%S'))
s.setdefault('other_hist', {})
for g in ('4', '5', '6', '7'):
    s['other_hist'][g] = [[seed_t, 62000]]
print(c['job_mib'], c['margin_mib'], c['other_window_s'], c['code_sha256']['run_depthspin_v2.py'][:12], s['status'], s['active'])
json.dump(s, open('scheduler_status_v2_seed.json', 'w'))
