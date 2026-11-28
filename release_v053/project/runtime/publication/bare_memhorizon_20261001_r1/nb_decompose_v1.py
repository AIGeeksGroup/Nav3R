"""Navigation-bottleneck decomposition of P3 + M5t09 half1 failures (dev half; diagnosis only).
Joins nb_visibility_v2 (goal visibility along the trajectory: NEVER / FAR_ONLY / IN_RANGE, with a 30 m GT depth) with the
closed-loop audits (P1 proposals / insertions / reasons per decision) and the episode record (STOP called or timeout).
Prints the failure mix and, for each class, what a fix would have to change:
  NEVER       exploration: the goal never entered the field of view (>= 50 px)
  FAR_ONLY    range: seen only beyond 5 m (sensor depth, MTU3D candidates and the point memory all stop at 5 m)
  IN_RANGE    recognition / commitment: visible within 5 m at some step; split by whether P1 ever proposed / inserted and by
              the closest goal depth in view.  Writes runs/nb_decompose_v1.json."""
import collections, glob, json, sys
from pathlib import Path
import numpy as np

P = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
A = P / 'bare_memhorizon_20261001_r1'; H = P / 'bare_p3mh_M5t09_half1_20261001_r1'
vis = {}
for f in (A / 'runs/nb_visibility_v2').glob('part_*.jsonl'):
    for l in open(f):
        if l.strip():
            x = json.loads(l); vis[x['identity']] = x
aud = collections.defaultdict(list)
for f in glob.glob(str(H / 'runs/p3mh_M5t09_chunk*/actual_execution_audit.jsonl')):
    for l in open(f):
        if l.endswith('\n'):
            x = json.loads(l); aud[x['identity_sha256']].append(x)
rows = []
for i, v in vis.items():
    a = aud.get(i, [])
    props = sum(1 for x in a if (x.get('p1_n_proposals') or 0) > 0); ins = sum(1 for x in a if x.get('p1_proposal_inserted'))
    reasons = collections.Counter(x.get('p1_reason') for x in a)
    rows.append(dict(v, n_dec=len(a), dec_with_props=props, insertions=ins, reasons=dict(reasons)))
fail = [r for r in rows if r['success_025'] == 0]; succ = [r for r in rows if r['success_025'] == 1]
out = dict(n=len(rows), n_fail=len(fail), n_succ=len(succ), classes={})
print('episodes %d, failures %d, successes %d' % (len(rows), len(fail), len(succ)))
for cls in ('NEVER', 'FAR_ONLY', 'IN_RANGE'):
    f = [r for r in fail if r['cls'] == cls]; s = [r for r in succ if r['cls'] == cls]
    d = dict(fail=len(f), fail_share=round(len(f) / max(len(fail), 1), 3), succ=len(s),
             stop_called=sum(r['stop_called'] for r in f), timeout=sum(not r['stop_called'] for r in f),
             any_proposal=sum(r['dec_with_props'] > 0 for r in f), any_insertion=sum(r['insertions'] > 0 for r in f),
             by_category=dict(collections.Counter(r['category'] for r in f)))
    if f:
        md = [r['min_goal_depth'] for r in f if r['min_goal_depth'] is not None]
        d['median_min_goal_depth'] = round(float(np.median(md)), 2) if md else None
        d['median_max_px'] = float(np.median([r['max_px'] for r in f]))
        d['median_final_dtg'] = round(float(np.median([r['final_dtg'] for r in f])), 2)
    if cls == 'FAR_ONLY' and f:
        d['far_px_5_10_median'] = float(np.median([r['max_px_5_10'] for r in f])); d['far_px_10p_median'] = float(np.median([r['max_px_10p'] for r in f]))
        d['seen_5_10m'] = sum(r['max_px_5_10'] >= 50 for r in f); d['seen_only_beyond_10m'] = sum(r['max_px_5_10'] < 50 for r in f)
    if cls == 'IN_RANGE' and f:
        d['closest_in_view_lt_1m'] = sum((r['min_goal_depth'] or 99) < 1.0 for r in f); d['closest_1_to_3m'] = sum(1.0 <= (r['min_goal_depth'] or 99) < 3.0 for r in f)
        d['closest_3_to_5m'] = sum(3.0 <= (r['min_goal_depth'] or 99) < 5.0 for r in f)
        d['in_range_steps_median'] = float(np.median([r['steps_in'] for r in f]))
    out['classes'][cls] = d
    print('  %-9s %s' % (cls, json.dumps(d)))
json.dump(dict(out, rows=rows), open(A / 'runs/nb_decompose_v1.json', 'w'), indent=1)
