"""Navigation-bottleneck anatomy of P3 + M5t09 half1 failures (dev half, diagnosis only), using each decision's recorded
MTU3D candidates (habitat world xyz + real mask + selection) and full P1 audit (every proposal's centre, q, rejection
reason) against the official goal object positions (goals_by_category, all instances of the category).  "On the goal" =
within 1.0 m of a goal instance centre (as in the 2026-09-27 taxonomy).  Episode classes, first match:
  C       committed to the goal at some decision (MTU3D object decision on a goal candidate, or an inserted P1 proposal on
          the goal) but failed
  B2      P1 proposed the goal at some decision but never inserted it -> split by the dominant rejection reason
  B1      the goal was a real MTU3D candidate at some decision but was never chosen
  A2      none of the above although the goal was visible (IN_RANGE / FAR_ONLY from nb_visibility_v2)
  A1      goal never visible (NEVER)
Writes runs/nb_anatomy_v1.json."""
import collections, glob, gzip, json
from pathlib import Path
import numpy as np

P = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
A = P / 'bare_memhorizon_20261001_r1'; H = P / 'bare_p3mh_M5t09_half1_20261001_r1'; SEL = P / 'bare_e1_full983_20260918_r1/selection983.json'
vis = {}
for f in (A / 'runs/nb_visibility_v2').glob('part_*.jsonl'):
    for l in open(f):
        if l.strip():
            x = json.loads(l); vis[x['identity']] = x
recs = {}
for f in glob.glob(str(H / 'runs/p3mh_M5t09_chunk*/rollout/records_*.jsonl')):
    for l in open(f):
        if l.strip() and l.endswith('\n'):
            r = json.loads(l)
            if r.get('status') == 'complete':
                recs.setdefault(r['identity_sha256'], r)
sel = {e['identity_sha256']: e for e in json.load(open(SEL))['episodes']}; cc = {}
rows = []
for i, r in recs.items():
    v = vis.get(i)
    if v is None:
        continue
    e = sel[i]
    if e['content_path'] not in cc:
        cc[e['content_path']] = json.loads(gzip.open(e['content_path'], 'rt').read())
    content = cc[e['content_path']]; ep = content['episodes'][e['episode_index']]
    goals = content['goals_by_category'][ep['scene_id'].split('/')[-1] + '_' + ep['object_category']]
    G = np.asarray([g['position'] for g in goals], np.float64)
    on_goal = lambda p: p is not None and len(G) and float(np.linalg.norm(G - np.asarray(p, np.float64)[None], axis=1).min()) <= 1.0
    committed = goal_cand = goal_prop = False; prop_reasons = collections.Counter(); goal_q = []
    for d in r['decision_trace']:
        det = d.get('details') or {}
        locs = det.get('candidate_locs_habitat_world_xyz'); mask = det.get('candidate_real_object_mask')
        if locs and mask:
            real_on = [k for k, (p, m) in enumerate(zip(locs, mask)) if m and on_goal(p)]
            goal_cand |= bool(real_on)
            if det.get('is_object_decision') and det.get('selected_object_index') is not None and on_goal(locs[int(det['selected_object_index'])] if int(det['selected_object_index']) < len(locs) else None):
                committed = True
        a = det.get('p1_audit') or {}
        for k, pr in enumerate(a.get('proposals') or []):
            if on_goal(pr.get('center_habitat')):
                goal_prop = True; goal_q.append(pr.get('q'))
                if a.get('winner') == k and a.get('reason') == 'proposal_wins':
                    committed = True
                else:
                    prop_reasons[a.get('reason') if a.get('winner') != k else 'won_but_not_inserted'] += 1
    ok = float(bool(r.get('stop_called')) and float(r['final_dtg_m']) <= 0.25)
    if ok:
        cls = 'SUCCESS'
    elif v['cls'] == 'NEVER':
        cls = 'A1_never_visible'
    elif committed:
        cls = 'C_committed_failed'
    elif goal_prop:
        cls = 'B2_proposed_gated'
    elif goal_cand:
        cls = 'B1_candidate_not_chosen'
    else:
        cls = 'A2_visible_unrecognised' + ('_far' if v['cls'] == 'FAR_ONLY' else '')
    rows.append(dict(identity=i, category=ep['object_category'], vis=v['cls'], cls=cls, stop_called=bool(r.get('stop_called')), final_dtg=float(r['final_dtg_m']),
                     min_goal_depth=v['min_goal_depth'], goal_cand=goal_cand, goal_prop=goal_prop, committed=committed, prop_reasons=dict(prop_reasons),
                     goal_q_max=(max(q for q in goal_q if q is not None) if any(q is not None for q in goal_q) else None)))
fails = [x for x in rows if x['cls'] != 'SUCCESS']
cnt = collections.Counter(x['cls'] for x in fails)
print('episodes %d, failures %d' % (len(rows), len(fails)))
for k, n in sorted(cnt.items(), key=lambda t: -t[1]):
    sub = [x for x in fails if x['cls'] == k]
    extra = {}
    if k.startswith('B2'):
        rr = collections.Counter(); [rr.update(x['prop_reasons']) for x in sub]; extra['reasons'] = dict(rr); extra['goal_q_max_median'] = float(np.median([x['goal_q_max'] for x in sub if x['goal_q_max'] is not None]))
    if k.startswith('C'):
        extra['near_miss_lt_1m'] = sum(x['final_dtg'] < 1.0 for x in sub); extra['stop_called'] = sum(x['stop_called'] for x in sub)
    print('  %-28s %3d (%.1f%%) vis=%s cats=%s %s' % (k, n, 100 * n / len(fails), dict(collections.Counter(x['vis'] for x in sub)), dict(collections.Counter(x['category'] for x in sub)), extra))
json.dump(dict(counts=dict(cnt), rows=rows), open(A / 'runs/nb_anatomy_v1.json', 'w'), indent=1)
