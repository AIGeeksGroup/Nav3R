"""Replay fidelity check for nb_visibility_v1 on given episodes: replayed geodesic distance to the nearest official goal
viewpoint vs the recorded evaluation_only_dtg_m at every step; goal ids vs semantic ids in view."""
import glob, gzip, json, sys
import numpy as np
sys.path.insert(0, '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_memhorizon_20261001_r1')
import nb_visibility_v1 as nb
import habitat_sim as h
from habitat_sim.utils.common import quat_from_coeffs
pref = sys.argv[1:]
records = {}
for f in glob.glob(str(nb.RUNS) + '/rollout/records_*.jsonl'):
    for l in open(f):
        if l.strip() and l.endswith('\n'):
            r = json.loads(l)
            if r.get('status') == 'complete' and any(r['identity_sha256'].startswith(p) for p in pref): records[r['identity_sha256']] = r
sel = {e['identity_sha256']: e for e in json.load(open(nb.SEL))['episodes']}
for ident, r in records.items():
    e = sel[ident]; content = json.loads(gzip.open(e['content_path'], 'rt').read()); ep = content['episodes'][e['episode_index']]; scene = e['scene_id']
    goals = content['goals_by_category'][ep['scene_id'].split('/')[-1] + '_' + ep['object_category']]; targets = sorted({int(g['object_id']) for g in goals})
    vps = [vp['agent_state']['position'] for g in goals for vp in g['view_points']]
    glb = list(nb.V2ROOT.glob(f'*-{scene}/{scene}.basis.glb')) + list(nb.V2ROOT.glob(f'*/*-{scene}/{scene}.basis.glb'))
    sim = nb.make_sim(glb[0], glb[0].with_name(f'{scene}.basis.navmesh'), 0, r)
    st = h.AgentState(); st.position = np.asarray(ep['start_position'], np.float32); st.rotation = quat_from_coeffs(np.asarray(ep['start_rotation'], np.float32))
    sim.get_agent(0).set_state(st, reset_sensors=True); obs = sim.get_sensor_observations()
    def gdist():
        p = h.MultiGoalShortestPath(); p.requested_start = sim.get_agent(0).get_state().position; p.requested_ends = [np.asarray(v, np.float32) for v in vps]
        sim.pathfinder.find_path(p); return p.geodesic_distance
    diffs = []; seen_ids = set()
    for act in r['action_trace']:
        if act['action'] == 'STOP': break
        obs = sim.step('scan_turn_left' if act.get('phase') == 'initial_scan' else nb.ACTION_TO_SIM[act['action']])
        seen_ids |= set(np.unique(np.asarray(obs['semantic'])).tolist())
        if act.get('evaluation_only_dtg_m') is not None:
            diffs.append(abs(gdist() - float(act['evaluation_only_dtg_m'])))
    print(ident[:12], ep['object_category'], 'targets', targets[:6], 'targets seen', sorted(set(targets) & seen_ids)[:6], '| dtg replay-vs-record: n %d max %.4f median %.4f' % (len(diffs), max(diffs) if diffs else -1, float(np.median(diffs)) if diffs else -1),
          '| record final_dtg %.3f success %s' % (float(r['final_dtg_m']), r['success']))
    sim.close()
