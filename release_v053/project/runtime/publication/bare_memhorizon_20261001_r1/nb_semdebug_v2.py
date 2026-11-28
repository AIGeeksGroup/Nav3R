import glob, gzip, json, sys, collections
import numpy as np
sys.path.insert(0, '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_memhorizon_20261001_r1')
import nb_visibility_v1 as nb
import habitat_sim as h
from habitat_sim.utils.common import quat_from_coeffs
pref = sys.argv[1]
for f in glob.glob(str(nb.RUNS) + '/rollout/records_*.jsonl'):
    for l in open(f):
        if l.strip() and l.endswith('\n') and pref in l[:400]:
            r = json.loads(l)
            if r['identity_sha256'].startswith(pref): rec = r
sel = {e['identity_sha256']: e for e in json.load(open(nb.SEL))['episodes']}; e = sel[rec['identity_sha256']]
content = json.loads(gzip.open(e['content_path'], 'rt').read()); ep = content['episodes'][e['episode_index']]; scene = e['scene_id']
goals = content['goals_by_category'][ep['scene_id'].split('/')[-1] + '_' + ep['object_category']]
print('scene', scene, 'content', e['content_path'][-60:], 'goal ids', sorted(int(g['object_id']) for g in goals)[:8], 'names', sorted({g['object_name'] for g in goals})[:3])
glb = list(nb.V2ROOT.glob(f'*-{scene}/{scene}.basis.glb')); print('glb', glb)
sys.path.insert(0, "/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_train_semantic_labels_20260920_r1"); import gt_cloud_export_v1 as gce; sim = gce.make_sim(glb[0], glb[0].with_name(f"{scene}.basis.navmesh"), nb.CONFIG, 0, rec)
objs = [o for o in sim.semantic_scene.objects if o is not None]
print('semantic objects', len(objs), 'chairs', [(o.semantic_id, o.id) for o in objs if o.category.name() == 'chair'][:8])
st = h.AgentState(); st.position = np.asarray(ep['start_position'], np.float32); st.rotation = quat_from_coeffs(np.asarray(ep['start_rotation'], np.float32))
sim.get_agent(0).set_state(st, reset_sensors=True)
cnt = collections.Counter()
for act in rec['action_trace']:
    if act['action'] == 'STOP': break
    o = sim.step('scan_turn_left' if act.get('phase') == 'initial_scan' else nb.ACTION_TO_SIM[act['action']])
    u, c = np.unique(np.asarray(o['semantic']), return_counts=True); cnt.update(dict(zip(u.tolist(), c.tolist())))
print('semantic dtype', np.asarray(o['semantic']).dtype, 'distinct ids seen', len(cnt), 'top', cnt.most_common(6))
