"""(v2: RGB sensor added -- without a COLOR sensor this habitat build renders an all-zero semantic image, so v1 saw no goal
pixels at all; scene path exactly as the labeler; output runs/nb_visibility_v2.)
Navigation-bottleneck diagnosis (user 2026-10-02: "转向真正的导航瓶颈"), read-only, dev half only (half1).
Replays every half1 episode of P3 + M5t09 (bare_p3mh_M5t09_half1_20261001_r1) in habitat-sim exactly like the semantic
labeler (start pose + recorded action trace, physics off) with a SEMANTIC sensor and a GT DEPTH sensor whose far plane is
30 m (the agent's own depth sensor stops at 5 m, and so do MTU3D's candidates and the point memory).  Per step: number of
goal-instance pixels (all instances of the episode's goal category, goals_by_category) and how many of them lie < 5 m,
5-10 m and >= 10 m from the camera; the minimum goal depth.  Per episode: maxima over the trajectory and the first step
the goal is seen in / beyond range.  Classes (50-pixel threshold): NEVER (goal never visible), FAR_ONLY (visible, but
never closer than 5 m), IN_RANGE (visible < 5 m at some step).  Writes runs/nb_visibility_v1/part_<k>.jsonl.  GPU (render).
Usage: nb_visibility_v1.py --part k --nparts n --gpu g
"""
import argparse, collections, glob, gzip, json, math, time
from pathlib import Path
import numpy as np

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'
V2ROOT = P / 'physbench_understanding_long_history_v2_20260915_r1/assets/evaluation_scene_root'
CONFIG = V2ROOT / 'hm3d_annotated_val_basis.scene_dataset_config.json'
SEL = P / 'bare_e1_full983_20260918_r1/selection983.json'
RUNS = P / 'bare_p3mh_M5t09_half1_20261001_r1/runs/p3mh_M5t09_chunk*'
A = P / 'bare_memhorizon_20261001_r1'
ACTION_TO_SIM = {"MOVE_FORWARD": "move_forward", "TURN_LEFT": "turn_left", "TURN_RIGHT": "turn_right"}
FAR = 30.0; THR = 50


def make_sim(scene_glb, navmesh, gpu, rec):
    import habitat_sim as h
    from habitat_sim.agent import ActionSpec, ActuationSpec, AgentConfiguration
    H, W = [int(v) for v in rec['sensor_resolution']]
    cfg = h.SimulatorConfiguration(); cfg.scene_id = str(scene_glb); cfg.gpu_device_id = int(gpu); cfg.enable_physics = False; cfg.allow_sliding = bool(rec['allow_sliding']); cfg.scene_dataset_config_file = str(CONFIG)
    specs = []
    for name, typ in [('rgb', h.SensorType.COLOR), ('depth', h.SensorType.DEPTH), ('semantic', h.SensorType.SEMANTIC)]:  # v2: the COLOR sensor is required for semantic rendering in this habitat build
        s = h.CameraSensorSpec(); s.uuid = name; s.sensor_type = typ; s.sensor_subtype = h.SensorSubType.PINHOLE; s.resolution = [H, W]; s.position = [0.0, float(rec['sensor_height_m']), 0.0]; s.hfov = float(rec['sensor_hfov_degrees'])
        if name == 'depth': s.near = float(rec['depth_range_m'][0]); s.far = FAR; s.normalize_depth = False
        specs.append(s)
    agent = AgentConfiguration(); agent.height = float(rec['agent_height_m']); agent.radius = float(rec['agent_radius_m']); agent.sensor_specifications = specs
    agent.action_space = {'move_forward': ActionSpec('move_forward', ActuationSpec(amount=float(rec['move_forward_step_m']))), 'turn_left': ActionSpec('turn_left', ActuationSpec(amount=float(rec['navigation_turn_degrees']))),
                          'turn_right': ActionSpec('turn_right', ActuationSpec(amount=float(rec['navigation_turn_degrees']))), 'scan_turn_left': ActionSpec('turn_left', ActuationSpec(amount=float(rec['initial_scan_turn_degrees'])))}
    sim = h.Simulator(h.Configuration(cfg, [agent]))
    if not sim.pathfinder.is_loaded and not sim.pathfinder.load_nav_mesh(str(navmesh)):
        raise RuntimeError(navmesh)
    return sim


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--gpu', type=int, default=0)
    a = ap.parse_args()
    import habitat_sim as h
    from habitat_sim.utils.common import quat_from_coeffs
    records = {}
    for f in glob.glob(str(RUNS) + '/rollout/records_*.jsonl'):
        for l in open(f):
            if l.strip() and l.endswith('\n'):
                r = json.loads(l)
                if r.get('status') == 'complete':
                    records.setdefault(r['identity_sha256'], r)
    sel = {e['identity_sha256']: e for e in json.load(open(SEL))['episodes']}
    ids = sorted(records); ids = [i for k, i in enumerate(ids) if k % a.nparts == a.part]
    out = A / 'runs/nb_visibility_v2'; out.mkdir(parents=True, exist_ok=True); fo = open(out / f'part_{a.part:02d}.jsonl', 'a')
    done = {json.loads(l)['identity'] for l in open(out / f'part_{a.part:02d}.jsonl') if l.strip()} if (out / f'part_{a.part:02d}.jsonl').stat().st_size else set()
    by_scene = collections.defaultdict(list)
    for i in ids:
        if i not in done:
            by_scene[sel[i]['scene_id']].append(i)
    content_cache = {}; t0 = time.time(); n = 0
    for scene, group in sorted(by_scene.items()):
        glb = list(V2ROOT.glob(f'*-{scene}/{scene}.basis.glb')); assert len(glb) == 1, scene  # v2: exactly the labeler's scene path
        sim = make_sim(glb[0], glb[0].with_name(f'{scene}.basis.navmesh'), a.gpu, records[group[0]])
        for ident in group:
            r = records[ident]; e = sel[ident]; cp = e['content_path']
            if cp not in content_cache:
                content_cache[cp] = json.loads(gzip.open(cp, 'rt').read())
            content = content_cache[cp]; ep = content['episodes'][e['episode_index']]
            goals = content['goals_by_category'][ep['scene_id'].split('/')[-1] + '_' + ep['object_category']]; targets = np.asarray(sorted({int(g['object_id']) for g in goals}), np.int64)
            st = h.AgentState(); st.position = np.asarray(ep['start_position'], np.float32); st.rotation = quat_from_coeffs(np.asarray(ep['start_rotation'], np.float32))
            sim.get_agent(0).set_state(st, reset_sensors=True); obs = sim.get_sensor_observations()
            steps = []

            def measure(o, step):
                sem = np.asarray(o['semantic']); m = np.isin(sem, targets)
                if not m.any():
                    steps.append((step, 0, 0, 0, 0, None)); return
                d = np.asarray(o['depth'])[m]
                steps.append((step, int(m.sum()), int((d < 5.0).sum()), int(((d >= 5.0) & (d < 10.0)).sum()), int((d >= 10.0).sum()), float(d.min())))
            measure(obs, -1)
            for act in r['action_trace']:
                if act['action'] == 'STOP':
                    break
                obs = sim.step('scan_turn_left' if act.get('phase') == 'initial_scan' else ACTION_TO_SIM[act['action']]); measure(obs, int(act['step']))
            arr = np.array([s[1:5] for s in steps], np.int64)
            first_in = next((s[0] for s in steps if s[2] >= THR), None); first_far = next((s[0] for s in steps if s[3] + s[4] >= THR), None)
            mins = [s[5] for s in steps if s[5] is not None]
            cls = 'NEVER' if arr[:, 0].max() < THR else ('IN_RANGE' if arr[:, 1].max() >= THR else 'FAR_ONLY')
            row = dict(identity=ident, scene=scene, category=ep['object_category'], success_025=float(bool(r.get('stop_called')) and float(r['final_dtg_m']) <= 0.25), success_std=float(bool(r['success'])),
                       final_dtg=float(r['final_dtg_m']), n_steps=len(steps), max_px=int(arr[:, 0].max()), max_px_in=int(arr[:, 1].max()), max_px_5_10=int(arr[:, 2].max()), max_px_10p=int(arr[:, 3].max()),
                       steps_visible=int((arr[:, 0] >= THR).sum()), steps_in=int((arr[:, 1] >= THR).sum()), steps_far_only=int(((arr[:, 1] < THR) & (arr[:, 2] + arr[:, 3] >= THR)).sum()),
                       first_in_step=first_in, first_far_step=first_far, min_goal_depth=(min(mins) if mins else None), cls=cls, stop_called=bool(r.get('stop_called')))
            fo.write(json.dumps(row) + '\n'); fo.flush(); n += 1
            print(json.dumps(dict(n=n, ident=ident[:10], cls=cls, ok=row['success_025'], t=round(time.time() - t0))), flush=True)
        sim.close()


if __name__ == '__main__':
    main()
