"""Diagnostic (engineering): for the manifest frames of ONE episode whose re-render fails the key although the sensor pose matches
bitwise, search float32 ulp perturbations of the body rotation quaternion (and, separately, of the body translation) that keep the
pose bitwise equal and reproduce the manifest key.  Writes only OUT_JSON (inside this package).
Usage: CUDA_VISIBLE_DEVICES=g python diag_quat_v1.py ID OUT_JSON SEQ[,SEQ...]"""
import gzip
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
import render_rawframes_v1 as RR  # noqa: E402


def ulp_steps(x, k):
    x = np.float32(x)
    for _ in range(abs(k)):
        x = np.nextafter(x, np.float32(np.inf) if k > 0 else np.float32(-np.inf), dtype=np.float32)
    return x


QK = int(sys.argv[4]) if len(sys.argv) > 4 else 0


def main():
    import habitat_sim
    import magnum as mn
    import quaternion as qt
    from habitat_sim.utils.common import quat_from_coeffs
    ident, outp = sys.argv[1], Path(sys.argv[2]).resolve(); seqs = [int(x) for x in sys.argv[3].split(',')]
    assert H in outp.parents and not outp.exists()
    R = RR.load_runner(); sel = {e['identity_sha256']: e for e in json.loads((RR.CAPTURE / 'selection360.json').read_text())['episodes']}[ident]
    run_dir, rec = RR.capture_index({ident})[ident]
    man = RR.jsonl(Path(run_dir) / 'observed_frames_manifest' / f'{ident}.jsonl')
    ep = json.loads(gzip.open(sel['content_path'], 'rt').read())['episodes'][int(sel['episode_index'])]
    scene, navmesh = R['resolve_scene_assets'](RR.SCENE_ROOT, str(sel['scene_id']))
    sim = R['make_simulator'](scene=scene, navmesh=navmesh, gpu_index=0, width=360, height=640, depth_width=360, depth_height=640, hfov_deg=42.0,
                              scan_turn_degrees=30.0, navigation_turn_degrees=30.0, move_forward_step_m=0.25, allow_sliding=False)
    agent = sim.get_agent(0)
    st = habitat_sim.AgentState(); st.position = np.asarray(ep['start_position'], dtype=np.float32); st.rotation = quat_from_coeffs(np.asarray(ep['start_rotation'], dtype=np.float32))
    agent.set_state(st, reset_sensors=True)
    acts = rec['action_trace']; t = 0; rot = agent.get_state().rotation; res = dict(identity=ident, frames={})
    for m in man:
        mpose = np.asarray(m['sensor_pose_c2w'], np.float64).reshape(4, 4).astype(np.float32); mpos = np.asarray(m['agent_position'], np.float64).astype(np.float32)
        while True:
            s2 = habitat_sim.AgentState(); s2.position = mpos; s2.rotation = rot; agent.set_state(s2, reset_sensors=False)
            if np.array_equal(R['sensor_pose'](agent.get_state()), mpose):
                break
            name = RR.sim_action(acts[t]); t += 1
            if name is not None:
                agent.act(name); rot = agent.get_state().rotation
        if m['seq'] not in seqs:
            continue
        base = np.array([rot.w, rot.x, rot.y, rot.z], np.float32); found = []; tried = 0; pose_eq = 0
        for d in itertools.product(range(-QK, QK + 1), repeat=4):
            q = np.array([ulp_steps(base[i], d[i]) for i in range(4)], np.float32)
            s2 = habitat_sim.AgentState(); s2.position = mpos; s2.rotation = qt.quaternion(*[float(v) for v in q]); agent.set_state(s2, reset_sensors=False)
            pose = R['sensor_pose'](agent.get_state()); tried += 1
            if not np.array_equal(pose, mpose):
                continue
            pose_eq += 1
            depth = np.asarray(sim.get_sensor_observations()['depth'], np.float32).squeeze()
            if RR.frame_key(pose, depth) == m['key']:
                found.append(list(d))
        tfound = []
        for d in itertools.product(range(-2, 3), range(-48, 49), range(-2, 3)):
            p = np.array([ulp_steps(mpos[i], d[i]) for i in range(3)], np.float32)
            s2 = habitat_sim.AgentState(); s2.position = p; s2.rotation = rot; agent.set_state(s2, reset_sensors=False)
            pose = R['sensor_pose'](agent.get_state())
            if not np.array_equal(pose, mpose):
                continue
            depth = np.asarray(sim.get_sensor_observations()['depth'], np.float32).squeeze()
            if RR.frame_key(pose, depth) == m['key']:
                tfound.append(list(d))
        res['frames'][m['seq']] = dict(request_index=m['request_index'], replay_step=t, quat_tried=tried, quat_pose_equal=pose_eq, quat_found=found, trans_found=tfound,
                                       base_quat=[float(v) for v in base], agent_position=[float(v) for v in mpos])
        print(json.dumps({m['seq']: dict(pose_eq=pose_eq, quat_found=found[:5], trans_found=tfound[:5])}), flush=True)
    sim.close()
    outp.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
