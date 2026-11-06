"""Diagnostic (engineering): re-render every manifest frame of ONE episode several times (fresh simulators, different orders) and
report which frames fail the manifest key, whether the re-render is self-consistent, and the size of the run-to-run depth / RGB
differences.  Writes only --out (a json inside this package).  Usage: CUDA_VISIBLE_DEVICES=g python diag_render_v1.py ID OUT_JSON [--warm N]"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parents[1]  # package dir (this diagnostic lives in build/)
sys.path.insert(0, str(H))
import render_rawframes_v1 as RR  # noqa: E402


def frames(R, ident, sel, run_dir, rec, order, warm=0):
    import habitat_sim
    from habitat_sim.utils.common import quat_from_coeffs
    import gzip
    man = RR.jsonl(Path(run_dir) / 'observed_frames_manifest' / f'{ident}.jsonl')
    content = json.loads(gzip.open(sel['content_path'], 'rt').read()); ep = content['episodes'][int(sel['episode_index'])]
    scene, navmesh = R['resolve_scene_assets'](RR.SCENE_ROOT, str(sel['scene_id']))
    sim = R['make_simulator'](scene=scene, navmesh=navmesh, gpu_index=0, width=360, height=640, depth_width=360, depth_height=640, hfov_deg=42.0,
                              scan_turn_degrees=30.0, navigation_turn_degrees=30.0, move_forward_step_m=0.25, allow_sliding=False)
    if '--rebake' in sys.argv:  # = und_runner_entry _navfix_rebake (navmesh only)
        ns = habitat_sim.NavMeshSettings(); ns.set_defaults()
        for k, v in {"agent_height": 1.41, "agent_radius": 0.17, "agent_max_climb": 0.1, "cell_height": 0.05}.items():
            setattr(ns, k, v)
        assert sim.recompute_navmesh(sim.pathfinder, ns)
    agent = sim.get_agent(0)
    st = habitat_sim.AgentState(); st.position = np.asarray(ep['start_position'], dtype=np.float32); st.rotation = quat_from_coeffs(np.asarray(ep['start_rotation'], dtype=np.float32))
    agent.set_state(st, reset_sensors=True)
    acts = rec['action_trace']; t = 0; rot = agent.get_state().rotation; states = []
    for m in man:  # first pass: rotations only
        mpose = np.asarray(m['sensor_pose_c2w'], np.float64).reshape(4, 4).astype(np.float32); mpos = np.asarray(m['agent_position'], np.float64).astype(np.float32)
        while True:
            s2 = habitat_sim.AgentState(); s2.position = mpos; s2.rotation = rot; agent.set_state(s2, reset_sensors=False)
            if np.array_equal(R['sensor_pose'](agent.get_state()), mpose):
                break
            name = RR.sim_action(acts[t]); t += 1
            if name is not None:
                agent.act(name); rot = agent.get_state().rotation
        states.append((mpos, rot))
    out = {}
    for _ in range(warm):
        sim.get_sensor_observations()
    for j in order:
        mpos, r = states[j]; s2 = habitat_sim.AgentState(); s2.position = mpos; s2.rotation = r; agent.set_state(s2, reset_sensors=False)
        obs = sim.get_sensor_observations(); pose = R['sensor_pose'](agent.get_state())
        out[j] = (np.asarray(obs['depth'], np.float32).squeeze().copy(), np.asarray(obs['rgb'], np.uint8)[..., :3].copy(), RR.frame_key(pose, np.asarray(obs['depth'], np.float32).squeeze()) == man[j]['key'])
    sim.close()
    return man, out


def main():
    ident, outp = sys.argv[1], Path(sys.argv[2]).resolve(); warm = int(sys.argv[sys.argv.index('--warm') + 1]) if '--warm' in sys.argv else 0
    assert H in outp.parents and not outp.exists()
    R = RR.load_runner(); sel = {e['identity_sha256']: e for e in json.loads((RR.CAPTURE / 'selection360.json').read_text())['episodes']}[ident]
    run_dir, rec = RR.capture_index({ident})[ident]
    man, a = frames(R, ident, sel, run_dir, rec, list(range(len(RR.jsonl(Path(run_dir) / 'observed_frames_manifest' / f'{ident}.jsonl')))), warm)
    _, b = frames(R, ident, sel, run_dir, rec, list(reversed(range(len(man)))), warm)
    res = dict(identity=ident, frames=len(man), key_ok_forward=sum(v[2] for v in a.values()), key_ok_reverse=sum(v[2] for v in b.values()), per_frame=[])
    for j in range(len(man)):
        da, ra, ka = a[j]; db, rb, kb = b[j]
        dd = np.abs(da.astype(np.float64) - db.astype(np.float64))
        res['per_frame'].append(dict(seq=j, request_index=man[j]['request_index'], key_fwd=bool(ka), key_rev=bool(kb), depth_equal=bool(np.array_equal(da, db)),
                                     depth_diff_pixels=int((dd > 0).sum()), depth_diff_max=float(dd.max()), rgb_diff_pixels=int((ra != rb).any(-1).sum()),
                                     depth_min=float(da.min()), depth_max=float(da.max()), zero_px=int((da == 0).sum())))
    res['self_consistent_frames'] = sum(p['depth_equal'] for p in res['per_frame'])
    res['mismatch'] = [p for p in res['per_frame'] if not (p['key_fwd'] and p['key_rev'])]
    outp.write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != 'per_frame'}, indent=1))


if __name__ == '__main__':
    main()
