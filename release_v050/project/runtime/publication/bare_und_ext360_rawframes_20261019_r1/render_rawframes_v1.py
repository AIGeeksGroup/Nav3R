"""EXT360 RAW arm frames (2026-10-19, package bare_und_ext360_rawframes_20261019_r1; prereg und_abl_prereg_20261019 s.3 RAW).

Re-renders, with habitat-sim on GPU 4/6/7, every observed frame of the EXT360 capture (bare_und_route_ext360_20261011_r1,
frames deleted after labelling; manifest kept) and verifies EVERY frame: sha256(pose.tobytes() + depth.tobytes()) of the
re-render == the manifest key (the v2 / und_support.frame_key), and the re-rendered sensor pose == the manifest pose bitwise.
A frame whose key cannot be reproduced is a hard error (episode not validated, no frames written, rate reported).
Key mismatches with a bitwise-equal pose are first retried by recover() (body quaternion within +-2 float32 ulps, pose kept
bitwise equal, accepted only if the manifest key is reproduced exactly); recovered frames are listed per episode.

Simulator = the pinned runner's make_simulator (run_mtu3d_objectnav_ab.py, sha 6fdfde07...) with the pinned depth patch (D) of
the capture's und_runner_entry_v1.py applied (habitat-sim default clip planes), extracted by ast and exec'd unchanged; scene
via the runner's resolve_scene_assets on the val scene root; one fresh simulator per episode (as run_episode).  Agent state:
the episode start (dataset start_position / quat_from_coeffs(start_rotation), set_state(reset_sensors=True) as the runner) and
then the RECORDED action sequence through agent.act with the runner's action names (initial scan: scan_turn_left; decision
spin: turn_left; navigation: ACTION_TO_SIM; STOP: no step), so the body rotation is reproduced by the same Magnum operations;
the body translation of each frame is set to the manifest agent position (float32, exact), which also removes any dependence
on the navmesh re-bake.  For each manifest frame the replay advances until the sensor pose equals the manifest pose bitwise.

Frames fed to the nav abl_raw map (deployed schedule defer_commit_until_translation): the raw source has no admission gate, so
every ZPlusM COMMIT ATTEMPT is a raw update attempt: steps whose runtime (record action_trace scan_update /
navigation_point_update .zplusm_runtime) has point_map_commit_requested and reached cumulative.update (no skip reason:
duplicate pose / insufficient depth are source independent); ZPlusM status accepted / rejected (metric gate before the merge,
or rolled back after it) is recorded.  The current frame of an attempt = the last new manifest row of that request.
Cross-checks: ZPlusM-accepted attempts (step <= last decision step) == the inflow committed merges (poses bitwise, order);
rolled-back merges (inflowtx) == rejected attempts' poses; RGB: every committed ZPlusM colour of a merge occurs in the
INTER_AREA resize of the re-rendered RGB to the ZPlusM input size (the depth key does not cover RGB).
Kept per episode (compact, transient - deleted after the RAW read-out is validated, with a deletion manifest):
  frames_r1/<identity>.npz  depth_s2 (n, H/2, W/2) float32, rgb_s2 (n, H/2, W/2, 3) uint8 = the [0::2, 0::2] pixels that
                            CumulativeRawRGBD.update (pixel_stride 2) reads (pixels outside its valid mask finite & 0.5-5 m
                            stored as depth 0 / black, rejected by the same mask), poses (n, 4, 4) float32, steps (n,)
                            (attempts after the last decision are dropped: they cannot affect any decision)
  frames_r1/<identity>.json attempts + verification record (validated flag, frames_sha256).
Usage: CUDA_VISIBLE_DEVICES=g python render_rawframes_v1.py --out DIR --ids ID[,ID...]"""
import argparse
import ast
import gzip
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent
PUB = H.parent
RT = PUB.parent
CAPTURE = PUB / 'bare_und_route_ext360_20261011_r1'
RUNNER = RT / 'staging/memory_fix_20260921/code/scripts/run_mtu3d_objectnav_ab.py'
UND_RUNNER = CAPTURE / 'und_runner_entry_v1.py'
SCENE_ROOT = RT / 'habitat/data/scene_datasets/hm3d'
PINS = {str(RUNNER): '6fdfde07483bd2ab698c0b3e8168fa630e92140785bc188e27fae1d138982065',
        str(UND_RUNNER): 'fb52a4ece7571e05d728fe95344891b076f812869c19784ab22022aeac5c9bf5',
        str(CAPTURE / 'selection360.json'): '39aa77b2c5ced3acc9af97de5ad303729f39f1bfd20ea79acddd7dd74af14d3e'}
SCHEMA = 'nav3r-und-ext360-rawframes/v1'


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def frame_key(pose, depth):
    """= und_support.frame_key (v2 key): sha256(pose.tobytes() + depth.tobytes()) of the float32 arrays."""
    return hashlib.sha256(np.asarray(pose).tobytes() + np.asarray(depth).tobytes()).hexdigest()


def load_runner():
    import habitat_sim
    from habitat_sim.agent import ActionSpec, ActuationSpec, AgentConfiguration
    for p, h in PINS.items():
        assert sha(p) == h, ('pinned file drifted', p)
    src = RUNNER.read_text(); tree = ast.parse(src); segs = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ('quaternion_matrix', 'sensor_pose', 'make_simulator', 'resolve_scene_assets'):
            segs[node.name] = ast.get_source_segment(src, node)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'ACTION_TO_SIM':
            segs['ACTION_TO_SIM'] = ast.get_source_segment(src, node)
    assert len(segs) == 5, sorted(segs)
    utree = ast.parse(UND_RUNNER.read_text()); dpatch = None
    for node in utree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and getattr(node.value.func, 'id', None) == 'patch':
            old = ast.literal_eval(node.value.args[0])
            if old.startswith('    depth.near = 0.5'):
                dpatch = (old, ast.literal_eval(node.value.args[1]))
    assert dpatch is not None and segs['make_simulator'].count(dpatch[0]) == 1 and src.count(dpatch[0]) == 1
    segs['make_simulator'] = segs['make_simulator'].replace(*dpatch)
    import __future__
    ns = dict(habitat_sim=habitat_sim, ActionSpec=ActionSpec, ActuationSpec=ActuationSpec, AgentConfiguration=AgentConfiguration, np=np, math=math, Path=Path, __name__='runner_extract')
    for k in ('ACTION_TO_SIM', 'quaternion_matrix', 'sensor_pose', 'resolve_scene_assets', 'make_simulator'):
        exec(compile(segs[k], f'<run_mtu3d_objectnav_ab:{k}>', 'exec', flags=__future__.annotations.compiler_flag, dont_inherit=True), ns)
    return ns


def jsonl(p):
    return [json.loads(l) for l in Path(p).open() if l.endswith('\n') and l.strip()]


def capture_index(ids):
    """identity -> (run dir, complete record) of the capture (read-only)."""
    out = {}
    for d in sorted(CAPTURE.glob('runs/*_chunk*')):
        for f in sorted((d / 'rollout').glob('records_*.jsonl')):
            for r in jsonl(f):
                if r.get('status') == 'complete' and r['identity_sha256'] in ids:
                    assert r['identity_sha256'] not in out, 'two complete records'
                    out[r['identity_sha256']] = (d, r)
    return out


def classify(rec):
    """ZPlusM commit attempts (= raw update attempts) from the record's per-step runtime."""
    att = []; cats = {}
    for a in rec['action_trace']:
        ph = a.get('phase'); su = a.get('scan_update') if ph == 'initial_scan' else a.get('navigation_point_update')
        z = (su or {}).get('zplusm_runtime') if su else None
        if z is None:
            cats['no_request'] = cats.get('no_request', 0) + 1; continue
        commit = bool(z.get('point_map_commit_requested')); skip = z.get('zplusm_update_skipped_reason'); acc = z.get('zplusm_update_accepted')
        key = f'commit={commit}|skip={skip}|acc={acc}'; cats[key] = cats.get(key, 0) + 1
        if commit and skip is None:
            assert acc in (True, False), ('commit attempt without a ZPlusM verdict', a['step'], acc)
            assert su.get('point_map_commit_requested') is True
            att.append(dict(step=int(a['step']), phase=ph, zplusm='accepted' if acc else 'rejected',
                            reason=None if acc else str(z.get('zplusm_update_rejected_reason'))[:200], model_input_wh=z.get('model_input_wh')))
        else:
            assert (not commit) or skip in ('strict_duplicate_static_sensor_pose', 'insufficient_valid_rgbd_depth_for_metric_update'), ('unexpected skip', a['step'], skip)
    return att, cats


def sim_action(a):
    ph, act = a.get('phase'), a.get('action')
    assert ph in ('initial_scan', 'decision_spin', 'navigation'), ph
    assert act in ('TURN_LEFT', 'TURN_RIGHT', 'MOVE_FORWARD', 'STOP'), act
    if act == 'STOP':
        return None
    if ph == 'initial_scan':
        assert act == 'TURN_LEFT'; return 'scan_turn_left'
    if ph == 'decision_spin':
        assert act == 'TURN_LEFT'; return 'turn_left'
    return {'MOVE_FORWARD': 'move_forward', 'TURN_LEFT': 'turn_left', 'TURN_RIGHT': 'turn_right'}[act]


def inflow_data(run_dir, ident, n_dec):
    poses, colors, rb = [], [], []
    for d in range(n_dec):
        f = Path(run_dir) / 'clouds' / f'inflow_{ident}_{d:04d}.npz'
        if not f.exists():
            continue
        with np.load(f) as z:
            off = np.concatenate([[0], np.cumsum(z['update_counts'])])
            for u in range(len(z['update_steps'])):
                poses.append(np.asarray(z['update_poses'][u], np.float32)); colors.append(np.asarray(z['colors'][off[u]:off[u + 1]], np.uint8))
        with np.load(str(f).replace('inflow_', 'inflowtx_')) as t:
            rb += [np.asarray(p, np.float32) for p in t['rb_poses']]
    return poses, colors, rb


def packed(c):
    c = np.asarray(c, np.uint32).reshape(-1, 3)
    return (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]


def _ulp(x, k):
    x = np.float32(x)
    for _ in range(abs(k)):
        x = np.nextafter(x, np.float32(np.inf) if k > 0 else np.float32(-np.inf), dtype=np.float32)
    return x


def recover(R, sim, agent, mpos, rot, mpose, key, k=2):
    """key mismatch although the sensor pose matches bitwise: the float32 pose matrix does not determine the body quaternion
    uniquely, and the capture's quaternion can differ from the replayed one by a few ulps (diagnosed on 4a669b0b frames
    91/92: +1 ulp on w and y reproduces the manifest key).  Search the body quaternion within +-k float32 ulps per component,
    keep only perturbations that leave the pose bitwise equal, accept the first whose render reproduces the manifest KEY
    (sha256 of pose + depth: an exact verification, not an approximation).  Returns (depth, rgb, pose, offsets) or None."""
    import itertools
    import habitat_sim
    import quaternion as qt
    base = [np.float32(rot.w), np.float32(rot.x), np.float32(rot.y), np.float32(rot.z)]
    for d in sorted(itertools.product(range(-k, k + 1), repeat=4), key=lambda t: (sum(abs(v) for v in t), t)):
        if not any(d):
            continue
        q = [_ulp(base[i], d[i]) for i in range(4)]
        s2 = habitat_sim.AgentState(); s2.position = mpos; s2.rotation = qt.quaternion(*[float(v) for v in q]); agent.set_state(s2, reset_sensors=False)
        pose = R['sensor_pose'](agent.get_state())
        if not np.array_equal(pose, mpose):
            continue
        obs = sim.get_sensor_observations(); depth = np.asarray(obs['depth'], dtype=np.float32).squeeze()
        if frame_key(pose, depth) == key:
            return depth, np.asarray(obs['rgb'], dtype=np.uint8)[..., :3], pose, list(d)
    return None


def render_episode(R, ident, sel, run_dir, rec, out):
    import cv2
    import habitat_sim
    from habitat_sim.utils.common import quat_from_coeffs
    t0 = time.time()
    man = jsonl(Path(run_dir) / 'observed_frames_manifest' / f'{ident}.jsonl')
    assert [m['seq'] for m in man] == list(range(len(man)))
    attempts, cats = classify(rec)
    last_step = int(rec['decision_trace'][-1]['step'])
    n_after = sum(a['step'] > last_step for a in attempts)  # attempts after the last decision cannot affect any decision
    attempts = [a for a in attempts if a['step'] <= last_step]
    byreq = {}
    for m in man:
        byreq.setdefault(int(m['request_index']), []).append(m)
    for a in attempts:  # current frame of the attempt = last new manifest row of that request
        rows = [m for m in byreq.get(a['step'], []) if m['request_type'] == 'scan_update']
        assert rows, ('commit attempt without a new manifest frame', a['step'])
        a['seq'] = int(rows[-1]['seq']); a['key'] = rows[-1]['key']
    content = json.loads(gzip.open(sel['content_path'], 'rt').read()); ep = content['episodes'][int(sel['episode_index'])]
    assert str(ep['episode_id']) == str(rec['episode_id']) and sel['scene_id'] == rec['scene_id']
    shp = tuple(man[0]['depth_shape']); assert all(tuple(m['depth_shape']) == shp and tuple(m['rgb_shape']) == shp + (3,) for m in man)
    scene, navmesh = R['resolve_scene_assets'](SCENE_ROOT, str(sel['scene_id']))
    res = [int(x) for x in rec['sensor_resolution']]; dres = [int(x) for x in rec['depth_sensor_resolution']]
    assert float(rec['sensor_hfov_degrees']) == 42.0 and float(rec['sensor_height_m']) == 1.31 and float(rec['initial_scan_turn_degrees']) == 30.0 and float(rec['navigation_turn_degrees']) == 30.0
    sim = R['make_simulator'](scene=scene, navmesh=navmesh, gpu_index=0, width=res[1], height=res[0], depth_width=dres[1], depth_height=dres[0], hfov_deg=42.0,
                              scan_turn_degrees=30.0, navigation_turn_degrees=30.0, move_forward_step_m=0.25, allow_sliding=False)
    try:
        spec = sim.get_agent(0)._sensors['depth'].specification(); planes = (float(spec.near), float(spec.far))
        assert planes[0] <= 0.0101 and planes[1] >= 999.0, planes
        agent = sim.get_agent(0)
        st = habitat_sim.AgentState(); st.position = np.asarray(ep['start_position'], dtype=np.float32)
        st.rotation = quat_from_coeffs(np.asarray(ep['start_rotation'], dtype=np.float32)); agent.set_state(st, reset_sensors=True)
        acts = rec['action_trace']; t = 0; rot = agent.get_state().rotation
        need = {a['seq']: k for k, a in enumerate(attempts)}; assert len(need) == len(attempts), 'two attempts on one frame'
        n_att = len(attempts); h2, w2 = (shp[0] + 1) // 2, (shp[1] + 1) // 2
        depth_s2 = np.zeros((n_att, h2, w2), np.float32); rgb_s2 = np.zeros((n_att, h2, w2, 3), np.uint8); poses = np.zeros((n_att, 4, 4), np.float32)
        full_rgb = {}
        stats = dict(frames=len(man), pose_equal=0, key_equal=0, key_equal_direct=0, recovered=[], unrecovered=[], first_mismatch=None)
        for m in man:
            mpose = np.asarray(m['sensor_pose_c2w'], np.float64).reshape(4, 4).astype(np.float32)
            mpos = np.asarray(m['agent_position'], np.float64).astype(np.float32)
            while True:
                s2 = habitat_sim.AgentState(); s2.position = mpos; s2.rotation = rot
                agent.set_state(s2, reset_sensors=False)
                pose = R['sensor_pose'](agent.get_state())
                if np.array_equal(pose, mpose):
                    break
                if t >= len(acts):
                    raise RuntimeError(f'frame seq {m["seq"]}: no replayed rotation reproduces the manifest pose')
                name = sim_action(acts[t]); t += 1
                if name is not None:
                    agent.act(name); rot = agent.get_state().rotation
            stats['pose_equal'] += 1
            obs = sim.get_sensor_observations()
            rgb = np.asarray(obs['rgb'], dtype=np.uint8)[..., :3]; depth = np.asarray(obs['depth'], dtype=np.float32).squeeze()
            assert depth.shape == shp and rgb.shape == shp + (3,), (depth.shape, rgb.shape, shp)
            ok = frame_key(pose, depth) == m['key']
            stats['key_equal_direct'] += int(ok)
            if not ok:
                if stats['first_mismatch'] is None:
                    stats['first_mismatch'] = dict(seq=m['seq'], request_index=m['request_index'])
                rc = recover(R, sim, agent, mpos, rot, mpose, m['key'])
                if rc is not None:
                    depth, rgb, pose, offs = rc; ok = True; stats['recovered'].append(dict(seq=m['seq'], request_index=m['request_index'], quat_ulp_offsets=offs))
                else:
                    stats['unrecovered'].append(dict(seq=m['seq'], request_index=m['request_index'], attempt_frame=m['seq'] in need))
            stats['key_equal'] += int(ok)
            if m['seq'] in need:
                # only pixels CumulativeRawRGBD.update can use are kept: [0::2, 0::2] with finite depth in [0.5, 5.0] (its valid mask);
                # every other sampled pixel is set to depth 0 / black, which the same mask rejects -> identical raw points, smaller files
                k = need[m['seq']]; d2 = depth[0::2, 0::2]; r2 = rgb[0::2, 0::2]; v2 = np.isfinite(d2) & (d2 >= 0.5) & (d2 <= 5.0)
                depth_s2[k] = np.where(v2, d2, np.float32(0.0)); rgb_s2[k] = np.where(v2[..., None], r2, np.uint8(0)); poses[k] = pose; full_rgb[k] = rgb
        # cross-checks against the inflow / transaction sidecars
        ipose, icol, rbp = inflow_data(run_dir, ident, int(rec['decision_count']))
        acc = [k for k, a in enumerate(attempts) if a['zplusm'] == 'accepted' and a['step'] <= last_step]
        rej = [k for k, a in enumerate(attempts) if a['zplusm'] == 'rejected']
        cx = dict(accepted_attempts=len(acc), inflow_merges=len(ipose), rejected_attempts=len(rej), rolled_back_merges=len(rbp))
        cx['accepted_poses_equal_inflow'] = bool(len(acc) == len(ipose) and all(np.array_equal(poses[k], p) for k, p in zip(acc, ipose)))
        it = iter(poses[k] for k in rej)
        cx['rolled_back_poses_in_rejected'] = bool(all(any(np.array_equal(p, q) for q in it) for p in rbp))
        rgbfr = []
        for k, col in zip(acc, icol):
            wh = attempts[k]['model_input_wh']; best = 0.0
            for size in ((int(wh[0]), int(wh[1])), (int(wh[1]), int(wh[0]))):
                ref = set(packed(cv2.resize(full_rgb[k], size, interpolation=cv2.INTER_AREA)).tolist())
                best = max(best, float(np.isin(packed(col), np.fromiter(ref, np.uint32, len(ref))).mean()) if len(col) else 1.0)
            rgbfr.append(best)
        cx['rgb_colour_membership_min'] = float(min(rgbfr)) if rgbfr else None
        cx['rgb_colour_membership_mean'] = float(np.mean(rgbfr)) if rgbfr else None
        validated = bool(stats['key_equal'] == stats['frames'] == stats['pose_equal'] and cx['accepted_poses_equal_inflow'] and cx['rolled_back_poses_in_rejected']
                         and (cx['rgb_colour_membership_min'] is None or cx['rgb_colour_membership_min'] == 1.0))
    finally:
        sim.close()
    rec_out = dict(schema=SCHEMA, identity=ident, scene=sel['scene_id'], run_dir=str(run_dir), validated=validated, frame_shape=list(shp), stats=stats,
                   runtime_categories=cats, cross_checks=cx, attempts=attempts, attempts_after_last_decision_dropped=n_after, last_decision_step=last_step,
                   depth_clip_planes=planes, scene_asset=str(scene),
                   frames_sha256=None, frames_bytes=0, seconds=None, renderer_sha256=sha(__file__), pins=PINS)
    if validated:
        fp = out / f'{ident}.npz'; assert not fp.exists()
        np.savez_compressed(fp, depth_s2=depth_s2, rgb_s2=rgb_s2, poses=poses, steps=np.asarray([a['step'] for a in attempts], np.int64))
        rec_out.update(frames_sha256=sha(fp), frames_bytes=fp.stat().st_size)
    rec_out['seconds'] = round(time.time() - t0, 1)
    jp = out / f'{ident}.json'; assert not jp.exists(); jp.write_text(json.dumps(rec_out, indent=1, allow_nan=False))
    return rec_out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--ids', required=True); a = ap.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('4', '6', '7'), 'habitat rendering only on GPU 4 / 6 / 7 (one visible device)'
    out = Path(a.out).resolve(); assert H in out.parents; out.mkdir(parents=True, exist_ok=True)
    R = load_runner()
    sel = {e['identity_sha256']: e for e in json.loads((CAPTURE / 'selection360.json').read_text())['episodes']}
    ids = [i for i in a.ids.split(',') if i]; idx = capture_index(set(ids))
    bad = 0
    for ident in ids:
        if (out / f'{ident}.json').exists():
            print(json.dumps(dict(identity=ident[:12], skipped='exists')), flush=True); continue
        try:
            run_dir, rec = idx[ident]
            r = render_episode(R, ident, sel[ident], run_dir, rec, out)
            bad += int(not r['validated'])
            print(json.dumps(dict(identity=ident[:12], validated=r['validated'], frames=r['stats']['frames'], key_equal=r['stats']['key_equal'], attempts=len(r['attempts']),
                                  cross=r['cross_checks'], mb=round(r['frames_bytes'] / 2 ** 20, 2), s=r['seconds'])), flush=True)
        except Exception:
            bad += 1
            (out / f'{ident}.error.txt').write_text(traceback.format_exc())
            print(json.dumps(dict(identity=ident[:12], error=traceback.format_exc()[-600:])), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
