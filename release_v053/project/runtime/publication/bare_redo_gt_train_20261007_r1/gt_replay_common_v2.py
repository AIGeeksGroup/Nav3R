"""Shared replay core of the train-side GT replay v2 (package bare_redo_gt_train_20261007_r1, 2026-10-07, scope build-gt).

Replays the records of THIS capture only (publication/bare_redo_train_capture_20261007_r1, protocol-fixed train600) in the
HM3D-semantics annotated train scenes, the way the capture runner simulated them:
  * one fresh simulator per episode (the runner builds one per episode: run_episode -> make_simulator), scene loaded
    through the annotated scene_dataset_config (semantic sensor);
  * the shipped navmesh is loaded and then RE-BAKED with NavMeshSettings.set_defaults() + agent_height 1.41 /
    agent_radius 0.17 / agent_max_climb 0.10 / cell_height 0.05 (code identical to the runner's _navfix_rebake); the
    vertex fingerprint (sha16, n_vert, area) must equal expected_fp_train600.json AND every navfix_navmesh_audit.jsonl
    row of that scene in the capture run dir that produced the record (hard error otherwise);
  * rgb (unused, but it makes habitat load textures, without which HM3D semantics read 0) + depth + semantic
    CameraSensorSpecs at the habitat-sim DEFAULT clip planes: near/far are never set and the record's depth_range_m is
    never read; the instantiated near/far are read back and asserted (near <= 0.0101, far >= 999, rgb == depth ==
    semantic, == the capture's depthspin_depth_audit row of the scene); hard floor on the non-zero semantic fraction;
  * every action of action_trace is replayed: initial_scan (scan_turn_left, initial_scan_turn_degrees), decision_spin and
    navigation TURN_LEFT / TURN_RIGHT / MOVE_FORWARD; STOP = no simulator step (and must be the last action);
  * per-step fidelity, hard error beyond tolerance: replayed geodesic DTG (all official goal view points, re-baked navmesh)
    == recorded evaluation_only_dtg_m at EVERY step that records it (decision steps included; tol 1e-4 m); replayed
    displacement == recorded displacement_m for every executed action (tol 1e-5 m); simulator collision flag == recorded
    simulator_collision_observation; initial DTG, final DTG and start snap distance == record;
  * camera-pose checks against the capture's inflow_<id>_<k>.npz (the only camera poses the capture records): every
    ZPlusM merge pose (sensor c2w of the merged frame) must equal a replayed frame pose, in time order; the decision
    reference pose (poses[-1] of the decide request = pre-decision frame f_{s-1}; kept from an earlier decision when the
    map did not change) must equal the replayed pre-decision frame pose of this or an earlier decision (tol 1e-4).
Frames: f_0 = observation at the start state, f_{j+1} = observation after action j.  A decision at step s is taken on
frames f_0..f_s (before action s), exactly as v1.
"""
import collections
import glob
import gzip
import hashlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
PKG = Path(__file__).resolve().parent
CAP = R / 'publication/bare_redo_train_capture_20261007_r1'
DEFAULT_RECORDS_GLOB = str(CAP / 'runs/cap_train_chunk*/rollout/records_*.jsonl')
DEFAULT_SCENE_ROOT = PKG / 'scene_root'
DEFAULT_CONFIG = DEFAULT_SCENE_ROOT / 'hm3d_annotated_train_basis.scene_dataset_config.json'
ACTION_TO_SIM = {"MOVE_FORWARD": "move_forward", "TURN_LEFT": "turn_left", "TURN_RIGHT": "turn_right"}
NAVFIX_SETTINGS = {"agent_height": 1.41, "agent_radius": 0.17, "agent_max_climb": 0.1, "cell_height": 0.05}
STRIDE = 4
Z_MIN_DEFAULT = 0.03   # DECISION FOR THE LEAD (README): (near 0.01 + 0.02, 12.0 = PTv3 max_range_m); v1 used (0.52, 4.98)
Z_MAX_DEFAULT = 12.0
_STATUS_RE = re.compile(r'"status": "([a-z_]+)"')
_ID_RE = re.compile(r'"identity_sha256": "([0-9a-f]{64})"')


class ReplayMismatch(RuntimeError):
    pass


def guard_out(path):
    p = Path(path).resolve()
    if not str(p).startswith(str(PKG) + '/'):
        raise SystemExit(f'refusing to write outside {PKG}: {p}')
    return p


# ---------------------------------------------------------------- capture inputs (read-only)
class Capture:
    """Complete records of the capture, indexed lazily (file, byte offset); duplicates are an error."""

    def __init__(self, records_glob):
        self.loc = {}
        dups = []
        files = sorted(glob.glob(records_glob))
        if not files:
            raise SystemExit(f'no record files match {records_glob}')
        for f in files:
            with open(f, 'rb') as fh:
                off = 0
                for line in fh:
                    n = len(line)
                    if line.endswith(b'\n') and line.strip():
                        head = line[:600].decode('utf-8', 'replace')
                        ms, mi = _STATUS_RE.search(head), _ID_RE.search(head)
                        if ms and mi:
                            st, ident = ms.group(1), mi.group(1)
                        else:
                            r = json.loads(line)
                            st, ident = r.get('status'), r.get('identity_sha256')
                        if st == 'complete':
                            if ident in self.loc:
                                dups.append((ident, f, self.loc[ident][0]))
                            else:
                                self.loc[ident] = (f, off, n)
                    off += n
        if dups:
            raise SystemExit(f'{len(dups)} identities have more than one complete record (diagnose before replay): {dups[:3]}')
        self.selection = {e['identity_sha256']: e for e in json.load(open(CAP / 'selection_train600.json'))['episodes']}
        self.expected_fp = json.load(open(CAP / 'expected_fp_train600.json'))
        self._audit_cache = {}
        self._teacher_cache = {}

    def record(self, ident):
        f, off, n = self.loc[ident]
        with open(f, 'rb') as fh:
            fh.seek(off)
            r = json.loads(fh.read(n))
        assert r['identity_sha256'] == ident and r['status'] == 'complete'
        return r

    def run_dir(self, ident):
        return Path(self.loc[ident][0]).parent.parent

    def audit_rows(self, run_dir, name):
        key = (str(run_dir), name)
        if key not in self._audit_cache:
            rows = collections.defaultdict(list)
            p = Path(run_dir) / name
            if p.exists():
                for l in open(p):
                    if l.endswith('\n') and l.strip():
                        x = json.loads(l)
                        rows[x['scene']].append(x)
            self._audit_cache[key] = rows
        return self._audit_cache[key]

    def teacher(self, run_dir):
        key = str(run_dir)
        if key not in self._teacher_cache:
            rows = collections.defaultdict(list)
            p = Path(run_dir) / 'teacher_labels.jsonl'
            if p.exists():
                for l in open(p):
                    if l.endswith('\n') and l.strip():
                        x = json.loads(l)
                        rows[(x['episode_identity_sha256'], int(x['decision_index']))].append(x)
            self._teacher_cache = {key: rows}   # one run dir at a time (memory)
        return self._teacher_cache[key]

    def scene_groups(self, identities=None, shard=0, nshards=1):
        ids = sorted(self.loc) if identities is None else list(identities)
        missing = [i for i in ids if i not in self.loc]
        if missing:
            raise SystemExit(f'{len(missing)} requested identities have no complete record, e.g. {missing[:2]}')
        by = collections.defaultdict(list)
        for i in ids:
            by[self.selection[i]['scene_id']].append(i)
        scenes = sorted(by)
        return [(s, sorted(by[s])) for k, s in enumerate(scenes) if k % nshards == shard]


_CONTENT = collections.OrderedDict()


def content_for(path):
    if path not in _CONTENT:
        _CONTENT[path] = json.loads(gzip.open(path, 'rt').read())
        while len(_CONTENT) > 2:
            _CONTENT.popitem(last=False)
    return _CONTENT[path]


def runner_goal_positions(content, episode):
    """verbatim logic of run_mtu3d_objectnav_ab.episode_goal_positions (DTG goal set)."""
    raw_goals = episode.get('goals')
    if not raw_goals:
        by_category = content.get('goals_by_category', {})
        key = episode.get('goals_key')
        if key in by_category:
            raw_goals = by_category[key]
        else:
            category = str(episode['object_category'])
            matches = [v for k, v in by_category.items() if k == category or k.endswith('_' + category)]
            if len(matches) != 1:
                raise RuntimeError(f'cannot resolve official goals for {category}')
            raw_goals = matches[0]
    positions = []
    for goal in raw_goals or []:
        for viewpoint in goal.get('view_points', []):
            state = viewpoint.get('agent_state', viewpoint)
            if 'position' in state:
                positions.append([float(v) for v in state['position']])
    return positions


def episode_info(cap, ident, rec):
    """episode dict, v1 goal list (target ids), DTG goal view points; cross-checked against selection and record."""
    sel = cap.selection[ident]
    assert sel['scene_id'] == rec['scene_id'] and int(sel['episode_index']) == int(rec['episode_index']), (sel, rec['scene_id'])
    content = content_for(sel['content_path'])
    ep = content['episodes'][int(sel['episode_index'])]
    assert ep['object_category'] == rec['object_category'], (ep['object_category'], rec['object_category'])
    assert str(ep['episode_id']) == str(rec['episode_id']), (ep['episode_id'], rec['episode_id'])
    goals = content['goals_by_category'][ep['scene_id'].split('/')[-1] + '_' + ep['object_category']]   # v1 rule
    targets = sorted({int(g['object_id']) for g in goals})
    names = {int(g['object_id']): g['object_name'] for g in goals}
    vps_v1 = [vp['agent_state']['position'] for g in goals for vp in g['view_points']] or [g['position'] for g in goals]
    vps = runner_goal_positions(content, ep)
    assert np.array_equal(np.asarray(vps, np.float64), np.asarray(vps_v1, np.float64)), 'runner vs v1 goal set differ'
    assert len(vps) == int(rec['official_goal_viewpoint_count']), (len(vps), rec['official_goal_viewpoint_count'])
    return dict(sel=sel, ep=ep, targets=targets, names=names, goals=vps)


# ---------------------------------------------------------------- simulator
def quaternion_matrix(rotation):
    """verbatim run_mtu3d_objectnav_ab.quaternion_matrix (float32)."""
    real = float(rotation.real)
    x, y, z = [float(value) for value in rotation.imag]
    norm = math.sqrt(real * real + x * x + y * y + z * z)
    real, x, y, z = real / norm, x / norm, y / norm, z / norm
    return np.asarray([[1 - 2 * (y * y + z * z), 2 * (x * y - z * real), 2 * (x * z + y * real)],
                       [2 * (x * y + z * real), 1 - 2 * (x * x + z * z), 2 * (y * z - x * real)],
                       [2 * (x * z - y * real), 2 * (y * z + x * real), 1 - 2 * (x * x + y * y)]], dtype=np.float32)


def sensor_pose(sensor_state):
    """= run_mtu3d_objectnav_ab.sensor_pose (the runner reads the rgb sensor; depth has the identical spec/pose)."""
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = quaternion_matrix(sensor_state.rotation)
    pose[:3, 3] = np.asarray(sensor_state.position, dtype=np.float32)
    return pose


def geodesic(pf, start, goals):
    """= run_mtu3d_objectnav_ab.geodesic_distance"""
    import habitat_sim
    p = habitat_sim.MultiGoalShortestPath()
    p.requested_start = np.asarray(start, dtype=np.float32)
    p.requested_ends = np.asarray(goals, dtype=np.float32)
    return float(p.geodesic_distance) if pf.find_path(p) else float('inf')


def navmesh_fingerprint(pf):
    """= runner _navfix_fingerprint"""
    v = np.round(np.array(pf.build_navmesh_vertices(), np.float64), 4)
    v = v[np.lexsort((v[:, 2], v[:, 1], v[:, 0]))]
    return hashlib.sha256(v.tobytes()).hexdigest()[:16], int(len(v))


def rebake(sim, scene):
    """= runner _navfix_rebake (without its audit write); returns the fingerprint."""
    import habitat_sim
    ns = habitat_sim.NavMeshSettings()
    ns.set_defaults()
    for k, v in NAVFIX_SETTINGS.items():
        setattr(ns, k, v)
    loaded = sim.pathfinder.nav_mesh_settings
    before = None if loaded is None else dict(radius=float(loaded.agent_radius), height=float(loaded.agent_height),
                                              climb=float(loaded.agent_max_climb), cell_height=float(loaded.cell_height))
    if not sim.recompute_navmesh(sim.pathfinder, ns):
        raise RuntimeError('navfix: recompute_navmesh failed for %s' % scene)
    s = sim.pathfinder.nav_mesh_settings
    for k, v in NAVFIX_SETTINGS.items():
        assert abs(float(getattr(s, k)) - float(v)) < 1e-6, (k, getattr(s, k), v)
    sha, nv = navmesh_fingerprint(sim.pathfinder)
    return dict(sha=sha, n_vert=nv, area=round(float(sim.pathfinder.navigable_area), 3), loaded_before=before)


def sensor_planes(sim, uuid):
    spec = sim.get_agent(0)._sensors[uuid].specification()
    return float(spec.near), float(spec.far)


def make_sim(glb, navmesh, config, rec, gpu):
    import habitat_sim as h
    from habitat_sim.agent import ActionSpec, ActuationSpec, AgentConfiguration
    H, W = [int(v) for v in rec['sensor_resolution']]                 # record convention [height, width]
    assert [int(v) for v in rec['depth_sensor_resolution']] == [H, W], rec['depth_sensor_resolution']
    assert rec['allow_sliding'] is False and float(rec['agent_height_m']) == 1.41 and float(rec['agent_radius_m']) == 0.17
    assert rec['nav3r_protocol']['depth_sensor_clip_planes'] == 'habitat_sim_default' and rec['nav3r_protocol']['per_decision_spin'] is True
    assert [H, W] == [640, 360] and float(rec['sensor_height_m']) == 1.31 and float(rec['sensor_hfov_degrees']) == 42.0, 'sensor protocol'
    assert float(rec['move_forward_step_m']) == 0.25 and float(rec['navigation_turn_degrees']) == 30.0 and float(rec['initial_scan_turn_degrees']) == 30.0
    assert int(rec['initial_scan_steps']) == 12 and rec['nav3r_protocol']['spin_turns'] == 12
    cfg = h.SimulatorConfiguration()
    cfg.scene_id = str(glb)
    cfg.gpu_device_id = int(gpu)
    cfg.enable_physics = False
    cfg.allow_sliding = bool(rec['allow_sliding'])
    cfg.scene_dataset_config_file = str(config)
    specs = []
    # the rgb sensor is REQUIRED although unused: habitat_sim.Simulator sets sim_cfg.requires_textures = any(COLOR sensor)
    # (simulator.py:105); without textures the HM3D semantic texture is not loaded and every semantic pixel reads 0
    # (observed in the first smoke of this package).  Same sensor set as v1 and as the runner (rgb + depth).
    for name, typ in [('rgb', h.SensorType.COLOR), ('depth', h.SensorType.DEPTH), ('semantic', h.SensorType.SEMANTIC)]:
        s = h.CameraSensorSpec()
        s.uuid = name
        s.sensor_type = typ
        s.sensor_subtype = h.SensorSubType.PINHOLE
        s.resolution = [H, W]
        s.position = [0.0, float(rec['sensor_height_m']), 0.0]
        s.hfov = float(rec['sensor_hfov_degrees'])
        if name == 'depth':
            s.normalize_depth = False
        # near / far deliberately NOT set: habitat-sim defaults (0.01 / 1000), as the capture runner (depthspin fix)
        specs.append(s)
    agent = AgentConfiguration()
    agent.height = float(rec['agent_height_m'])
    agent.radius = float(rec['agent_radius_m'])
    agent.sensor_specifications = specs
    agent.action_space = {
        'move_forward': ActionSpec('move_forward', ActuationSpec(amount=float(rec['move_forward_step_m']))),
        'turn_left': ActionSpec('turn_left', ActuationSpec(amount=float(rec['navigation_turn_degrees']))),
        'turn_right': ActionSpec('turn_right', ActuationSpec(amount=float(rec['navigation_turn_degrees']))),
        'scan_turn_left': ActionSpec('turn_left', ActuationSpec(amount=float(rec['initial_scan_turn_degrees']))),
    }
    sim = h.Simulator(h.Configuration(cfg, [agent]))
    if not sim.pathfinder.is_loaded and not sim.pathfinder.load_nav_mesh(str(navmesh)):
        sim.close()
        raise RuntimeError(navmesh)
    return sim, (H, W)


# ---------------------------------------------------------------- geometry
class Unprojector:
    """v1 unprojection (stride-4 pixel centres, z-depth, square pixels) with an explicit z window."""

    def __init__(self, H, W, hfov_deg, z_min, z_max):
        self.H, self.W, self.z_min, self.z_max = H, W, float(z_min), float(z_max)
        fx = (W / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        v, u = np.mgrid[0:H:STRIDE, 0:W:STRIDE]
        self.v = v.reshape(-1)
        self.u = u.reshape(-1)
        self.x = (self.u + 0.5 - W / 2.0) / fx
        self.y = -(self.v + 0.5 - H / 2.0) / fx

    def __call__(self, depth, sem, sensor_state):
        import quaternion
        z = np.asarray(depth).reshape(self.H, self.W)[self.v, self.u]
        ok = (z > self.z_min) & (z < self.z_max)
        pc = np.stack([self.x[ok] * z[ok], self.y[ok] * z[ok], -z[ok]], 1).astype(np.float32)
        Rm = quaternion.as_rotation_matrix(sensor_state.rotation).astype(np.float32)
        return pc @ Rm.T + np.asarray(sensor_state.position, np.float32), np.asarray(sem).reshape(self.H, self.W)[self.v, self.u][ok].astype(np.int32)


def voxel_dedupe(P, L, voxel=0.03):
    """v1 (keeps the first occurrence per voxel hash, output sorted by hash)."""
    g = np.floor(P / voxel).astype(np.int64)
    key = (g[:, 0] * 73856093) ^ (g[:, 1] * 19349663) ^ (g[:, 2] * 83492791)
    _, idx = np.unique(key, return_index=True)
    return P[idx], L[idx]


# ---------------------------------------------------------------- episode replay
def _close(a, b, tol):
    """recorded value b may be None (non-finite written as null)."""
    fa = a is not None and math.isfinite(a)
    fb = b is not None and math.isfinite(float(b))
    if not fa or not fb:
        return fa == fb, (0.0 if fa == fb else float('inf'))
    d = abs(float(a) - float(b))
    return d <= tol, d


def _match_pose(pose, frames, start, tol):
    for j in range(start, len(frames)):
        if float(np.abs(frames[j] - pose).max()) <= tol:
            return j
    return None


def replay_episode(cap, ident, a, *, on_sim=None, frame_cb=None, decision_cb=None):
    """Replay one complete capture episode with every fidelity check; callbacks receive the frames / decisions.
    Raises ReplayMismatch on any check failure.  Returns the per-episode audit dict."""
    import habitat_sim as h
    from habitat_sim.utils.common import quat_from_coeffs
    t0 = time.time()
    rec = cap.record(ident)
    run_dir = cap.run_dir(ident)
    info = episode_info(cap, ident, rec)
    ep, goals, scene = info['ep'], info['goals'], rec['scene_id']
    glb = list(Path(a.scene_root).glob(f'*-{scene}/{scene}.basis.glb'))
    assert len(glb) == 1, scene
    sim, (H, W) = make_sim(glb[0], glb[0].with_name(f'{scene}.basis.navmesh'), a.config, rec, a.gpu)
    audit = dict(schema='nav3r-redo-gt-replay-audit/v2', identity=ident, scene=scene, run_dir=str(run_dir), habitat_sim=h.__version__)
    try:
        # navmesh: re-bake + fingerprint == expected (preflight) == the capture's own audit rows of this scene
        fp = rebake(sim, scene)
        exp = cap.expected_fp[scene]
        cap_rows = cap.audit_rows(run_dir, 'navfix_navmesh_audit.jsonl').get(scene, [])
        if not (fp['sha'] == exp['sha'] and fp['n_vert'] == exp['n_vert'] and abs(fp['area'] - exp['area']) < 1e-6):
            raise ReplayMismatch(f'navmesh fingerprint {fp} != expected {exp}')
        if not cap_rows or any(x['sha'] != fp['sha'] or x['n_vert'] != fp['n_vert'] or x['settings'] != NAVFIX_SETTINGS for x in cap_rows):
            raise ReplayMismatch(f'navmesh fingerprint {fp} != capture audit rows {cap_rows[:2]}')
        audit['navmesh'] = dict(fp, capture_audit_rows=len(cap_rows))
        # sensor clip planes: habitat-sim defaults, identical for depth and semantic, == capture depth audit
        planes = {u: sensor_planes(sim, u) for u in ('rgb', 'depth', 'semantic')}
        if not (planes['depth'] == planes['semantic'] == planes['rgb'] and planes['depth'][0] <= 0.0101 and planes['depth'][1] >= 999.0):
            raise ReplayMismatch(f'sensor planes {planes}')
        drows = cap.audit_rows(run_dir, 'depthspin_depth_audit.jsonl').get(scene, [])
        if not drows or any(abs(x['depth_near'] - planes['depth'][0]) > 1e-9 or abs(x['depth_far'] - planes['depth'][1]) > 1e-6 for x in drows):
            raise ReplayMismatch(f'depth planes {planes} != capture depth audit {drows[:1]}')
        audit['sensor_planes'] = planes
        if on_sim is not None:
            on_sim(sim, info, rec, (H, W))
        agent = sim.get_agent(0)
        state = h.AgentState()
        state.position = np.asarray(ep['start_position'], dtype=np.float32)
        state.rotation = quat_from_coeffs(np.asarray(ep['start_rotation'], dtype=np.float32))
        agent.set_state(state, reset_sensors=True)
        pf = sim.pathfinder
        pos = np.asarray(agent.get_state().position, dtype=np.float32)
        ok, d = _close(float(np.linalg.norm(np.asarray(pf.snap_point(pos), np.float32) - pos)), rec['official_start_navmesh_snap_distance_m'], a.tol_dtg)
        if not ok:
            raise ReplayMismatch(f'start snap distance differs by {d}')
        ok, d = _close(geodesic(pf, pos, goals), rec['initial_dtg_m'], a.tol_dtg)
        if not ok:
            raise ReplayMismatch(f'initial DTG differs by {d}')
        at = rec['action_trace']
        dt = rec['decision_trace']
        if [int(x['step']) for x in at] != list(range(len(at))) or len(at) != int(rec['steps']):
            raise ReplayMismatch('action_trace steps are not 0..steps-1')
        dsteps = [int(x['step']) for x in dt]
        if dsteps != sorted(set(dsteps)) or (dsteps and dsteps[-1] >= len(at)) or len(dt) != int(rec['decision_count']):
            raise ReplayMismatch(f'decision steps {dsteps} inconsistent with action_trace ({len(at)})')
        dec_k = {s: k for k, s in enumerate(dsteps)}
        n_scan = int(rec['initial_scan_steps'])
        frames = []                      # sensor c2w pose of f_0, f_1, ...
        st = dict(dtg_checked=0, dtg_max_err=0.0, disp_checked=0, disp_max_err=0.0, coll_checked=0, upd_pose_checked=0, upd_pose_nan=0,
                  upd_pose_max_err=0.0, ref_pose_checked=0, ref_pose_current=0, ref_pose_max_err=0.0, inflow_missing=0, frames=0, sem_px=0, sem_nonzero=0)
        if len(sim.semantic_scene.objects) == 0:
            raise ReplayMismatch(f'{scene}: empty semantic scene (annotation not loaded)')

        def frame(o):
            dst = agent.get_state().sensor_states['depth']
            frames.append(sensor_pose(dst))
            st['frames'] += 1
            sem = np.asarray(o['semantic'])[::STRIDE, ::STRIDE]
            st['sem_px'] += int(sem.size)
            st['sem_nonzero'] += int(np.count_nonzero(sem))
            if frame_cb is not None:
                frame_cb(o, dst)

        frame(sim.get_sensor_observations())
        upd_ptr = 0
        pre_dec = []                     # frame index f_{s-1} of every decision so far
        for x in at:
            s = int(x['step'])
            pos = np.asarray(agent.get_state().position, dtype=np.float32)
            if 'evaluation_only_dtg_m' in x:
                ok, d = _close(geodesic(pf, pos, goals), x['evaluation_only_dtg_m'], a.tol_dtg)
                st['dtg_checked'] += 1
                st['dtg_max_err'] = max(st['dtg_max_err'], d)
                if not ok:
                    raise ReplayMismatch(f'step {s}: DTG differs by {d} (recorded {x["evaluation_only_dtg_m"]})')
            elif s >= n_scan:
                raise ReplayMismatch(f'step {s}: navigation/spin action without evaluation_only_dtg_m')
            if s in dec_k:
                k = dec_k[s]
                pre_dec.append(s - 1)
                inf_path = run_dir / 'clouds' / f'inflow_{ident}_{k:04d}.npz'
                if inf_path.exists():
                    z = np.load(inf_path)
                    if int(z['decision_index']) != k:
                        raise ReplayMismatch(f'inflow decision_index {int(z["decision_index"])} != {k}')
                    for u_pose in z['update_poses']:
                        if not np.isfinite(u_pose).all():
                            st['upd_pose_nan'] += 1
                            continue
                        j = _match_pose(u_pose, frames, upd_ptr, a.tol_pose)
                        if j is None:
                            jj = _match_pose(u_pose, frames, 0, a.tol_pose)
                            raise ReplayMismatch(f'decision {k}: merge pose matches no replayed frame at/after f_{upd_ptr} (any frame: {jj})')
                        st['upd_pose_max_err'] = max(st['upd_pose_max_err'], float(np.abs(frames[j] - u_pose).max()))
                        st['upd_pose_checked'] += 1
                        upd_ptr = j
                    ref = z['reference_pose_c2w_opengl']
                    errs = {j: float(np.abs(frames[j] - ref).max()) for j in pre_dec}
                    good = [j for j, e in errs.items() if e <= a.tol_pose]
                    if not good:
                        raise ReplayMismatch(f'decision {k}: reference pose matches no pre-decision frame (min err {min(errs.values())})')
                    st['ref_pose_checked'] += 1
                    st['ref_pose_current'] += int((s - 1) in good)
                    st['ref_pose_max_err'] = max(st['ref_pose_max_err'], min(errs[j] for j in good))
                else:
                    st['inflow_missing'] += 1
                if decision_cb is not None:
                    decision_cb(k, s, dt[k])
            if x['action'] == 'STOP':
                if s != len(at) - 1:
                    raise ReplayMismatch(f'STOP at step {s} is not the last action')
                break
            if x['phase'] == 'initial_scan':
                if not (s < n_scan and x['action'] == 'TURN_LEFT'):
                    raise ReplayMismatch(f'step {s}: unexpected initial_scan action {x["action"]}')
                name = 'scan_turn_left'
            else:
                if s < n_scan or (x['phase'] == 'decision_spin' and x['action'] != 'TURN_LEFT'):
                    raise ReplayMismatch(f'step {s}: unexpected {x["phase"]} action {x["action"]}')
                name = ACTION_TO_SIM[x['action']]
            obs = sim.step(name)
            cur = np.asarray(agent.get_state().position, dtype=np.float32)
            ok, d = _close(float(np.linalg.norm(cur - pos)), x['displacement_m'], a.tol_disp)
            st['disp_checked'] += 1
            st['disp_max_err'] = max(st['disp_max_err'], d)
            if not ok:
                raise ReplayMismatch(f'step {s}: displacement differs by {d}')
            if 'simulator_collision_observation' in x:
                st['coll_checked'] += 1
                if bool(obs.get('collided', False)) != bool(x['simulator_collision_observation']):
                    raise ReplayMismatch(f'step {s}: collision flag differs')
            frame(obs)
        final = np.asarray(agent.get_state().position, dtype=np.float32)
        ok, d = _close(geodesic(pf, final, goals), rec['final_dtg_m'], a.tol_dtg)
        if not ok:
            raise ReplayMismatch(f'final DTG differs by {d}')
        sem_frac = st['sem_nonzero'] / max(st['sem_px'], 1)
        if sem_frac < a.min_semantic_frac:
            raise ReplayMismatch(f'semantic sensor returned almost no instance ids (non-zero fraction {sem_frac:.4f} < {a.min_semantic_frac})')
        audit.update(st, sem_nonzero_frac=round(sem_frac, 4), final_dtg_err=d, decisions=len(dt), steps=len(at), stop_called=bool(rec['stop_called']), seconds=round(time.time() - t0, 2),
                     tol=dict(dtg=a.tol_dtg, disp=a.tol_disp, pose=a.tol_pose))
        return audit
    finally:
        sim.close()


def add_common_args(ap):
    ap.add_argument('--records-glob', default=DEFAULT_RECORDS_GLOB)
    ap.add_argument('--scene-root', default=str(DEFAULT_SCENE_ROOT))
    ap.add_argument('--config', default=str(DEFAULT_CONFIG))
    ap.add_argument('--identities', default='', help='json list of identities (default: every complete record of the glob)')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--out', required=True)
    ap.add_argument('--gpu', type=int, default=0, help='habitat gpu_device_id inside CUDA_VISIBLE_DEVICES')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tag', default='00')
    ap.add_argument('--z-min', type=float, default=Z_MIN_DEFAULT)
    ap.add_argument('--z-max', type=float, default=Z_MAX_DEFAULT)
    ap.add_argument('--tol-dtg', type=float, default=1e-4)
    ap.add_argument('--tol-disp', type=float, default=1e-5)
    ap.add_argument('--tol-pose', type=float, default=1e-4)
    ap.add_argument('--min-semantic-frac', type=float, default=0.05, help='hard floor on the non-zero semantic pixel fraction per episode')
    return ap


def episode_list(cap, a):
    ids = json.load(open(a.identities)) if a.identities else None
    groups = cap.scene_groups(ids, a.shard, a.nshards)
    flat = [(s, i) for s, g in groups for i in g]
    return flat[:a.limit] if a.limit else flat
